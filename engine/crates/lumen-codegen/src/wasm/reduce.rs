//! Entry blocks for irreducible loops.
//!
//! Structured control flow enters a loop at its header only. A loop with several entries (one
//! entered at its condition that can also be resumed at its body, say) gets a header of its own,
//! a *gate*: every edge to one of the entries sets the gate's selector and branches to the gate,
//! which continues at the entry selected. Edges inside the loop that do not lead to an entry stay
//! as they are.

use crate::cfg::Cfg;
use crate::ir::*;

/// The blocks of a function plus its gates, which are numbered after them.
pub(super) struct Shape {
    pub cfg: Cfg,
    /// Per block its gate and its position there, when it is an entry of an irreducible loop.
    pub via: Vec<Option<(Block, u32)>>,
    /// Per gate the entries it selects from.
    pub gates: Vec<Vec<Block>>,
}

impl Shape {
    /// The successors of `b` (a gate's are its entries), one per branch slot.
    pub fn successors(&self, f: &Function, b: Block) -> Vec<Block> {
        match self.gates.get(b.index().wrapping_sub(f.blocks.len())) {
            Some(entries) if b.index() >= f.blocks.len() => entries.clone(),
            _ => f.successors(b).map(|t| self.via[t.index()].map_or(t, |(g, _)| g)).collect(),
        }
    }
}

fn reducible(cfg: &Cfg) -> bool {
    cfg.rpo.iter().all(|&b| {
        let retreats = |t: &&Block| cfg.rpo_index[t.index()] <= cfg.rpo_index[b.index()];
        cfg.succs[b.index()].iter().filter(retreats).all(|&t| cfg.dominates(t, b))
    })
}

/// `cfg` (of `f`) with a gate in front of every loop that has more than one entry.
pub(super) fn shape(f: &Function, cfg: Cfg) -> Shape {
    let n = f.blocks.len();
    let mut s = Shape { cfg, via: vec![None; n], gates: Vec::new() };
    if reducible(&s.cfg) {
        return s;
    }
    // Where loops are still to be found: the whole function, then each loop without its entries.
    let mut work = vec![s.cfg.rpo.clone()];
    while let Some(nodes) = work.pop() {
        for scc in components(&s.cfg, &nodes) {
            let mut inside = vec![false; n];
            scc.iter().for_each(|b| inside[b.index()] = true);
            let entered = |b: &&Block| s.cfg.preds[b.index()].iter().any(|p| !inside[p.index()]);
            let entries: Vec<Block> = scc.iter().filter(entered).copied().collect();
            if let [_, _, ..] = entries[..] {
                let gate = Block((n + s.gates.len()) as u32);
                for (k, b) in entries.iter().enumerate() {
                    s.via[b.index()] = Some((gate, k as u32));
                }
                s.gates.push(entries.clone());
            }
            // Every cycle through an entry now passes the gate or the one header.
            work.push(scc.into_iter().filter(|b| !entries.contains(b)).collect());
        }
    }
    // The same edges as a function, for the dominators.
    let mut g = Function::new("", Signature::default());
    for _ in 0..n + s.gates.len() {
        g.create_block();
    }
    g.layout = f.layout.clone();
    g.layout.extend((n..n + s.gates.len()).map(|b| Block(b as u32)));
    for b in g.layout.clone() {
        let calls: Vec<BlockCall> = s.successors(f, b).into_iter().map(|block| BlockCall { block, args: Vec::new() }).collect();
        let end = match calls.split_last() {
            Some((last, rest)) => InstData::BrTable { index: Value(0), targets: rest.to_vec(), default: last.clone() },
            None => InstData::Return { args: Vec::new() },
        };
        let end = g.make_inst(end);
        g.blocks[b.index()].insts.push(end);
    }
    s.cfg = Cfg::new(&g);
    debug_assert!(reducible(&s.cfg));
    s
}

/// The loops among `nodes`: strongly connected components with an edge inside (Kosaraju).
fn components(cfg: &Cfg, nodes: &[Block]) -> Vec<Vec<Block>> {
    let n = cfg.rpo_index.len();
    let mut open = vec![false; n];
    nodes.iter().for_each(|b| open[b.index()] = true);
    let mut order = Vec::with_capacity(nodes.len());
    for &root in nodes {
        if !std::mem::replace(&mut open[root.index()], false) {
            continue;
        }
        let mut stack = vec![(root, 0)];
        while let Some((b, k)) = stack.last_mut() {
            let next = cfg.succs[b.index()].get(*k).copied();
            *k += 1;
            match next {
                Some(t) if std::mem::replace(&mut open[t.index()], false) => stack.push((t, 0)),
                Some(_) => {}
                None => {
                    order.push(*b);
                    stack.pop();
                }
            }
        }
    }
    nodes.iter().for_each(|b| open[b.index()] = true);
    let mut out = Vec::new();
    for &root in order.iter().rev() {
        if !std::mem::replace(&mut open[root.index()], false) {
            continue;
        }
        let mut scc = vec![root];
        let mut k = 0;
        while let Some(&b) = scc.get(k) {
            k += 1;
            for &p in &cfg.preds[b.index()] {
                if std::mem::replace(&mut open[p.index()], false) {
                    scc.push(p);
                }
            }
        }
        if scc.len() > 1 || cfg.succs[root.index()].contains(&root) {
            scc.sort_unstable_by_key(|b| cfg.rpo_index[b.index()]);
            out.push(scc);
        }
    }
    out
}

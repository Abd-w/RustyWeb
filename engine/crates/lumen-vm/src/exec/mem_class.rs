//! Alias classes for a translated unit's memory accesses by address origin, so the optimizer
//! keeps loads across stores and calls that cannot touch them (and hoists loop-invariant
//! guards, see `lumen_codegen::version`).
//!
//! A unit's entry parameter is its native frame. Pointers loaded from given frame fields (its
//! registers, constants, the runtime context, ...) are origins of their own; an access gets the
//! class of its address's origin, everything else is object memory (`HEAP`). Accesses whose
//! class the emitter already set are left alone.

use lumen_codegen::ir::{AliasClass, Function, InstData, MemFlags, Value};

/// A frame field holding a pointer whose target memory has its own class.
#[derive(Clone, Copy)]
pub struct Field {
    /// Offset of the pointer in the frame.
    pub offset: i32,
    /// The class of the memory it points to.
    pub class: AliasClass,
    /// Accesses through it never trap.
    pub notrap: bool,
}

/// How [`classify`] maps origins to classes.
pub struct Origins<'a> {
    /// The class of the frame header itself.
    pub header: AliasClass,
    /// At most 13 fields.
    pub fields: &'a [Field],
    /// `(field, offset, to)`: a load at `offset` from a pointer of origin `fields[field]` yields
    /// a pointer of origin `fields[to]`.
    pub derived: &'a [(usize, i32, usize)],
    /// `(class, field)`: a load the emitter marked `class` yields a pointer of origin
    /// `fields[field]`.
    pub marked: &'a [(AliasClass, usize)],
    /// Fields (bit `i`: `fields[i]`) whose memory holds pointers into itself: loads from it
    /// yield its origin as well as object memory.
    pub inward: u16,
}

const O_HEADER: u16 = 1;
const O_OTHER: u16 = 1 << 15;

fn field_bit(i: usize) -> u16 {
    2 << i
}

/// Give each unclassified load and store of `func` the class its address's origin determines.
pub fn classify(func: &mut Function, o: &Origins<'_>) {
    assert!(o.fields.len() <= 13);
    let entry = func.entry();
    let Some(&frame) = func.blocks[entry.index()].params.first() else {
        return;
    };
    let mut origin = vec![0u16; func.values.len()];
    origin[frame.index()] = O_HEADER;
    let blocks = func.layout.clone();
    // Block parameters merge their arguments' origins; iterate to a fixpoint.
    loop {
        let mut changed = false;
        for &b in &blocks {
            for &i in &func.blocks[b.index()].insts {
                let data = func.inst(i);
                let res: u16 = match data {
                    InstData::Load { addr, offset, .. } => {
                        let a = func.resolve(*addr);
                        let base = origin[a.index()];
                        let class = func.mem_flags(i).class;
                        if let Some(&(_, f)) = o.marked.iter().find(|(c, _)| *c == class) {
                            field_bit(f)
                        } else if a == frame {
                            o.fields.iter().position(|f| f.offset == *offset).map_or(O_OTHER, field_bit)
                        } else if let Some(&(_, _, to)) =
                            o.derived.iter().find(|&&(f, off, _)| base == field_bit(f) && off == *offset)
                        {
                            field_bit(to)
                        } else {
                            let inward = (0..o.fields.len())
                                .filter(|&k| o.inward >> k & 1 != 0 && base & field_bit(k) != 0)
                                .fold(0, |m, k| m | field_bit(k));
                            inward | O_OTHER
                        }
                    }
                    InstData::IntCmp { .. } | InstData::FloatCmp { .. } => 0,
                    InstData::Call { .. } | InstData::CallIndirect { .. } => O_OTHER,
                    d if d.is_terminator() => {
                        let mut out: Vec<(Value, Value)> = Vec::new();
                        for c in d.successors().iter() {
                            let params = &func.blocks[c.block.index()].params;
                            for (k, &a) in c.args.iter().enumerate() {
                                out.push((params[k], func.resolve(a)));
                            }
                        }
                        for (p, a) in out {
                            let m = origin[p.index()] | origin[a.index()];
                            if m != origin[p.index()] {
                                origin[p.index()] = m;
                                changed = true;
                            }
                        }
                        continue;
                    }
                    d => {
                        let mut m = 0;
                        d.for_each_arg(|a| m |= origin[func.resolve(a).index()]);
                        m
                    }
                };
                for &r in func.results(i) {
                    if origin[r.index()] | res != origin[r.index()] {
                        origin[r.index()] |= res;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    for &b in &blocks {
        let insts = func.blocks[b.index()].insts.clone();
        for i in insts {
            let addr = match func.inst(i) {
                InstData::Load { addr, .. } | InstData::Store { addr, .. } => *addr,
                _ => continue,
            };
            if func.mem_flags(i).class.is_known() {
                continue;
            }
            let m = origin[func.resolve(addr).index()];
            let flags = match m {
                0 | O_OTHER => MemFlags::new(AliasClass::HEAP),
                O_HEADER => MemFlags::new(o.header).notrap(),
                m if m.is_power_of_two() => {
                    let f = o.fields[m.trailing_zeros() as usize - 1];
                    let fl = MemFlags::new(f.class);
                    if f.notrap {
                        fl.notrap()
                    } else {
                        fl
                    }
                }
                _ => continue,
            };
            func.set_mem_flags(i, flags);
        }
    }
}

//! Loops at the top level of a script, on the compiled tiers.
//!
//! The statements of a script run in the tree-walker, which is right for code that runs once and
//! a hundred times too slow for a loop. A statement with a loop in it therefore runs as the body
//! of an arrow function in the global scope, which the bytecode compiler takes like any other.
//! A `var` in it is one of the script, so its declarations become assignments: the script's
//! hoisting has made the variables already.
//!
//! What such a function cannot do is have the completion value of the statement. So this is only
//! done when nothing asks for that: when an expression statement follows, or in a script of the
//! host's. (A `javascript:` address that ends in a loop is the one place where it could be seen.)
use super::{frames::FnFrame, Abrupt, Env, Interp};
use crate::ast::{DeclKind, Expr, FnSource, ForInit, Function, Pattern, Stmt, SwitchCase};
use crate::value::Value;
use std::cell::{Cell, OnceCell, RefCell};
use std::rc::Rc;

impl Interp {
    /// Run the statement at `at` of a script as compiled code, or return `None` if it has to run
    /// in the tree-walker.
    pub(super) fn run_script_loop(&mut self, body: &[Stmt], at: usize, env: &Env) -> Option<Result<(), Abrupt>> {
        let unseen = self.in_host_script || body[at + 1..].iter().any(|next| matches!(next, Stmt::Expr(_)));
        if !unseen || !may_loop(&body[at]) || matches!(self.tier, crate::bytecode::Tier::Interp) {
            return None;
        }
        let src = {
            let frame: &FnFrame = self.fn_frames.last()?;
            let script = frame.extra.as_ref()?.script.as_ref()?;
            (!script.eval).then(|| script.src.clone())?
        };
        let mut loops = false;
        let statement = without_vars(&body[at], &mut loops)?;
        if !loops {
            return None;
        }
        let function = Rc::new(Function {
            name: None,
            params: Vec::new(),
            body: RefCell::new(Some(Rc::new(vec![statement]))),
            lazy: RefCell::new(None),
            lazy_error: OnceCell::new(),
            is_arrow: true,
            is_strict: self.flags.strict,
            expr_body: false,
            is_generator: false,
            is_async: false,
            is_method: true,
            is_fn_expr: false,
            source: FnSource::Range { src, start: 0, end: 0 },
            scan: Cell::new(0),
            hoist: RefCell::new(None),
            body_used: Cell::new(false),
            calls: Cell::new(0),
            code: OnceCell::new(),
            fn_maps: OnceCell::new(),
        });
        let chunk = crate::bytecode::compile(&function)?;
        let _ = function.code.set(Some(chunk));
        let function = self.make_function(function, env.clone());
        // The function's frame takes the place of the script's: stacks show one line for both.
        let frame = self.fn_frames.pop().expect("the script's frame");
        let site = std::mem::replace(&mut self.cur_site, frame.caller_site);
        let result = self.call(function, Value::Undefined, &[]);
        self.cur_site = site;
        self.fn_frames.push(frame);
        Some(result.map(|_| ()))
    }
}

impl Function {
    /// Whether this stands for a statement of a script. No function of a program's is both.
    pub(crate) fn is_script_part(&self) -> bool {
        self.is_arrow && self.is_method
    }
}

/// A quick look at whether `statement` can contain a loop.
fn may_loop(statement: &Stmt) -> bool {
    !matches!(
        statement,
        Stmt::Expr(_) | Stmt::VarDecl { .. } | Stmt::FuncDecl(_) | Stmt::ClassDecl(_) | Stmt::Empty | Stmt::Throw(..)
    )
}

/// `statement` with assignments in place of its `var` declarations, or `None` if a function
/// cannot stand in for it. `loops` is set if there is a loop in it.
fn without_vars(statement: &Stmt, loops: &mut bool) -> Option<Stmt> {
    let mut one = |statement: &Stmt| without_vars(statement, loops).map(Box::new);
    Some(match statement {
        Stmt::VarDecl { kind: DeclKind::Var, decls } => match assignments(decls)? {
            Some(assignments) => Stmt::Expr(assignments),
            None => Stmt::Empty,
        },
        Stmt::If { test, cons, alt } => Stmt::If {
            test: test.clone(),
            cons: one(cons)?,
            alt: match alt {
                Some(alt) => Some(one(alt)?),
                None => None,
            },
        },
        Stmt::Labeled { label, body } => Stmt::Labeled { label: label.clone(), body: one(body)? },
        Stmt::While { test, body } => {
            let body = one(body)?;
            *loops = true;
            Stmt::While { test: test.clone(), body }
        }
        Stmt::DoWhile { body, test } => {
            let body = one(body)?;
            *loops = true;
            Stmt::DoWhile { body, test: test.clone() }
        }
        Stmt::For { init, test, update, body } => {
            let body = one(body)?;
            *loops = true;
            let init = match init.as_deref() {
                Some(ForInit::VarDecl { kind: DeclKind::Var, decls }) => {
                    assignments(decls)?.map(|assignments| Box::new(ForInit::Expr(assignments)))
                }
                _ => init.clone(),
            };
            Stmt::For { init, test: test.clone(), update: update.clone(), body }
        }
        Stmt::ForInOf { decl, left, right, of, is_await: false, body } => {
            let body = one(body)?;
            *loops = true;
            let decl = decl.filter(|kind| *kind != DeclKind::Var);
            Stmt::ForInOf { decl, left: left.clone(), right: right.clone(), of: *of, is_await: false, body }
        }
        Stmt::Block(block) => Stmt::Block(all(block, loops)?),
        Stmt::Try { block, handler, finalizer } => Stmt::Try {
            block: all(block, loops)?,
            handler: match handler.as_deref() {
                Some((pattern, block)) => Some(Box::new((pattern.clone(), all(block, loops)?))),
                None => None,
            },
            finalizer: match finalizer {
                Some(block) => Some(all(block, loops)?),
                None => None,
            },
        },
        Stmt::Switch { disc, cases } => {
            let cases = cases.iter().map(|case| Some(SwitchCase { test: case.test.clone(), body: all(&case.body, loops)? }));
            Stmt::Switch { disc: disc.clone(), cases: cases.collect::<Option<_>>()? }
        }
        Stmt::VarDecl { kind: DeclKind::Let | DeclKind::Const, .. }
        | Stmt::Expr(_)
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Throw(..)
        | Stmt::ClassDecl(_)
        | Stmt::Empty
        | Stmt::Debugger => statement.clone(),
        // A function in a block can also be a variable of the script.
        _ => return None,
    })
}

fn all(statements: &[Stmt], loops: &mut bool) -> Option<Vec<Stmt>> {
    statements.iter().map(|statement| without_vars(statement, loops)).collect()
}

/// What the `var` declarations `decls` do when they run, if anything. The outer `None` is for
/// patterns, which are not taken apart here.
fn assignments(decls: &[(Pattern, Option<Expr>)]) -> Option<Option<Expr>> {
    let mut all = Vec::new();
    for (pattern, value) in decls {
        let Pattern::Ident(name) = pattern else { return None };
        if let Some(value) = value {
            all.push(Expr::Assign {
                op: "=",
                target: Box::new(Expr::Ident(name.clone())),
                value: Box::new(value.clone()),
            });
        }
    }
    Some(if all.len() > 1 { Some(Expr::Seq(all)) } else { all.pop() })
}

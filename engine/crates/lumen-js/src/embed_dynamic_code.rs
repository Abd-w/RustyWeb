//! The host's say when a script makes code from text: Content Security Policy and Trusted Types.

use std::rc::Rc;

use crate::interpreter::{Abrupt, Interp};
use crate::value::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeKind {
    DirectEval,
    IndirectEval,
    /// `Function` and its relatives for generators and async functions.
    Function,
}

/// What a script wants to compile.
pub struct DynamicCode {
    pub kind: CodeKind,
    /// The whole text. For a function, the parts below put together.
    pub source: String,
    pub params: Vec<String>,
    pub body: String,
    /// What the script passed for the parameters and the body.
    pub param_args: Vec<Value>,
    pub body_arg: Value,
}

/// Called on the engine's own thread, in the active realm.
pub trait CodePolicy {
    /// The code that `eval` finds in an object, if the object stands for some.
    fn code_of(&self, engine: &mut Interp, object: &Value) -> Result<Option<String>, Value>;
    fn allows(&self, engine: &mut Interp, code: DynamicCode) -> Result<bool, Value>;
}

impl Interp {
    pub fn set_code_policy(&mut self, policy: Option<Rc<dyn CodePolicy>>) {
        self.code_policy = policy;
    }

    /// Run `f` on the thread that the host's functions belong to.
    fn ask_host(&mut self, f: impl FnOnce(&mut Interp) -> Result<Value, Value> + 'static) -> Result<Value, Value> {
        if self.is_off_driver() { self.on_driver(f) } else { f(self) }
    }

    /// The code that `eval(arg)` runs, or `None` if it returns `arg`.
    pub(crate) fn code_to_eval(&mut self, arg: &Value, direct: bool) -> Result<Option<Value>, Abrupt> {
        let Some(policy) = self.code_policy.clone() else {
            return Ok(matches!(arg, Value::Str(_)).then(|| arg.clone()));
        };
        let code = match arg {
            Value::Str(_) => arg.clone(),
            Value::Obj(_) => {
                let (policy, object) = (policy.clone(), arg.clone());
                let code = self.ask_host(move |engine| {
                    Ok(policy.code_of(engine, &object)?.map_or(Value::Undefined, Value::from_string))
                });
                code.map_err(Abrupt::Throw)?
            }
            _ => return Ok(None),
        };
        let Value::Str(text) = &code else { return Ok(None) };
        let request = DynamicCode {
            kind: if direct { CodeKind::DirectEval } else { CodeKind::IndirectEval },
            source: text.to_string(),
            params: Vec::new(),
            body: text.to_string(),
            param_args: Vec::new(),
            body_arg: arg.clone(),
        };
        self.check_code(policy, request, "eval").map_err(Abrupt::Throw)?;
        Ok(Some(code))
    }

    /// Whether `Function(...args)` may make a function from `params` and `body`.
    pub(crate) fn check_dynamic_function(
        &mut self,
        args: &[Value],
        params: &[String],
        body: &str,
        prefix: &str,
    ) -> Result<(), Value> {
        let Some(policy) = self.code_policy.clone() else { return Ok(()) };
        let (body_arg, param_args) = args.split_last().map_or((Value::str(""), &[][..]), |(b, p)| (b.clone(), p));
        let request = DynamicCode {
            kind: CodeKind::Function,
            source: format!("{prefix} anonymous({}\n) {{\n{body}\n}}", params.join(",")),
            params: params.to_vec(),
            body: body.into(),
            param_args: param_args.to_vec(),
            body_arg,
        };
        self.check_code(policy, request, "Function")
    }

    fn check_code(&mut self, policy: Rc<dyn CodePolicy>, code: DynamicCode, name: &str) -> Result<(), Value> {
        match self.ask_host(move |engine| Ok(Value::Bool(policy.allows(engine, code)?)))? {
            Value::Bool(true) => Ok(()),
            _ => Err(self.make_error("EvalError", format!("call to {name}() blocked by CSP"))),
        }
    }
}

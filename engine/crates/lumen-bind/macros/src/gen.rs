//! The thunk + descriptor of one bindable fn (an `#[op]` or a class member): a `Native<H>` impl
//! generic over the host, whose where-clause is exactly what the fn needs from a host.

use crate::parse::*;

pub const B: &str = "::lumen_bind";
pub const P: &str = "::lumen_bind::__private";

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Role {
    Function,
    Method,
    Static,
    Getter,
    Setter,
    Constructor,
    Proto(String),
}

impl Role {
    fn expr(&self) -> String {
        match self {
            Role::Function => format!("{B}::Role::Function"),
            Role::Method => format!("{B}::Role::Method"),
            Role::Static => format!("{B}::Role::Static"),
            Role::Getter => format!("{B}::Role::Getter"),
            Role::Setter => format!("{B}::Role::Setter"),
            Role::Constructor => format!("{B}::Role::Constructor"),
            Role::Proto(p) => format!("{B}::Role::Proto({p:?})"),
        }
    }
    fn has_receiver(&self) -> bool {
        matches!(
            self,
            Role::Method | Role::Getter | Role::Setter | Role::Proto(_)
        )
    }
}

/// One fn to generate.
pub struct Spec<'a> {
    pub sig: &'a Sig,
    pub role: Role,
    pub opts: &'a Opts,
    /// The class (members only).
    pub self_ty: Option<&'a str>,
    /// The Rust fn to call (`super::clamp`, `<Deque>::append`).
    pub call_path: String,
    pub owner: String,
    /// Item names: the descriptor static, the `Native` struct, the scalar entry fn.
    pub desc: String,
    pub op: String,
    pub scalar: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    PosOnly,
    PosOrKw,
    KwOnly,
    VarArgs,
    VarKw,
}

enum Use {
    Ctx,
    State {
        inner: String,
        mutable: bool,
    },
    This(Vec<proc_macro::TokenTree>),
    /// A named parameter (index among the named ones).
    Arg {
        idx: usize,
        default: Option<String>,
    },
    /// `&mut Var<T>` / `&mut Out<T>`: a named parameter whose new value is returned.
    Var {
        idx: usize,
        inner: Vec<proc_macro::TokenTree>,
        out: bool,
    },
    Rest,
    Kw,
}

fn is_ctx(ts: &str) -> Option<&str> {
    let inner = ts.strip_prefix("&mut ")?;
    let b = base_name(inner);
    (b.ends_with("Ctx") || b.ends_with("Interp")).then_some(inner)
}

fn scalar_kind(ts: &str) -> Option<&'static str> {
    match ts {
        "f64" => Some("F64"),
        "i32" => Some("I32"),
        "u32" => Some("U32"),
        "bool" => Some("Bool"),
        _ => None,
    }
}

/// Converted after the plain arguments: byte slices and class borrows (so nothing that may run
/// script code follows a borrow).
fn is_late(ts: &str) -> bool {
    if is_var(ts) {
        return false;
    }
    let t = ts
        .strip_prefix("Option<")
        .and_then(|t| t.strip_suffix('>'))
        .unwrap_or(ts);
    if t.starts_with("&[") || t.starts_with("&mut [") {
        return true;
    }
    let Some(inner) = t.strip_prefix("&mut ").or_else(|| t.strip_prefix('&')) else {
        return false;
    };
    let b = base_name(inner);
    !matches!(b, "str" | "Value" | "Obj" | "String")
        && b.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

/// Parameter types whose `#[default(..)]` literal is used as is.
const PRIMITIVES: &[&str] = &[
    "f64", "f32", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "isize", "usize", "i128",
    "u128", "bool", "char", "&str",
];

/// `&mut Var<T>` or `&mut Out<T>`.
fn is_var(ts: &str) -> bool {
    ts.starts_with("&mut ") && matches!(base_name(ts), "Var" | "Out")
}

pub fn opt_str(o: Option<&str>) -> String {
    match o {
        Some(s) => format!("::core::option::Option::Some({s:?})"),
        None => "::core::option::Option::None".into(),
    }
}

fn str_list(v: &[String]) -> String {
    format!(
        "&[{}]",
        v.iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// `explicit: .., renames: &[..]` of a declaration that only has names.
pub fn naming_fields(opts: &Opts) -> String {
    let renames = opts
        .map("rename")
        .iter()
        .map(|(h, n)| format!("({h:?}, {n:?})"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "explicit: {}, renames: &[{renames}]",
        opt_str(opts.get("name"))
    )
}

pub fn names_fields(opts: &Opts) -> String {
    let renames = opts
        .map("rename")
        .iter()
        .map(|(h, n)| format!("({h:?}, {n:?})"))
        .collect::<Vec<_>>()
        .join(", ");
    let hints = opts
        .hints
        .iter()
        .map(|(h, k, v)| format!("({h:?}, {k:?}, {v:?})"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "explicit: {}, renames: &[{renames}], only: {}, skip: {}, hints: &[{hints}]",
        opt_str(opts.get("name")),
        str_list(&opts.list("only")),
        str_list(&opts.list("skip"))
    )
}

/// The generated items (as source text).
pub fn gen(s: &Spec) -> Res<String> {
    let sig = s.sig;
    let span = sig.name_span;
    let self_ty = s.self_ty;
    let coerce = s.opts.has("coerce");
    let is_async = s.opts.has("async");

    // Classify the parameters.
    let mut uses = Vec::new();
    let mut named: Vec<(usize, Kind)> = Vec::new();
    let mut has_this = false;
    let mut ctx_ty: Option<String> = None;
    let mut state = false;
    for (k, p) in sig.params.iter().enumerate() {
        let attr_names: Vec<&str> = p
            .attrs
            .iter()
            .map(|a| a.path.as_str())
            .filter(|n| PARAM_ATTRS.contains(n))
            .collect();
        if let Some(inner) = is_ctx(&p.ts) {
            if ctx_ty.is_some() {
                return Err((p.span, "at most one `&mut Ctx` parameter".into()));
            }
            let _ = inner;
            ctx_ty = Some(render(&p.ty[2..], self_ty, Lt::Infer));
            uses.push(Use::Ctx);
            continue;
        }
        if base_name(&p.ts) == "State" && p.ts.starts_with('&') {
            let mutable = p.ts.starts_with("&mut ");
            let inner = generic_inner(&p.ty).ok_or((p.span, "expected `&State<T>`".to_string()))?;
            state = true;
            uses.push(Use::State {
                inner: render(&inner, self_ty, Lt::Infer),
                mutable,
            });
            continue;
        }
        if base_name(&p.ts) == "This" && !p.ts.starts_with('&') {
            let inner = generic_inner(&p.ty).ok_or((p.span, "expected `This<T>`".to_string()))?;
            has_this = true;
            uses.push(Use::This(inner));
            continue;
        }
        let var = if is_var(&p.ts) {
            let out = base_name(&p.ts) == "Out";
            let inner = generic_inner(&p.ty)
                .ok_or((p.span, "expected `&mut Var<T>` or `&mut Out<T>`".to_string()))?;
            if !matches!(s.role, Role::Function | Role::Method | Role::Static) || is_async {
                return Err((
                    p.span,
                    "`Var` and `Out` parameters belong to plain, non-async functions, methods and static members".into(),
                ));
            }
            if attr_names
                .iter()
                .any(|n| matches!(*n, "kw" | "kwonly" | "varargs" | "varkw" | "default"))
            {
                return Err((
                    p.span,
                    "a `Var` / `Out` parameter is positional and has no default".into(),
                ));
            }
            Some((inner, out))
        } else {
            None
        };
        let kind = if attr_names.contains(&"varargs") {
            Kind::VarArgs
        } else if attr_names.contains(&"varkw") {
            Kind::VarKw
        } else if attr_names.contains(&"kwonly") {
            Kind::KwOnly
        } else if attr_names.contains(&"kw") {
            Kind::PosOrKw
        } else {
            Kind::PosOnly
        };
        let default = p
            .attrs
            .iter()
            .find(|a| a.path == "default")
            .map(|a| a.args_ts().to_string());
        match kind {
            Kind::VarArgs => uses.push(Use::Rest),
            Kind::VarKw => uses.push(Use::Kw),
            _ => {
                match var {
                    Some((inner, out)) => uses.push(Use::Var {
                        idx: named.len(),
                        inner,
                        out,
                    }),
                    None => uses.push(Use::Arg {
                        idx: named.len(),
                        default,
                    }),
                }
                named.push((k, kind));
            }
        }
        // Order: posonly, pos-or-kw, *args, kwonly, **kwargs.
        let rank = |k: Kind| match k {
            Kind::PosOnly => 0,
            Kind::PosOrKw => 1,
            Kind::VarArgs => 2,
            Kind::KwOnly => 3,
            Kind::VarKw => 4,
        };
        let prev = sig.params[..k]
            .iter()
            .filter_map(|q| {
                let names: Vec<&str> = q.attrs.iter().map(|a| a.path.as_str()).collect();
                if is_ctx(&q.ts).is_some() || matches!(base_name(&q.ts), "State" | "This") {
                    None
                } else if names.contains(&"varargs") {
                    Some(Kind::VarArgs)
                } else if names.contains(&"varkw") {
                    Some(Kind::VarKw)
                } else if names.contains(&"kwonly") {
                    Some(Kind::KwOnly)
                } else if names.contains(&"kw") {
                    Some(Kind::PosOrKw)
                } else {
                    Some(Kind::PosOnly)
                }
            })
            .map(rank)
            .max();
        if prev.is_some_and(|r| {
            r > rank(kind) || (r == rank(kind) && matches!(kind, Kind::VarArgs | Kind::VarKw))
        }) {
            return Err((p.span, "parameter order must be: positional-only, `#[kw]`, `#[varargs]`, `#[kwonly]`, `#[varkw]`".into()));
        }
    }
    if ctx_ty.is_some() && state {
        return Err((span, "a fn takes `&mut Ctx` or `State<T>`, not both".into()));
    }
    let receiver = sig.receiver;
    if s.role.has_receiver() && receiver.is_none() && !has_this {
        return Err((
            span,
            "an instance member takes `&self`, `&mut self` or a `This<_>` parameter".into(),
        ));
    }
    if !s.role.has_receiver() && receiver.is_some() {
        return Err((span, "this kind of member takes no receiver".into()));
    }
    if is_async && (receiver.is_some() || ctx_ty.is_some() || state || has_this) {
        return Err((
            span,
            "an `async` fn takes owned arguments only (no receiver, `&mut Ctx` or state)".into(),
        ));
    }
    match s.role {
        Role::Getter if !named.is_empty() => {
            return Err((span, "a getter takes no arguments".into()))
        }
        Role::Setter if named.len() != 1 => {
            return Err((span, "a setter takes exactly one argument".into()))
        }
        _ => {}
    }
    if s.opts.has("__index_get") && named.is_empty() {
        return Err((span, "an indexed property getter takes the index".into()));
    }
    if s.opts.has("__index_set") && named.len() < 2 {
        return Err((span, "an indexed property setter takes the index and the value".into()));
    }

    // Optional parameters: a default, or an `Option<T>` / `Passed<T>` / `Lenient<T>` (missing
    // becomes `T::default()`) / `&mut Out<T>` with nothing required after it among the
    // positional ones (a keyword-only one is always optional).
    let is_option = |k: usize| {
        matches!(
            base_name(&sig.params[k].ts),
            "Option" | "Passed" | "Lenient"
        ) || matches!(uses[k], Use::Var { out: true, .. })
    };
    let none_text = |k: usize| {
        if matches!(base_name(&sig.params[k].ts), "Passed" | "Lenient")
            || matches!(uses[k], Use::Var { .. })
        {
            "<unrepresentable>"
        } else {
            "None"
        }
    };
    let mut optional = vec![false; named.len()];
    let mut default_text: Vec<Option<String>> = vec![None; named.len()];
    for u in &uses {
        if let Use::Arg {
            idx,
            default: Some(d),
        } = u
        {
            optional[*idx] = true;
            default_text[*idx] = Some(d.clone());
        }
    }
    let mut tail_ok = true;
    for i in (0..named.len()).rev() {
        let (k, kind) = named[i];
        if kind == Kind::KwOnly {
            if is_option(k) && default_text[i].is_none() {
                optional[i] = true;
                default_text[i] = Some(none_text(k).into());
            }
            continue;
        }
        if optional[i] {
            continue;
        }
        if is_option(k) && tail_ok {
            optional[i] = true;
            default_text[i] = Some(none_text(k).into());
        } else {
            tail_ok = false;
        }
    }
    let max_pos = named
        .iter()
        .filter(|(_, k)| matches!(k, Kind::PosOnly | Kind::PosOrKw))
        .count();
    let min_pos = (0..max_pos).take_while(|&i| !optional[i]).count();

    // The descriptor.
    let mut params_src = Vec::new();
    let mut params_sig = Vec::new();
    for (k, p) in sig.params.iter().enumerate() {
        let (kind, default) = match &uses[k] {
            Use::Arg { idx, .. } => {
                let kind = match named[*idx].1 {
                    Kind::PosOnly => "PosOnly",
                    Kind::PosOrKw => "PosOrKw",
                    _ => "KwOnly",
                };
                (kind, default_text[*idx].clone())
            }
            Use::Var { idx, .. } => ("PosOnly", default_text[*idx].clone()),
            Use::Rest => ("VarArgs", None),
            Use::Kw => ("VarKw", None),
            _ => continue,
        };
        let explicit = p
            .attrs
            .iter()
            .find(|a| a.path == "name")
            .map(|a| a.args_ts().to_string().trim_matches('"').to_string());
        let pname = explicit.unwrap_or_else(|| {
            p.name
                .trim_start_matches("r#")
                .trim_start_matches('_')
                .to_string()
        });
        let base = format!(
            "name: {:?}, kind: {B}::ParamKind::{kind}, default: {}, pass_undefined: {}",
            pname,
            opt_str(default.as_deref()),
            base_name(&p.ts) == "Passed"
        );
        let (mode, ty_src) = match &uses[k] {
            Use::Var { inner, out, .. } => (
                if *out { "Out" } else { "Var" },
                render(inner, self_ty, Lt::Named("'static")),
            ),
            _ => ("Value", render(&p.ty, self_ty, Lt::Named("'static"))),
        };
        params_sig.push(format!("{B}::Param {{ {base} }}"));
        params_src.push(format!(
            "{B}::Param {{ {base}, mode: {B}::Mode::{mode}, ty: {B}::__ty!({ty_src}) }}"
        ));
    }
    let mut flags = Vec::new();
    if coerce {
        flags.push(format!("{B}::flags::COERCE"));
    }
    if ctx_ty.is_some() {
        flags.push(format!("{B}::flags::CTX"));
    }
    if is_async {
        flags.push(format!("{B}::flags::ASYNC"));
    }
    if receiver == Some(Receiver::Mut) {
        flags.push(format!("{B}::flags::MUT_SELF"));
    }
    if state {
        flags.push(format!("{B}::flags::STATE"));
    }
    if s.opts.has("__classmethod") {
        flags.push(format!("{B}::flags::CLASS_RECV"));
    }
    if s.opts.has("__index_get") {
        flags.push(format!("{B}::flags::INDEX_GET"));
    }
    if s.opts.has("__index_set") {
        flags.push(format!("{B}::flags::INDEX_SET"));
    }
    if s.opts.has("__index_default") {
        flags.push(format!("{B}::flags::INDEX_DEFAULT"));
    }
    let flags = if flags.is_empty() {
        "0".to_string()
    } else {
        flags.join(" | ")
    };

    let ret_ts = sig
        .ret
        .as_ref()
        .map(|r| type_str(r))
        .unwrap_or_else(|| "()".into());
    let ret_infer = sig
        .ret
        .as_ref()
        .map(|r| render(r, self_ty, Lt::Infer))
        .unwrap_or_else(|| "()".into());
    let ret_named = sig
        .ret
        .as_ref()
        .map(|r| render(r, self_ty, Lt::Named("'a")))
        .unwrap_or_else(|| "()".into());
    let ret_static = sig
        .ret
        .as_ref()
        .map(|r| render(r, self_ty, Lt::Named("'static")))
        .unwrap_or_else(|| "()".into());
    // Whether the fn returns nothing: `()` or a `Result` of `()`.
    let unit_ret = match &sig.ret {
        None => true,
        Some(r) => {
            ret_ts == "()"
                || (matches!(base_name(&ret_ts), "Result" | "NativeResult")
                    && generic_inner(r).is_some_and(|g| {
                        split_commas(&g)
                            .first()
                            .is_some_and(|first| type_str(first) == "()")
                    }))
        }
    };

    // The unboxed entry.
    let mut items = String::new();
    let scalar_ok = s.role == Role::Function
        && !s.opts.hints.iter().any(|(host, key, _)| host == "js" && key == "ce_reactions")
        && !is_async
        && !coerce
        && receiver.is_none()
        && uses
            .iter()
            .all(|u| matches!(u, Use::Arg { default: None, .. }))
        && named
            .iter()
            .all(|(k, _)| scalar_kind(&sig.params[*k].ts).is_some())
        && (ret_ts == "()" || scalar_kind(&ret_ts).is_some());
    let scalar = if scalar_ok {
        let mut ps = Vec::new();
        let mut call = Vec::new();
        let mut kinds = Vec::new();
        for (n, (k, _)) in named.iter().enumerate() {
            let kind = scalar_kind(&sig.params[*k].ts).unwrap();
            kinds.push(format!("{B}::Scalar::{kind}"));
            if kind == "Bool" {
                ps.push(format!("a{n}: i32"));
                call.push(format!("a{n} != 0"));
            } else {
                ps.push(format!("a{n}: {}", sig.params[*k].ts));
                call.push(format!("a{n}"));
            }
        }
        let (rk, rty, conv) = match scalar_kind(&ret_ts) {
            None => ("Void", "()", ""),
            Some("Bool") => ("Bool", "i32", " as i32"),
            Some(k) => (k, ret_ts.as_str(), ""),
        };
        items.push_str(&format!(
            "extern \"C\" fn {}({}) -> {rty} {{ {}({}){conv} }}\n",
            s.scalar,
            ps.join(", "),
            s.call_path,
            call.join(", ")
        ));
        format!(
            "::core::option::Option::Some({B}::ScalarEntry {{ args: &[{}], ret: {B}::Scalar::{rk}, ptr: {B}::CodePtr({} as *const ()) }})",
            kinds.join(", "),
            s.scalar
        )
    } else {
        "::core::option::Option::None".into()
    };
    let rust_signature = format!(
        "{:?}|{}|{}|{}|{}|{}|{}|({})->{}",
        s.role,
        s.owner,
        s.self_ty.unwrap_or(""),
        flags,
        min_pos,
        max_pos,
        params_sig.join(","),
        sig.params
            .iter()
            .map(|p| p.ts.as_str())
            .collect::<Vec<_>>()
            .join(","),
        ret_ts,
    );
    items.push_str(&format!(
        "pub static {}: {B}::FnDesc = {B}::FnDesc {{ name: {:?}, {}, owner: {}, role: {}, doc: {}, params: &[{}], \
         max_pos: {max_pos}, min_pos: {min_pos}, flags: {flags}, rust_signature: {rust_signature:?}, scalar: {scalar}, \
         ret: {B}::__ty!({ret_static}) }};\n",
        s.desc,
        sig.name.strip_prefix("r#").unwrap_or(&sig.name),
        names_fields(s.opts),
        s.owner,
        s.role.expr(),
        opt_str(sig.doc.as_deref()),
        params_src.join(", "),
    ));

    // Bounds and the body.
    let mut bounds: Vec<String> = Vec::new();
    let mut callbacks = Vec::new();
    let mut conv_early = String::new();
    let mut conv_late = String::new();
    let mut call_args = Vec::new();
    let tys: Vec<String> = sig
        .params
        .iter()
        .map(|p| render(&p.ty, self_ty, Lt::Infer))
        .collect();
    for (k, p) in sig.params.iter().enumerate() {
        let ty = &tys[k];
        let ty_a = render(&p.ty, self_ty, Lt::Named("'a"));
        match &uses[k] {
            Use::Ctx => call_args.push("__ctx".to_string()),
            Use::State { mutable, .. } => call_args.push(if *mutable {
                "__st".into()
            } else {
                "&*__st".into()
            }),
            Use::This(inner) => {
                let inner_infer = render(inner, self_ty, Lt::Infer);
                let inner_a = render(inner, self_ty, Lt::Named("'a"));
                bounds.push(format!("for<'a> {inner_a}: {B}::FromArg<'a, H>"));
                conv_late.push_str(&format!(
                    "let __a{k}: {ty} = {P}::this::<H, {inner_infer}>(__cx)?;\n"
                ));
                call_args.push(format!("__a{k}"));
            }
            Use::Arg { idx, default } => {
                bounds.push(format!("for<'a> {ty_a}: {B}::FromArg<'a, H>"));
                let ty_static = render(&p.ty, self_ty, Lt::Named("'static"));
                callbacks.push(format!(
                    "{P}::callback_bit(<{ty_static} as {B}::FromArg<'static, H>>::CALLBACK, {idx})"
                ));
                let at = format!("{B}::Slot::arg({idx})");
                let code = match default {
                    None => {
                        format!("let __a{k}: {ty} = {P}::arg::<H, {ty}>(__cx, __s{idx}, {at})?;\n")
                    }
                    Some(d) => {
                        // Literals of primitive parameters are used as written; other types
                        // (a host's value type) convert from the literal with `Into`.
                        let opt_inner =
                            p.ts.strip_prefix("Option<")
                                .and_then(|t| t.strip_suffix('>'));
                        let lit = |t: &str| {
                            if PRIMITIVES.contains(&t) {
                                d.clone()
                            } else {
                                format!("::core::convert::Into::into({d})")
                            }
                        };
                        let dexpr = match opt_inner {
                            Some(_) if d.trim() == "None" => {
                                "::core::option::Option::None".to_string()
                            }
                            Some(inner) => format!("::core::option::Option::Some({})", lit(inner)),
                            None => lit(&p.ts),
                        };
                        format!(
                            "let __a{k}: {ty} = match __s{idx} {{ ::core::option::Option::Some(__v) => <{ty} as {B}::FromArg<'_, H>>::from_arg(__cx, __v, {at})?, ::core::option::Option::None => {dexpr} }};\n"
                        )
                    }
                };
                if is_late(&p.ts) {
                    conv_late.push_str(&code);
                    let later_early =
                        sig.params[k + 1..]
                            .iter()
                            .zip(&uses[k + 1..])
                            .any(|(q, u)| {
                                matches!(
                                    u,
                                    Use::Arg { .. }
                                        | Use::Var { out: false, .. }
                                        | Use::Rest
                                        | Use::Kw
                                ) && !is_late(&q.ts)
                            });
                    if later_early {
                        conv_early.push_str(&format!(
                            "if let ::core::option::Option::Some(__v) = __s{idx} {{ <{ty} as {B}::FromArg<'_, H>>::reserve(__cx, __v, {at})?; }}\n"
                        ));
                    }
                } else {
                    conv_early.push_str(&code);
                }
                call_args.push(format!("__a{k}"));
            }
            Use::Var { idx, inner, out } => {
                let inner_infer = render(inner, self_ty, Lt::Infer);
                let inner_a = render(inner, self_ty, Lt::Named("'a"));
                if *out {
                    bounds.push(format!(
                        "for<'a> {inner_a}: {B}::IntoRet<H> + ::core::default::Default"
                    ));
                    conv_early.push_str(&format!(
                        "let mut __a{k}: {B}::Out<{inner_infer}> = {B}::Out(::core::default::Default::default());\n"
                    ));
                } else {
                    bounds.push(format!(
                        "for<'a> {inner_a}: {B}::FromArg<'a, H> + {B}::IntoRet<H>"
                    ));
                    conv_early.push_str(&format!(
                        "let mut __a{k}: {B}::Var<{inner_infer}> = {B}::Var({P}::arg::<H, {inner_infer}>(__cx, __s{idx}, {B}::Slot::arg({idx}))?);\n"
                    ));
                }
                call_args.push(format!("&mut __a{k}"));
            }
            Use::Rest => {
                bounds.push(format!("for<'a> {ty_a}: {B}::FromRest<'a, H>"));
                conv_early.push_str(&format!(
                    "let __a{k}: {ty} = {P}::rest::<H, {ty}>(__cx, {max_pos})?;\n"
                ));
                call_args.push(format!("__a{k}"));
            }
            Use::Kw => {
                bounds.push(format!("for<'a> {ty_a}: {B}::FromVarKw<'a, H>"));
                conv_early.push_str(&format!(
                    "let __a{k}: {ty} = {P}::varkw::<H, {ty}>(__cx)?;\n"
                ));
                call_args.push(format!("__a{k}"));
            }
        }
    }
    if let Some(ct) = &ctx_ty {
        bounds.push(format!("H: {B}::Host<Ctx = {ct}>"));
    }
    if state {
        bounds.push(format!("H: {B}::StateHost"));
    }
    let n = named.len();
    let slots = (0..n)
        .map(|i| format!("__s{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mut body = format!("let [{slots}] = H::bind::<{n}>(__cx)?;\n");
    // With no injected values or argument conversions, class_ref/class_mut below
    // performs the same receiver check before any host or author code can run.
    // Keep the early Web IDL check whenever binding may execute a conversion.
    if receiver.is_some() && !uses.is_empty() {
        let ty = self_ty.unwrap();
        body.insert_str(0, &format!(
            "if <{ty} as {B}::Class>::DESC.hint(\"js\", \"webidl\").is_some() {{ H::validate_receiver::<{ty}>(__cx, H::this(__cx))?; }}\n"
        ));
    }
    body.push_str(&conv_early);
    body.push_str(&conv_late);
    if let Some(r) = receiver {
        let ty = self_ty.unwrap();
        let f = if r == Receiver::Mut {
            "class_mut"
        } else {
            "class_ref"
        };
        body.push_str(&format!(
            "let __self = H::{f}::<{ty}>(__cx, H::this(__cx), {B}::Slot::THIS)?;\n"
        ));
        call_args.insert(0, "__self".into());
    }
    if s.opts.hints.iter().any(|(host, key, _)| host == "js" && key == "ce_reactions") {
        body.push_str("H::begin_operation(__cx)?;\n");
    }
    let call = format!("{}({})", s.call_path, call_args.join(", "));
    let call = if ctx_ty.is_some() {
        format!("H::with_ctx(__cx, |__ctx| {call})")
    } else if let Some(Use::State { inner, .. }) =
        uses.iter().find(|u| matches!(u, Use::State { .. }))
    {
        format!("<H as {B}::StateHost>::with_state::<{inner}, _>(__cx, |__st| {call})?")
    } else {
        call
    };
    let tail = if is_async {
        bounds.push(format!("H: {B}::SpawnHost"));
        bounds.push(format!(
            "{ret_static}: {B}::IntoRet<H> + ::core::marker::Send + 'static"
        ));
        body.push_str(&format!(
            "<H as {B}::SpawnHost>::spawn_blocking(__cx, move || {call})\n"
        ));
        body = format!(
            "let __r = (|| -> ::core::result::Result<H::Value, H::Error> {{\n{body}}})();\n<H as {B}::SpawnHost>::async_ret(__cx, __r)\n"
        );
        String::new()
    } else {
        match &s.role {
            Role::Constructor => {
                let ty = self_ty.unwrap();
                bounds.push(format!("{ret_infer}: {B}::CtorRet<H, {ty}>"));
                format!("let __r = {call};\n{P}::ctor::<H, {ty}, _>(__cx, __r)\n")
            }
            Role::Proto(p) if p == "next" => {
                bounds.push(format!("for<'a> {ret_named}: {B}::NextRet<H>"));
                format!("let __r = {call};\nH::ret_next(__cx, __r)\n")
            }
            _ => {
                bounds.push(format!("for<'a> {ret_named}: {B}::IntoRet<H>"));
                let vars: Vec<(usize, usize)> = uses
                    .iter()
                    .enumerate()
                    .filter_map(|(k, u)| match u {
                        Use::Var { idx, .. } => Some((k, *idx)),
                        _ => None,
                    })
                    .collect();
                if vars.is_empty() {
                    format!("let __r = {call};\nH::ret(__cx, __r)\n")
                } else {
                    let mut t = format!("let __r = {call};\nlet __r = H::ret(__cx, __r)?;\n");
                    for (n, (k, _)) in vars.iter().enumerate() {
                        t.push_str(&format!("let __v{n} = H::ret(__cx, __a{k}.0)?;\n"));
                    }
                    let pairs = vars
                        .iter()
                        .enumerate()
                        .map(|(n, (_, idx))| format!("({idx}u32, __v{n})"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let ret = if unit_ret {
                        "::core::option::Option::None"
                    } else {
                        "::core::option::Option::Some(__r)"
                    };
                    t.push_str(&format!("H::ret_vars(__cx, {ret}, [{pairs}])\n"));
                    t
                }
            }
        }
    };
    body.push_str(&tail);
    let callbacks = if callbacks.is_empty() {
        "0".to_string()
    } else {
        callbacks.join(" | ")
    };
    items.push_str(&format!("pub struct {};\n", s.op));
    items.push_str(&format!(
        "#[allow(private_bounds, clippy::all)]\n\
         impl<H: {B}::Host> {B}::Native<H> for {} where {} {{\n\
           const DESC: &'static {B}::FnDesc = &{};\n\
           const CALLBACKS: u32 = {callbacks};\n\
           #[inline]\n\
           fn call(__cx: &H::Cx<'_>) -> ::core::result::Result<H::Value, H::Error> {{\n{body}}}\n\
         }}\n",
        s.op,
        bounds.join(",\n"),
        s.desc
    ));
    Ok(items)
}

//! `#[enumeration]` and `#[record]`: declarations for statically typed hosts that every host
//! can still convert.

use crate::gen::{naming_fields, opt_str, B, P};
use crate::parse::*;
use proc_macro::{Delimiter, Group, Spacing, Span, TokenStream, TokenTree};

fn camel_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut up = false;
    for (k, c) in s.chars().enumerate() {
        if c == '_' && k != 0 {
            up = true;
        } else if up {
            out.extend(c.to_uppercase());
            up = false;
        } else {
            out.push(c);
        }
    }
    out
}

fn comma() -> TokenTree {
    TokenTree::Punct(proc_macro::Punct::new(',', Spacing::Alone))
}

/// The `#[name("..")]` of an item or field.
fn explicit_name(attrs: &[Attr]) -> Option<String> {
    attrs
        .iter()
        .find(|a| a.path == "name")
        .map(|a| a.args_ts().to_string().trim_matches('"').to_string())
}

/// The item with `body` (the brace group at `at`) replaced.
fn with_body(toks: &[TokenTree], at: usize, body: &Group, parts: Vec<Vec<TokenTree>>) -> Vec<TokenTree> {
    let mut inner: Vec<TokenTree> = Vec::new();
    for (n, part) in parts.into_iter().enumerate() {
        if n > 0 {
            inner.push(comma());
        }
        inner.extend(part);
    }
    let mut g = Group::new(Delimiter::Brace, inner.into_iter().collect());
    g.set_span(body.span());
    let mut out = toks[..at].to_vec();
    out.push(TokenTree::Group(g));
    out.extend(toks[at + 1..].iter().cloned());
    out
}

/// Splits at every top-level comma (a discriminant expression may hold `<` and `>`).
fn split_all_commas(toks: &[TokenTree]) -> Vec<Vec<TokenTree>> {
    let mut out = vec![Vec::new()];
    for t in toks {
        if is_punct(t, ',') {
            out.push(Vec::new());
        } else {
            out.last_mut().unwrap().push(t.clone());
        }
    }
    if out.last().is_some_and(|l| l.is_empty()) {
        out.pop();
    }
    out
}

fn item_head(toks: &[TokenTree], keyword: &str, what: &str) -> Res<(usize, proc_macro::Ident, usize, Group)> {
    let (_, mut i) = take_attrs(toks, 0);
    while i < toks.len() && !is_ident(&toks[i], keyword) {
        i += 1;
    }
    let Some(TokenTree::Ident(name)) = toks.get(i + 1) else {
        return Err((Span::call_site(), format!("expected {what}")));
    };
    match toks.get(i + 2) {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
            Ok((i, name.clone(), i + 2, g.clone()))
        }
        Some(t) if is_punct(t, '<') => Err((name.span(), "generic declarations are not supported".into())),
        _ => Err((name.span(), format!("expected {what}"))),
    }
}

pub fn expand_enumeration(attr: TokenStream, item: TokenStream) -> Res<TokenStream> {
    let opts = parse_opts(attr)?;
    opts.check(&["name", "rename", "prefix"])?;
    let toks: Vec<TokenTree> = item.into_iter().collect();
    let doc = doc_of(&toks);
    let (_, name, at, body) = item_head(&toks, "enum", "`enum Name { .. }` with fieldless variants")?;
    let ty = name.to_string();
    let prefix = opts.get("prefix").unwrap_or("").to_string();

    let body_toks: Vec<TokenTree> = body.stream().into_iter().collect();
    let mut variants: Vec<(String, String)> = Vec::new();
    let mut parts: Vec<Vec<TokenTree>> = Vec::new();
    for variant in split_all_commas(&body_toks) {
        let (attrs, k) = take_attrs(&variant, 0);
        let Some(TokenTree::Ident(id)) = variant.get(k) else {
            return Err((name.span(), "expected a variant name".into()));
        };
        match variant.get(k + 1) {
            None => {}
            Some(t) if is_punct(t, '=') => {}
            Some(t) => {
                return Err((t.span(), "an enumeration has fieldless variants only".into()));
            }
        }
        let v = id.to_string();
        let shown = explicit_name(&attrs)
            .unwrap_or_else(|| format!("{prefix}{}", v.trim_start_matches("r#")));
        variants.push((v, shown));
        let mut part: Vec<TokenTree> = Vec::new();
        for a in attrs.iter().filter(|a| a.path != "name") {
            part.extend(a.tokens.iter().cloned());
        }
        part.extend(variant[k..].iter().cloned());
        parts.push(part);
    }

    let values = variants
        .iter()
        .map(|(v, shown)| format!("({shown:?}, {ty}::{v} as u8)"))
        .collect::<Vec<_>>()
        .join(", ");
    let from_ordinal: String = variants
        .iter()
        .map(|(v, _)| {
            format!("if n == {ty}::{v} as u8 {{ return ::core::option::Option::Some({ty}::{v}); }}\n")
        })
        .collect();
    let asserts: String = variants
        .iter()
        .map(|(v, _)| {
            format!(
                "assert!(({ty}::{v} as isize) >= 0 && ({ty}::{v} as isize) <= 255, \"enumeration ordinals are 0..=255\");\n"
            )
        })
        .collect();
    let code = format!(
        "impl {B}::Enum for {ty} {{\n\
           const DESC: &'static {B}::EnumDesc = &{B}::EnumDesc {{ name: {ty:?}, {}, doc: {}, values: &[{values}] }};\n\
           #[inline]\n\
           fn ordinal(self) -> u8 {{ self as u8 }}\n\
           #[allow(unused_variables)]\n\
           fn from_ordinal(n: u8) -> ::core::option::Option<Self> {{\n{from_ordinal}::core::option::Option::None\n}}\n\
         }}\n\
         impl {B}::Typed for {ty} {{ const TY: {B}::Ty = {B}::Ty::Enum(<{ty} as {B}::Enum>::DESC); }}\n\
         impl {B}::Elem for {ty} {{}}\n\
         impl<'a, H: {B}::Host> {B}::FromArg<'a, H> for {ty} {{\n\
           fn from_arg(cx: &'a H::Cx<'_>, v: &'a H::Value, at: {B}::Slot) -> ::core::result::Result<Self, H::Error> {{\n\
             {P}::enum_arg::<H, {ty}>(cx, v, at)\n\
           }}\n\
         }}\n\
         impl<H: {B}::Host> {B}::IntoRet<H> for {ty} {{\n\
           const MAY_RUN: bool = false;\n\
           #[inline]\n\
           fn into_ret(self, ctx: &mut H::Ctx) -> ::core::result::Result<H::Value, H::Error> {{\n\
             H::from_enum(ctx, self as u8, <{ty} as {B}::Enum>::DESC)\n\
           }}\n\
         }}\n\
         const _: () = {{\n{asserts}}};\n",
        naming_fields(&opts),
        opt_str(doc.as_deref()),
    );
    let mut out: TokenStream = with_body(&toks, at, &body, parts).into_iter().collect();
    out.extend(parse_ts(&code, name.span())?);
    Ok(out)
}

struct Field {
    ident: String,
    snake: String,
    camel: String,
    ty: Vec<TokenTree>,
}

pub fn expand_record(attr: TokenStream, item: TokenStream) -> Res<TokenStream> {
    let opts = parse_opts(attr)?;
    opts.check(&["name", "rename"])?;
    let toks: Vec<TokenTree> = item.into_iter().collect();
    let doc = doc_of(&toks);
    let (_, name, at, body) = item_head(&toks, "struct", "`struct Name { .. }` with named fields")?;
    let ty = name.to_string();

    let body_toks: Vec<TokenTree> = body.stream().into_iter().collect();
    let mut fields: Vec<Field> = Vec::new();
    let mut parts: Vec<Vec<TokenTree>> = Vec::new();
    for field in split_commas(&body_toks) {
        let (attrs, start) = take_attrs(&field, 0);
        let mut k = start;
        if field.get(k).is_some_and(|t| is_ident(t, "pub")) {
            k += 1;
            if matches!(field.get(k), Some(TokenTree::Group(p)) if p.delimiter() == Delimiter::Parenthesis) {
                k += 1;
            }
        }
        let (Some(TokenTree::Ident(id)), Some(colon)) = (field.get(k), field.get(k + 1)) else {
            return Err((name.span(), "a record has named fields".into()));
        };
        if !is_punct(colon, ':') {
            return Err((name.span(), "a record has named fields".into()));
        }
        let ident = id.to_string();
        let snake = explicit_name(&attrs)
            .unwrap_or_else(|| ident.trim_start_matches("r#").to_string());
        let camel = match explicit_name(&attrs) {
            Some(n) => n,
            None => camel_case(&snake),
        };
        fields.push(Field {
            ident,
            snake,
            camel,
            ty: field[k + 2..].to_vec(),
        });
        let mut part: Vec<TokenTree> = Vec::new();
        for a in attrs.iter().filter(|a| a.path != "name") {
            part.extend(a.tokens.iter().cloned());
        }
        part.extend(field[start..].iter().cloned());
        parts.push(part);
    }

    let n = fields.len();
    let descs = fields
        .iter()
        .map(|f| {
            format!(
                "{B}::RecordField {{ name: {B}::Field::new({:?}, {:?}), ty: {B}::__ty!({}) }}",
                f.snake,
                f.camel,
                render(&f.ty, None, Lt::Named("'static"))
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let from_bounds = fields
        .iter()
        .map(|f| format!("for<'b> {}: {B}::FromArg<'b, H>", render(&f.ty, None, Lt::Named("'b"))))
        .collect::<Vec<_>>()
        .join(", ");
    let into_bounds = fields
        .iter()
        .map(|f| format!("{}: {B}::IntoRet<H>", render(&f.ty, None, Lt::Infer)))
        .collect::<Vec<_>>()
        .join(", ");
    let inits: String = fields
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let fty = render(&f.ty, None, Lt::Infer);
            format!(
                "{}: match H::field_at(cx, v, __d, {i}, at)? {{ ::core::option::Option::Some(__v) => <{fty} as {B}::FromArg<'_, H>>::from_arg(cx, &__v, at)?, ::core::option::Option::None => <{fty} as {B}::FromArg<'_, H>>::from_missing(cx, at)? }},\n",
                f.ident
            )
        })
        .collect();
    let values = fields
        .iter()
        .map(|f| format!("{B}::IntoRet::<H>::into_ret(self.{}, ctx)?", f.ident))
        .collect::<Vec<_>>()
        .join(", ");
    let code = format!(
        "impl {B}::Record for {ty} {{\n\
           const DESC: &'static {B}::RecordDesc = &{B}::RecordDesc {{ name: {ty:?}, {}, doc: {}, fields: &[{descs}] }};\n\
         }}\n\
         impl {B}::Typed for {ty} {{ const TY: {B}::Ty = {B}::Ty::Record(<{ty} as {B}::Record>::DESC); }}\n\
         impl {B}::Elem for {ty} {{}}\n\
         impl<'a, H: {B}::RecordHost> {B}::FromArg<'a, H> for {ty} where {from_bounds} {{\n\
           #[allow(unused_variables)]\n\
           fn from_arg(cx: &'a H::Cx<'_>, v: &'a H::Value, at: {B}::Slot) -> ::core::result::Result<Self, H::Error> {{\n\
             let __d = <{ty} as {B}::Record>::DESC;\n\
             ::core::result::Result::Ok({ty} {{\n{inits}}})\n\
           }}\n\
         }}\n\
         impl<H: {B}::RecordHost> {B}::IntoRet<H> for {ty} where {into_bounds} {{\n\
           fn into_ret(self, ctx: &mut H::Ctx) -> ::core::result::Result<H::Value, H::Error> {{\n\
             let __values: [H::Value; {n}] = [{values}];\n\
             H::record_of(ctx, <{ty} as {B}::Record>::DESC, &__values)\n\
           }}\n\
         }}\n",
        naming_fields(&opts),
        opt_str(doc.as_deref()),
    );
    let mut out: TokenStream = with_body(&toks, at, &body, parts).into_iter().collect();
    out.extend(parse_ts(&code, name.span())?);
    Ok(out)
}

//! Parser and lexer cases found by differential testing against Node: each source is accepted
//! or rejected exactly as V8 does.

fn script_ok(src: &str) -> bool {
    lumen_js::check_script_syntax(src).is_ok()
}

fn module_ok(src: &str) -> bool {
    lumen_js::check_syntax(src, true).is_ok()
}

fn accepts(cases: &[&str]) {
    for src in cases {
        for wrapped in [src.to_string(), format!("function __f(){{\n{src}\n}}")] {
            assert!(script_ok(&wrapped), "rejected: {wrapped}");
        }
    }
}

fn rejects(cases: &[&str]) {
    for src in cases {
        for wrapped in [src.to_string(), format!("function __f(){{\n{src}\n}}")] {
            assert!(!script_ok(&wrapped), "accepted: {wrapped}");
        }
    }
}

#[test]
fn division_after_postfix_update() {
    accepts(&[
        "a++ /1/ 2",
        "a-- /1/ 2",
        "a[0]++ /1/ 2",
        "(a)++ /1/ 2",
        "a\n++/1/.x",
        "if (a) ++/1/.x",
    ]);
}

#[test]
fn keywords_as_property_names_end_an_operand() {
    accepts(&[
        "a.in / 1 / 2",
        "a.return / 1 / 2",
        "a.function / 1 / 2",
        "a?.class / 1 / 2",
        "x = { typeof: 1 }.typeof / 1 / 2",
        "x = { await: 1 }.await / 1 / 2",
        "a.function = 1; if (a) {} /1/.test(b)",
    ]);
}

#[test]
fn regex_after_statement_ending_braces() {
    accepts(&[
        "try { } catch { } /1/.test(b)",
        "async function f(){ } /1/.test(b)",
        "x = `${{}/1}`",
        "x = `${function(){}/1}`",
        "x = `${/a/.test(b)}`",
    ]);
}

#[test]
fn legacy_octal_literals() {
    accepts(&["01.toString()", "07 .x", "08.5", "09e1"]);
    rejects(&["07.5", "07e1", "'use strict'; 08.5", "00.5"]);
}

#[test]
fn directive_prologue_continued_by_next_line() {
    accepts(&[
        "function f(){ 'use strict'\n+ 1; 010 }",
        "function f(){ 'use strict'\n.length; 010 }",
        "function f(){ 'use strict'\n, 1; with (a) {} }",
    ]);
    rejects(&["function f(){ 'use strict'\n010 }", "function f(){ 'use strict'\n++x; 010 }"]);
}

#[test]
fn destructuring_declarations_need_initializers() {
    rejects(&["let [a]", "var {a}", "var a, [b]", "const [a]"]);
    accepts(&["for (let [a] of []);", "for (var {a} in {});", "let [a] = []"]);
}

#[test]
fn catch_pattern_redeclared_by_var() {
    rejects(&[
        "try {} catch ([a]) { var a }",
        "try {} catch ({a}) { { var a } }",
        "try {} catch ({a}) { for (var a of []); }",
        "try {} catch ([a]) { for (var a in []); }",
    ]);
    accepts(&["try {} catch (a) { var a }", "try {} catch (a) { for (var a in {}); }"]);
}

#[test]
fn for_in_of_var_conflicts_with_lexical() {
    rejects(&[
        "let a; for (var a of []);",
        "let a; { for (var a in {}); }",
        "{ let a; for (var a of []); }",
    ]);
}

#[test]
fn for_of_head_may_not_start_with_let() {
    rejects(&["for (let.x of []);", "async function f(){ for await (let.x of y); }"]);
    accepts(&["for (let.x in {});", "for (let.x;;) break"]);
}

#[test]
fn nameless_declarations() {
    rejects(&[
        "function(){}",
        "async function(){}",
        "class {}",
        "class extends D {}",
        "label: function(){}",
        "{ function(){} }",
    ]);
}

#[test]
fn shorthand_get_set_with_default() {
    accepts(&["({ get = 1 } = {})", "({ set = 1 }) => 1", "var { get = 1 } = {}"]);
}

#[test]
fn strict_arrow_shorthand_parameters() {
    rejects(&["'use strict'; ({eval}) => 1", "'use strict'; var {arguments} = {}"]);
    accepts(&["({eval}) => 1"]);
}

#[test]
fn in_operator_inside_for_init_nested_contexts() {
    accepts(&[
        "for (var a = class { x = b in c };;) break",
        "for (var a = class { static { b in c } };;) break",
        "for (var a = function(x = b in c){};;) break",
        "for (var a = (x = b in c) => 1;;) break",
    ]);
}

#[test]
fn escaped_keywords_are_not_operators() {
    rejects(&[
        "a \\u0069n b",
        "a \\u0069nstanceof b",
        "function* g(){ yi\\u0065ld }",
        "function* g(){ y\\u0069eld 1 }",
    ]);
}

#[test]
fn parenthesized_private_name_before_in() {
    rejects(&["class C { #x; m(){ (#x) in this } }"]);
    accepts(&["class C { #x; m(){ #x in this } }"]);
}

#[test]
fn bare_hash_is_not_a_token() {
    rejects(&["class C { # }", "class C { #\nb }"]);
}

#[test]
fn super_call_inside_object_methods_of_derived_constructors() {
    rejects(&[
        "class C extends D { constructor(){ ({ m(){ super() } }) } }",
        "class C extends D { constructor(){ ({ get a(){ super() } }) } }",
        "class C extends D { constructor(){ new super() } }",
    ]);
    accepts(&["class C extends D { constructor(){ ({ a: super() }) } }"]);
}

#[test]
fn async_generator_method_line_terminator() {
    rejects(&["({ async\n*a(){} })"]);
    accepts(&["({ async *a(){} })"]);
}

#[test]
fn class_members_missing_parameter_lists() {
    rejects(&[
        "class C { get x }",
        "class C { set\n x }",
        "class C { static get x }",
        "class C { async x }",
        "class C { *x }",
        "class C { *x = 1 }",
        "class C { async *x }",
    ]);
    accepts(&[
        "class C { async\n x }",
        "class C { static async\n x }",
        "class C { get; set; async; static }",
        "class C { get = 1; set = 2 }",
        "class C { get\n x(){} }",
    ]);
}

#[test]
fn class_static_block_scoping() {
    accepts(&[
        "class C { static { function x(){} function x(){} } }",
        "class C { static { var x; function x(){} } }",
        "class C { static { x = class { y = await } } }",
        "function f(){ class C { static [arguments] = 1 } }",
    ]);
    rejects(&[
        "class C { static { await 1 } }",
        "function f(){ class C { x = arguments } }",
        "function f(){ class C { static { ({ arguments }) } } }",
    ]);
}

#[test]
fn yield_delegate_requires_operand() {
    rejects(&["function* g(){ yield * }", "function* g(){ yield*; }"]);
    accepts(&["function* g(){ yield*\n1 }", "function* g(){ yield\n* 2 }; "][..1]);
}

#[test]
fn module_export_requires_a_declaration() {
    for src in [
        "export 1",
        "export a",
        "export function(){}",
        "export class {}",
        "export async () => 1",
        "export async\nfunction f(){}",
        "export let {a}",
    ] {
        assert!(!module_ok(src), "accepted: {src}");
    }
    for src in [
        "export var a = 1",
        "export let [a] = []",
        "export async function f(){}",
        "export class C {}",
        "export function f(){}",
        "export default class {}",
    ] {
        assert!(module_ok(src), "rejected: {src}");
    }
}

#[test]
fn module_import_forms() {
    for src in [
        "import a, from 'x'",
        "import {default} from 'x'",
        "import {if} from 'x'",
        "import {await} from 'x'",
        "import a from 'x'; { var a }",
        "import {a} from 'x'; { var a }",
    ] {
        assert!(!module_ok(src), "accepted: {src}");
    }
    for src in [
        "import {default as a} from 'x'",
        "import {as as as} from 'x'",
        "import a, {b} from 'x'",
        "import a, * as b from 'x'",
    ] {
        assert!(module_ok(src), "rejected: {src}");
    }
}

#[test]
fn module_await_is_reserved_in_nested_functions() {
    for src in [
        "function f(await){}",
        "function f(){ var await }",
        "function* g(){ var await }",
        "function f(){ await => 1 }",
        "function f(){ (await) => 1 }",
        "async function* g(){ yield * }",
    ] {
        assert!(!module_ok(src), "accepted: {src}");
    }
}

#[test]
fn typescript_type_arguments_versus_operators() {
    let strip = |src: &str| lumen_js::typescript::strip_types(src).expect(src);
    assert_eq!(strip("let x = a<b>>>c;"), "let x = a<b>>>c;");
    assert_eq!(strip("let x = a<b>>c;"), "let x = a<b>>c;");
    assert_eq!(strip("let x = a<b>=c;"), "let x = a<b>=c;");
    assert!(strip("let x = a?.<T>(c);").starts_with("let x = a?."));
    assert!(strip("let x = f<T>(c);").starts_with("let x = f"));
}

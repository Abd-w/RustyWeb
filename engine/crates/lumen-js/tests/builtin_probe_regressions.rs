//! Differential-probe regressions with expected values taken from V8: builtin and
//! evaluation-order cases that had no tests, run on every tier configuration.
use lumen_js::{bytecode::Tier, Completion, Engine, JitMode};

fn run(engine: &mut Engine, source: &str) -> String {
    match engine.eval(source, false).expect("evaluate") {
        Completion::Value(value) => value,
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

fn check(source: &str, expected: &str) {
    let configs = [
        (Tier::Interp, 0, JitMode::Disabled),
        (Tier::Bytecode, 0, JitMode::Disabled),
        (Tier::Bytecode, 3, JitMode::Disabled),
        (Tier::Bytecode, 0, JitMode::Eager),
    ];
    for (tier, threshold, jit) in configs {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(threshold);
        engine.set_jit_mode(jit);
        let got = run(&mut engine, source);
        assert_eq!(got, expected, "{tier:?} threshold {threshold} {jit:?}");
    }
}

#[test]
fn math_edge_cases() {
    check(
        r#"[Math.fround(5.5e-46),Math.fround(1.1),Math.fround(-0),Math.clz32(0),Math.clz32(-1),Math.clz32(0.5),Math.imul(0xffffffff,5),Math.hypot(),Math.hypot(NaN,Infinity),Math.hypot(3,4),Math.hypot(-0),Math.round(-0.5),Math.round(0.49999999999999994),Math.round(2.5),Math.round(-2.5),Math.max(-0,0),Math.min(0,-0),Math.sign(-0),Math.atan2(-0,-0),Math.atan2(0,-0),Math.pow(1,Infinity),Math.pow(NaN,0),Math.cbrt(-8),Math.trunc(-0.9),Math.expm1(-0),Math.log1p(-1),Math.atanh(1),Math.acosh(0.5),Math.sqrt(-0),Math.ceil(-0.5),2**-1074,2**1024,(-8)**(1/3)].map(x=>Object.is(x,-0)?'-0':String(x)).join()"#,
        r#"0,1.100000023841858,-0,32,0,32,-5,0,Infinity,5,0,-0,0,3,-2,0,-0,-0,-3.141592653589793,3.141592653589793,NaN,1,-2,-0,-0,-Infinity,Infinity,NaN,-0,-0,5e-324,Infinity,NaN"#,
    );
}

#[test]
fn number_format_edges() {
    check(
        r#"[(1.005).toFixed(2),(-1.5).toFixed(0),(2.5).toFixed(0),(1e21).toFixed(2),(123.456).toFixed(10),(-0.0000001).toFixed(2),(8.345).toFixed(2),(123.456).toPrecision(4),(0.00001234).toPrecision(2),(1e21).toPrecision(3),(123456).toPrecision(2),(-0).toPrecision(3),(1.25).toPrecision(2),(1e-7).toPrecision(1),(123456).toExponential(2),(0).toExponential(),(1.5).toExponential(0),(2.5).toExponential(0),(-1e-7).toExponential(),(NaN).toExponential(2),(12345).toExponential(),(1.255).toExponential(2),String(1e21),String(1e-7),String(-1e-7),String(5e-324),String(0.1+0.2),String(-0),(-0).toFixed(2)].join()"#,
        r#"1.00,-2,3,1e+21,123.4560000000,-0.00,8.35,123.5,0.000012,1.00e+21,1.2e+5,0.00,1.3,1e-7,1.23e+5,0e+0,2e+0,3e+0,-1e-7,NaN,1.2345e+4,1.25e+0,1e+21,1e-7,-1e-7,5e-324,0.30000000000000004,0,0.00"#,
    );
}

#[test]
fn parse_number_edges() {
    check(
        r#"[parseInt('0x1f'),parseInt('0x'),parseInt('  -12abc'),parseInt('1e3'),parseInt(null,36),parseInt('11',2),parseInt('11',1),parseInt('11',37),parseInt('-0'),parseInt(0.0000005),parseInt('0b11'),parseInt('1_0'),parseInt('z',36),parseInt('Infinity'),parseFloat('.5'),parseFloat('5.'),parseFloat('-.5e-2x'),parseFloat('Infinityx'),parseFloat('0x10'),parseFloat('1e'),parseFloat('+-1'),parseFloat('1_0'),Number(''),Number(' '),Number('0x10'),Number('0b101'),Number('0o17'),Number('-0x10'),Number('1_0'),Number('.'),Number('+.5'),Number('5.'),Number('infinity'),Number('1n'),Number([]),Number([5]),Number([1,2]),Number('0x'),Number('-')].join()"#,
        r#"31,NaN,-12,1,1112745,3,NaN,NaN,0,5,0,1,35,NaN,0.5,5,-0.005,Infinity,0,1,NaN,1,0,0,16,5,15,NaN,NaN,NaN,0.5,5,NaN,NaN,0,5,NaN,NaN,NaN"#,
    );
}

#[test]
fn bigint_mixing() {
    check(
        r#"(()=>{var r=[];for(var f of [()=>1n+1,()=>BigInt(1.5),()=>BigInt('1.5'),()=>+1n,()=>1n>>>1n,()=>1n/0n,()=>BigInt(''),()=>BigInt(' 12 '),()=>2n**-1n,()=>Math.max(1n)]){try{r.push(String(f()))}catch(e){r.push(e.name)}}return r.join()+'|'+[1n<2,2n>1.5,1n==1,1n=='1',1n===1,0n=='',-7n/2n,-7n%3n,-7n>>1n,2n**64n,BigInt.asUintN(8,-1n),BigInt.asIntN(8,255n),1n<'2',NaN<1n,(2n**64n)>1e19,(2n**64n)==1.8446744073709552e19,BigInt(1e21),(255n).toString(16),(-255n).toString(2),BigInt.asUintN(64,-1n)].join()})()"#,
        r#"TypeError,RangeError,SyntaxError,TypeError,TypeError,RangeError,0,12,RangeError,TypeError|true,true,true,true,false,true,-3,-1,-4,18446744073709551616,255,-1,true,false,true,true,1000000000000000000000,ff,-11111111,18446744073709551615"#,
    );
}

#[test]
fn string_pad_at_normalize() {
    check(
        r#"['5'.padStart(3,'0'),'5'.padEnd(3,'ab'),'abc'.padStart(2),'a'.padStart(5,''),'a'.padStart(5,'xyz'),'a'.padStart(-1),'a'.padEnd(3,undefined),'a'.padStart(3,null),'abc'.at(-1),'abc'.at(3),'abc'.at(-4),'abc'.at(1.9),'\u1E9B\u0323'.normalize('NFC').length,'\u1E9B\u0323'.normalize('NFD').length,'\u1E9B\u0323'.normalize('NFKC').length,'\u1E9B\u0323'.normalize('NFKD').length,'\uFB01'.normalize('NFKC'),'\u00C5'.normalize('NFD').length,'\uAC00'.normalize('NFD').length,'a'.normalize(undefined)].join()"#,
        r#"005,5ab,abc,a,xyzxa,a,a  ,nua,c,,,b,2,3,1,3,fi,2,2,a"#,
    );
}

#[test]
fn string_surrogates_uri() {
    check(
        r#"(()=>{var s='a\ud83d\ude00b\ud83d';return [s.length,[...s].length,s.codePointAt(1),s.codePointAt(2),s.codePointAt(4),s.isWellFormed(),s.toWellFormed().charCodeAt(4),s.split('').length,s.slice(1,2).length,s.lastIndexOf('\ude00'),encodeURIComponent('\ud83d\ude00'),escape('\ud83d\ude00é'),unescape('%u0041%E9%zz'),decodeURI('%41%2f%23'),decodeURIComponent('%41%2f%23'),encodeURI('a b#?&[]'),encodeURIComponent("-_.!~*'()")].join()})()"#,
        r#"5,4,128512,56832,55357,false,65533,5,1,2,%F0%9F%98%80,%uD83D%uDE00%E9,Aé%zz,A%2f%23,A/#,a%20b#?&%5B%5D,-_.!~*'()"#,
    );
}

#[test]
fn string_replace_split() {
    check(
        r#"['aaa'.replaceAll('a','$&$&'),'aaa'.replaceAll('','-'),'a.b'.replaceAll('.','$$'),'abc'.replace('b',"$`|$'|$0|$1|$<x>"),'abc'.replace(/(?<x>b)/,'[$<x>][$<y>][$1][$2][$01][$10]'),'aaa'.replace('a',()=>'$&'),'abc'.split('',2).join('-'),'a,b,'.split(',').length,''.split('').length,''.split('a').length,'abc'.split(undefined,0).length,'abc'.split('b',-1).join('-'),'abc'.split(/(b)/).join('-'),'ab'.split(/(?:)/).join('-'),'test'.split('t').join('-'),'abc'.substr(-2,1),'abc'.substring(NaN,2),'abc'.slice(2,1)+'|','İ'.toLowerCase().length,'ß'.toUpperCase(),'ΑΣ'.toLowerCase(),'ΑΣ Σ'.toLowerCase()].join()"#,
        r#"aaaaaa,-a-a-a-,a$b,aa|c|$0|$1|$<x>c,a[b][][b][$2][b][b0]c,$&aa,a-b,3,0,1,0,a-c,a-b-c,a-b,-es-,b,ab,|,2,SS,ας,ας σ"#,
    );
}

#[test]
fn string_compare_locale() {
    check(
        r#"['a'.localeCompare('b'),'b'.localeCompare('a'),'a'.localeCompare('a'),'a'.localeCompare('B'),'A'.localeCompare('a'),'a\u0308'.localeCompare('\u00e4'),'10'.localeCompare('9'),'10'.localeCompare('9',undefined,{numeric:true}),'a'.localeCompare('A',undefined,{sensitivity:'base'}),''.localeCompare('a'),'a'<'B','a'<'\ud83d','\uffff'<'\ud83d\ude00'].join()"#,
        r#"-1,1,0,-1,1,0,-1,1,0,-1,false,true,false"#,
    );
}

#[test]
fn array_holes_and_length() {
    check(
        r#"(()=>{var a=[1,,3];var r=[a.length,1 in a,a.map(x=>x*2).length,Object.keys(a).join('/'),a.flat().length,a.indexOf(undefined),a.includes(undefined),a.findIndex(x=>x===undefined),[...a].length,JSON.stringify(a.toSorted()),JSON.stringify(a.toReversed()),JSON.stringify(a.with(1,9)),JSON.stringify(a.toSpliced(0,1))];var b=[1,2,3];b.length=1;b[5]=1;r.push(b.length,JSON.stringify(b));var c=[1,2,3];Object.defineProperty(c,1,{configurable:false});c.length=0;r.push(c.length);var d=[];d[4294967294]=1;d[4294967295]=2;r.push(d.length,Object.keys(d).join('/'));return r.join('|')})()"#,
        r#"3|false|3|0/2|2|-1|true|1|3|[1,3,null]|[3,null,1]|[1,9,3]|[null,3]|6|[1,null,null,null,null,1]|2|4294967295|4294967294/4294967295"#,
    );
}

#[test]
fn array_sort_semantics() {
    check(
        r#"(()=>{var r=[];var a=[3,1,2,undefined,,10,9];a.sort();r.push(JSON.stringify(a),a.length,3 in a,6 in a);var s=[{k:1,v:'a'},{k:0,v:'b'},{k:1,v:'c'},{k:0,v:'d'}].sort((x,y)=>x.k-y.k);r.push(s.map(x=>x.v).join(''));var t=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20].sort((x,y)=>(x%3)-(y%3));r.push(t.join('-'));try{[3,2,1].sort(()=>{throw new RangeError('x')})}catch(e){r.push(e.name)}try{[1,2].sort(null)}catch(e){r.push(e.name)}r.push(Array.prototype.sort.call({0:'b',1:'a',length:2})[0]);return r.join('|')})()"#,
        r#"[1,10,2,3,9,null,null]|7|true|false|bdac|3-6-9-12-15-18-1-4-7-10-13-16-19-2-5-8-11-14-17-20|RangeError|TypeError|a"#,
    );
}

#[test]
fn array_copy_fill_splice() {
    check(
        r#"(()=>{var j=x=>JSON.stringify(x);var r=[j([1,2,3,4,5].copyWithin(0,3)),j([1,2,3,4,5].copyWithin(1,0,-1)),j([1,2,3,4,5].copyWithin(-2,-4,-3)),j([1,,3,4,5].copyWithin(0,1)),j([1,2,3].fill(0,-1)),j([1,2,3].fill(0,1,-1)),j([1,2,3].fill(0,2,1)),j([1,2,3,4,5].slice(-2)),j([1,2,3].slice(1,-1))];var a=[1,2,3,4,5];r.push(j(a.splice(-2)),j(a));a=[1,2,3];r.push(j(a.splice(1,undefined)),j(a));a=[1,2,3];r.push(j(a.splice()),j(a));a=[1,2,3];r.push(j(a.splice(undefined)),j(a));a=[1,2,3];r.push(j(a.splice(1,-5,'x')),j(a));a=[1,2,3];r.push(j(a.splice(1,1,'a','b','c')),j(a));return r.join('|')})()"#,
        r#"[4,5,3,4,5]|[1,1,2,3,4]|[1,2,3,2,5]|[null,3,4,5,5]|[1,2,0]|[1,0,3]|[1,2,3]|[4,5]|[2]|[4,5]|[1,2,3]|[]|[1,2,3]|[]|[1,2,3]|[1,2,3]|[]|[]|[1,"x",2,3]|[2]|[1,"a","b","c",3]"#,
    );
}

#[test]
fn array_flat_array_likes() {
    check(
        r#"(()=>{var j=x=>JSON.stringify(x);var C=Array.prototype;var al={length:3,0:'a',2:'c'};return [j([1,[2,[3,[4]]]].flat()),j([1,[2,[3,[4]]]].flat(Infinity)),j([1,[2]].flat(-1)),j([1,2].flatMap(x=>[[x]])),j(C.map.call(al,x=>x+x)),C.join.call(al,'-'),C.indexOf.call(al,'c'),j(C.slice.call(al)),j(C.concat.call(1,2).length),j(Array.from({length:3},(_, i)=>i*2)),j(Array.from('a\ud83d\ude00b')),j(Array.of(7)),Array(3).length,j(Array.from({length:2,0:1}))].join('|')})()"#,
        r#"[1,2,[3,[4]]]|[1,2,3,4]|[1,[2]]|[[1],[2]]|["aa",null,"cc"]|a--c|2|["a",null,"c"]|2|[0,2,4]|["a","😀","b"]|[7]|3|[1,null]"#,
    );
}

#[test]
fn array_species_and_spreadable() {
    check(
        r#"(()=>{class M extends Array{};var m=new M(1,2,3);var r=[m.map(x=>x) instanceof M,m.filter(x=>1) instanceof M,m.slice() instanceof M,m.concat() instanceof M,m.flat() instanceof M,m.splice(0,1) instanceof M,m.toSorted() instanceof M,M.from([1]) instanceof M,M.of(1) instanceof M];var a=[1,2,3];a.constructor={[Symbol.species]:function(n){return {length:0,tag:n}}};var q=a.map(x=>x);r.push(q.tag,q[0],q.length);var s={length:2,0:'a',1:'b',[Symbol.isConcatSpreadable]:true};var b=[1];b[Symbol.isConcatSpreadable]=false;r.push(JSON.stringify([0].concat(s)),[0].concat(b).length);return r.join()})()"#,
        r#"true,true,true,true,true,true,false,true,true,3,1,0,[0,"a","b"],2"#,
    );
}

#[test]
fn object_enumeration_order() {
    check(
        r#"(()=>{var o={b:1,1:1,a:1,0:1,[Symbol.for('s')]:1};o.c=1;o[2]=1;delete o.b;o.b=1;var r=[Object.keys(o).join(),JSON.stringify(o),Reflect.ownKeys({b:1,2:1,a:1,1:1,[Symbol.iterator]:1,'-1':1,'01':1,4294967295:1,4294967294:1}).map(String).join()];var ks=[];for(var k in {a:1,__proto__:{b:1,a:2,1:1},0:1})ks.push(k);r.push(ks.join());var o3={a:1,b:2,c:3};var q=[];for(var k in o3){q.push(k);delete o3.b;o3.d=1}r.push(q.join());return r.join('|')})()"#,
        r#"0,1,2,a,c,b|{"0":1,"1":1,"2":1,"a":1,"c":1,"b":1}|1,2,4294967294,b,a,-1,01,4294967295,Symbol(Symbol.iterator)|0,a,1,b|a,c"#,
    );
}

#[test]
fn define_property_edges() {
    check(
        r#"(()=>{var r=[];function t(f){try{r.push(String(f()))}catch(e){r.push(e.name)}}t(()=>{var o={};Object.defineProperty(o,'a',{value:-0});Object.defineProperty(o,'a',{value:0})});t(()=>{var o={};Object.defineProperty(o,'a',{value:NaN});Object.defineProperty(o,'a',{value:NaN});return 'same'});t(()=>{var o={};Object.defineProperty(o,'a',{value:1,writable:true});Object.defineProperty(o,'a',{writable:false});Object.defineProperty(o,'a',{writable:true})});t(()=>Object.defineProperty({},'a',{get:1}));t(()=>Object.defineProperty({},'a',{get(){},value:1}));t(()=>{var a=[];Object.defineProperty(a,'length',{value:1.5})});t(()=>{var a=[1,2,3];Object.defineProperty(a,'length',{value:1,writable:false});a[0]=9;a[3]=1;return a.length+':'+a});t(()=>{var a=[];Object.defineProperty(a,'length',{writable:false});Object.defineProperty(a,0,{value:1})});t(()=>{var o=Object.freeze([1,2]);var q=[];for(var f of [()=>o.push(3),()=>o.pop(),()=>o.sort(),()=>o.fill(0),()=>o.reverse(),()=>o.unshift(),()=>o.splice(0,0)]){try{f();q.push('ok')}catch(e){q.push(e.name)}}return q.join('/')});return r.join('|')})()"#,
        r#"TypeError|same|TypeError|TypeError|TypeError|RangeError|1:9|TypeError|TypeError/TypeError/TypeError/TypeError/TypeError/TypeError/TypeError"#,
    );
}

#[test]
fn proxy_invariants() {
    check(
        r#"(()=>{var r=[];function t(f){try{r.push(String(f()))}catch(e){r.push(e.name)}}t(()=>{var o={};Object.defineProperty(o,'a',{value:1});return new Proxy(o,{get(){return 2}}).a});t(()=>Object.keys(new Proxy({},{ownKeys(){return ['a','a']}})));t(()=>Object.getPrototypeOf(new Proxy({},{getPrototypeOf(){return 1}})));t(()=>'a' in new Proxy(Object.freeze({a:1}),{has(){return false}}));t(()=>{'use strict';new Proxy({},{set(){return false}}).a=1});t(()=>Reflect.set(new Proxy({},{set(){return false}}),'a',1));t(()=>{var p=Proxy.revocable({},{});p.revoke();return typeof p.proxy});t(()=>{var p=Proxy.revocable({},{});p.revoke();return p.proxy.a});t(()=>{var p=Proxy.revocable([],{});p.revoke();return Array.isArray(p.proxy)});t(()=>Object.defineProperty(new Proxy({}, {defineProperty(){return false}}),'x',{}));t(()=>Reflect.defineProperty(new Proxy({}, {defineProperty(){return false}}),'x',{}));t(()=>new (new Proxy(()=>1,{})));t(()=>Reflect.apply(Math.max,null,{length:2,0:5,1:7}));t(()=>{var recv={};Reflect.set({set a(v){this.z=v}},'a',5,recv);return JSON.stringify(recv)});t(()=>Reflect.set({a:1},'a',5,Object.freeze({})));return r.join('|')})()"#,
        r#"TypeError|TypeError|TypeError|TypeError|TypeError|false|object|TypeError|TypeError|TypeError|false|TypeError|7|{"z":5}|false"#,
    );
}

#[test]
fn iterator_close_protocol() {
    check(
        r#"(()=>{var log=[];function mk(n){return {[Symbol.iterator](){var i=0;return {next(){log.push('next');return {value:i++,done:i>n}},return(v){log.push('return');return {}}}}}}var [a]=mk(3);log.push('|');var [b,c,d,e]=mk(2);log.push('|');var [,]=mk(3);log.push('|');for(var x of mk(3)){break}log.push('|');try{for(var x of mk(3)){throw 1}}catch(e){}log.push('|');(function(){for(var x of mk(3)){return}})();log.push('|');l:for(var y of [1]){for(var x of mk(3)){continue l}}log.push('|');try{var [q=(()=>{throw 1})()]=mk(0)}catch(e){}return log.join()})()"#,
        r#"next,return,|,next,next,next,|,next,return,|,next,return,|,next,return,|,next,return,|,next,return,|,next"#,
    );
}

#[test]
fn generator_protocol() {
    check(
        r#"(()=>{var log=[];function* g1(){try{var x=yield 1;log.push('got'+x);yield 2}finally{log.push('fin');yield 'f'}}var g=g1();var r=[JSON.stringify(g.next('a')),JSON.stringify(g.next('b')),JSON.stringify(g.return(5)),JSON.stringify(g.next()),JSON.stringify(g.next())];function* inner(){try{yield 1;yield 2}finally{log.push('inner-fin')}}function* outer(){var v=yield* inner();log.push('r'+v);return 'o'}var o=outer();o.next();r.push(JSON.stringify(o.return(9)));var del={[Symbol.iterator](){return this},next(v){log.push('n'+v);return {value:'v',done:false}},return(v){log.push('r'+v);return {value:'rv',done:true}},throw(v){log.push('t'+v);return {value:'tv',done:false}}};function* yd(){var q=yield* del;return 'end'}var y=yd();r.push(JSON.stringify([y.next('a'),y.next('b'),y.throw('c'),y.return('d'),y.next()]));return r.join('|')+'|'+log.join()})()"#,
        r#"{"value":1,"done":false}|{"value":2,"done":false}|{"value":"f","done":false}|{"value":5,"done":true}|{"done":true}|{"value":9,"done":true}|[{"value":"v","done":false},{"value":"v","done":false},{"value":"tv","done":false},{"value":"rv","done":true},{"done":true}]|gotb,fin,inner-fin,nundefined,nb,tc,rd"#,
    );
}

#[test]
fn try_finally_completions() {
    check(
        r#"(()=>{var log=[];function a(){try{return 1}finally{log.push('f')}}function b(){try{return 1}finally{return 2}}function c(){x:try{return 1}finally{break x}return 3}function d(){for(var i=0;i<3;i++){try{continue}finally{if(i==1)break}}return i}function e(){try{throw 1}finally{return 'swallow'}}function f(){var x=1;try{return x}finally{x=2}}function g(){l:{try{break l}finally{log.push('x')}}return 'ok'}function h(){var r=[];for(var i=0;i<3;i++){switch(i){case 1:try{continue}finally{r.push('f'+i)}default:r.push(i)}}return r.join()}return [a(),b(),c(),d(),e(),f(),g(),h(),log.join(),eval('1;try{2}finally{3}'),eval('1;do{2;break}while(0)'),eval('4;if(0){}'),eval('5;l:{6;break l}'),eval('7;switch(1){case 1:}'),eval('8;try{9}catch(e){}finally{10}'),eval('1;for(var i=0;i<2;i++){i}'),eval('9;while(false);')].join()})()"#,
        r#"1,2,3,1,swallow,1,ok,0,f1,2,f,x,2,2,,6,,9,1,"#,
    );
}

#[test]
fn class_field_order() {
    check(
        r#"(()=>{var log=[];class A{x=log.push('Ax');static s=log.push('As');#p=log.push('Ap');constructor(){log.push('Actor')}static{log.push('Ablock')}['comp'+log.push('ck')]=log.push('cv');static has(o){return #p in o}}class B extends A{y=log.push('By');constructor(){log.push('Bpre');super();log.push('Bpost')}}new B;return log.join()+'|'+A.has(new B)+A.has({})})()"#,
        r#"ck,As,Ablock,Bpre,Ax,Ap,cv,Actor,By,Bpost|truefalse"#,
    );
}

#[test]
fn class_derived_returns() {
    check(
        r#"(()=>{var r=[];function t(f){try{r.push(typeof f())}catch(e){r.push(e.name)}}class G extends Object{constructor(){return 1}}t(()=>new G);class H extends Object{constructor(){super();return undefined}}t(()=>new H);class I extends Object{constructor(){}}t(()=>new I);class J{constructor(){return 1}}t(()=>new J);class K extends Object{constructor(){return {z:1}}}t(()=>new K);t(()=>{class X extends Object{constructor(){super();super()}};new X});class N{constructor(){this.n=new.target.name}}class M extends N{}r.push(new M().n);return r.join()})()"#,
        r#"TypeError,object,ReferenceError,object,object,ReferenceError,M"#,
    );
}

#[test]
fn super_property_semantics() {
    check(
        r#"(()=>{var log=[];class A{get v(){return this.t}set v(x){log.push('Asetv'+x)}static s(){return 'As'}m(){return 'Am'}get x(){return 1}set x(v){log.push('sx'+v)}}class B extends A{constructor(){super();this.t='bt'}m(){return super.m()+(()=>super.m())()}get g(){return super.v}set w(x){super.v=x}static s(){return super.s()+'B'}c(){super.x+=5;super.x++;return 1}}var b=new B;var r=[b.m(),b.g,B.s()];b.w=3;b.c();var obj={__proto__:{x:1},f(){return super.x}};r.push(obj.f());class C{}class D extends C{m(){super.q=5;return Object.getOwnPropertyNames(this).join()}}r.push(new D().m());var o2={f(){return super.x}};Object.setPrototypeOf(o2,{x:'new'});r.push(o2.f());return r.join()+'|'+log.join()})()"#,
        r#"AmAm,bt,AsB,1,q,new|Asetv3,sx6,sx2"#,
    );
}

#[test]
fn function_name_inference() {
    check(
        r#"(()=>{var a;a=function(){};var {b=function(){}}={};var [c=()=>1]=[];var d;d||=function(){};var e;e??=class{};var o={f:class{},g:function(){},h:()=>1,['k'+1]:class{},[Symbol('s')]:function(){}};var C=class{};var D=class Named{static n=Named.name};return [a.name,b.name,c.name,d.name,e.name,o.f.name,o.g.name,o.h.name,o.k1.name,o[Object.getOwnPropertySymbols(o)[0]].name,C.name,D.n,(class{static name='z'}).name,(function(){}).bind().name,(()=>{}).bind().name].join()})()"#,
        r#"a,b,c,d,e,f,g,h,k1,[s],C,Named,z,bound ,bound "#,
    );
}

#[test]
fn function_length_bind_construct() {
    check(
        r#"(()=>{function f(a,b=1,c){};var b=f.bind(null,1);function F(){this.a=1}var B=F.bind({x:1});var o=new B;return [f.length,b.length,b.name,f.bind(null,1,2,3,4).length,Function.prototype.length,new Function('a','b','return a+b').length,new Function('a,b','return a+b')(1,2),new Function().toString().replace(/\s+/g,' '),o instanceof F,o instanceof B,o.a,B.prototype,(class{constructor(a,b){}}).length].join()})()"#,
        r#"1,0,bound f,0,0,2,3,function anonymous( ) { },true,true,1,,2"#,
    );
}

#[test]
fn error_object_shapes() {
    check(
        r#"(()=>{var e=new Error('m',{cause:'c'});var r=[e.cause,Object.keys(e).length,e.hasOwnProperty('message'),new Error().hasOwnProperty('message'),new Error(undefined).hasOwnProperty('message'),new Error('x',{}).hasOwnProperty('cause'),String(new Error('m')),String(new TypeError),Error.prototype.toString.call({name:'N',message:'M'}),Error.prototype.toString.call({}),Error.prototype.toString.call({name:'',message:'M'}),Error.prototype.toString.call({name:'N',message:''})];var g=new AggregateError([1,2],'agg',{cause:1});r.push(g.errors.join(),g.message,g.cause,AggregateError.length,Object.getPrototypeOf(AggregateError)===Error,Error.length,TypeError.length);return r.join()})()"#,
        r#"c,0,true,false,false,false,Error: m,TypeError,N: M,Error,M,N,1,2,agg,1,2,true,1,1"#,
    );
}

#[test]
fn tagged_template_sites() {
    check(
        r#"(()=>{function t(s,...v){return s.raw.join('|')+v.join()}function ts(s){return s}function gt(){return ts`x`}var r=[t`a${1}b\n${2}`,gt()===gt(),ts`x`===ts`x`,Object.isFrozen(ts`a`),Object.isFrozen(ts`a`.raw),ts`\unicode`[0],ts`\unicode`.raw[0],String.raw`a\n${1}\u{41}`,String.raw({raw:['a','b','c']},1,2,3)];var o={f(s){return this===o}};r.push(o.f`x`,(o.f)`x`);return r.join()})()"#,
        r#"a|b\n|1,2,true,false,true,true,,\unicode,a\n1\u{41},a1b2c,true,true"#,
    );
}

#[test]
fn destructuring_order() {
    check(
        r#"(()=>{var log=[];var {a=log.push('d1'),b=log.push('d2')}={get a(){log.push('ga');return undefined},get b(){log.push('gb');return 5}};var [x=log.push('x'),y=log.push('y')]=[undefined,2];var src={get p(){log.push('getp');return 1}};var {[(log.push('key'),'zz')]:zz,p:pp}=src;var sp={...{get a(){log.push('sga');return 1}},b:log.push('b'),...null,...'hi',...[9]};var {s1,...rest}={s1:1,s2:2,[Symbol.for('q')]:3};return log.join()+'|'+JSON.stringify(sp)+'|'+JSON.stringify(rest)+'|'+Object.getOwnPropertySymbols(rest).length})()"#,
        r#"ga,d1,gb,x,key,getp,sga,b|{"0":9,"1":"i","a":1,"b":8}|{"s2":2}|1"#,
    );
}

#[test]
fn compound_assignment_order() {
    check(
        r#"(()=>{var log=[];function L(x){log.push(x);return x}var o={get a(){L('geta');return 1},set a(v){L('seta'+v)}};function k(){L('k');return 'a'}o[k()]+=L(2);var o2={a:null};o2[k()]??=L('rhs1');var o3={a:1};o3[k()]||=L('rhs2');var o4={a:1};o4[k()]&&=L('rhs3');var o5={get a(){L('g');return 0},set a(v){L('s')}};o5.a||=L('r1');o5.a&&=L('r2');o5.a??=L('r3');var fr=Object.freeze({a:1});fr.a||=2;var n=null;try{n[(L('key'),'k')]=(L('rhs'),1)}catch(e){L(e.name)}return log.join()+'|'+o2.a+o4.a+fr.a})()"#,
        r#"k,geta,2,seta3,k,rhs1,k,k,rhs3,g,r1,s,g,g,key,rhs,TypeError|rhs1rhs31"#,
    );
}

#[test]
fn optional_chain_semantics() {
    check(
        r#"(()=>{var log=[];var u=undefined;var f=null;var oo={m(){return this===oo},n:null};var dd={a:1};return [u?.[log.push('n')],f?.(log.push('arg')),log.length,oo?.m(),(oo.m)?.(),(oo?.m)(),(oo?.m)?.(),delete dd?.a,delete dd.zz,delete u?.x.y,oo.n?.x.y.z,oo?.['m']()].join()})()"#,
        r#",,0,true,true,true,true,true,true,true,,true"#,
    );
}

#[test]
fn date_parsing_and_utc() {
    check(
        r#"(()=>{var r=['2020-01-01','2020-01-01T00:00:00Z','2020-01-01T00:00:00.123456Z','2020-01-01T00:00:00+01:00','2020-01','2020','+002020-01-01T00:00:00Z','-000001-01-01T00:00:00Z','-000000-01-01T00:00:00Z','2020-13-01','2020-01-32','2020-01-01T24:00:00Z','2020-01-01T24:00:01Z','2020-01-01T25:00:00Z','2020-02-30','2020-01-01T00:00:00.Z','Thu, 01 Jan 1970 00:00:00 GMT'].map(s=>Date.parse(s));r.push(Date.UTC(2020),Date.UTC(),Date.UTC(2020,0,1,0,0,0,0.9),Date.UTC(99,0),Date.UTC(2020,12),Date.UTC(275760,8,13),Date.UTC(275760,8,13,0,0,0,1),Date.UTC(-271821,3,20),Date.UTC(1e81));var d=new Date(Date.UTC(2020,1,29,12,34,56,789));r.push(d.toISOString(),d.toJSON(),d.toUTCString(),d.getUTCDay(),new Date(Date.UTC(-1,0)).toISOString(),new Date(Date.UTC(10000,0)).toISOString(),new Date(NaN).toJSON(),new Date(8.64e15).getTime(),new Date(8.64e15+1).getTime(),new Date(1.9).getTime(),new Date(-1.9).getTime());return r.join()})()"#,
        r#"1577836800000,1577836800000,1577836800123,1577833200000,1577836800000,1577836800000,1577836800000,-62198755200000,NaN,NaN,NaN,1577923200000,NaN,NaN,1583020800000,NaN,0,1577836800000,NaN,1577836800000,915148800000,1609459200000,8640000000000000,NaN,-8640000000000000,NaN,2020-02-29T12:34:56.789Z,2020-02-29T12:34:56.789Z,Sat, 29 Feb 2020 12:34:56 GMT,6,-000001-01-01T00:00:00.000Z,+010000-01-01T00:00:00.000Z,,8640000000000000,NaN,1,-1"#,
    );
}

#[test]
fn date_utc_setters() {
    check(
        r#"(()=>{var d=new Date(Date.UTC(2020,0,31));d.setUTCMonth(1);var e=new Date(Date.UTC(2020,0,1));e.setUTCDate(0);var f=new Date(NaN);f.setUTCFullYear(2000);var g=new Date(0);g.setUTCHours(1,2,3,4);var h=new Date(0);var r=h.setUTCMilliseconds();var l=[];var m=new Date(0);m.setUTCHours({valueOf(){l.push('h');return 1}},{valueOf(){l.push('m');return 1}});new Date(NaN).setUTCHours({valueOf(){l.push('nh');return 1}},{valueOf(){l.push('nm');return 1}});return [d.toISOString(),e.toISOString(),f.toISOString(),g.getTime(),r,new Date(NaN).setUTCHours(1),l.join('/')].join()})()"#,
        r#"2020-03-02T00:00:00.000Z,2019-12-31T00:00:00.000Z,2000-01-01T00:00:00.000Z,3723004,NaN,NaN,h/m/nh/nm"#,
    );
}

#[test]
fn json_edge_cases() {
    check(
        r#"(()=>{var r=[JSON.stringify({a:undefined,b:()=>1,c:Symbol(),d:NaN,e:-0,f:new Date(NaN),g:[undefined,()=>1],h:Infinity,i:'\u2028\ud800"\\\n\u0007',j:new Number(3),k:new String('s'),l:new Boolean(false),n:{toJSON(k){return 'tj'+k}}}),JSON.stringify('\ud83d\ude00\udc00'),JSON.stringify({[Symbol()]:1,2:1,a:1}),JSON.stringify(undefined),JSON.stringify([1,[]],null,'--'),JSON.stringify({a:1},null,'abcdefghijklmnop'),JSON.stringify({a:1,b:2,c:3},['c','a','a']),JSON.stringify({a:{a:1,b:2}},['a']),JSON.stringify('\x7f\x1f\u00ff'),JSON.stringify('\ud800')];var bad=['','{','[1,]','{"a":1,}',"'a'",'01','1.','.5','+1','NaN','"\t"','"\\x41"','{a:1}','[1 2]','"abc','tru','\u00a01','0x10','-','1e','[,1]','{"a"}','//c\n1'];for(var s of bad){try{JSON.parse(s);r.push('ok')}catch(e){r.push(e.name)}}try{var a={};a.a=a;JSON.stringify(a)}catch(e){r.push(e.name)}try{JSON.stringify(1n)}catch(e){r.push(e.name)}r.push(JSON.parse('[1,2]',function(k,v){return Array.isArray(v)?v:v*2}).join(),Object.is(JSON.parse('-0'),-0),JSON.parse('"\\u0041\\ud83d\\ude00"'),JSON.stringify(JSON.parse('{"__proto__":1}')));return r.join('|')})()"#,
        r#"{"d":null,"e":0,"f":null,"g":[null,null],"h":null,"i":" \ud800\"\\\n\u0007","j":3,"k":"s","l":false,"n":"tjn"}|"😀\udc00"|{"2":1,"a":1}||[
--1,
--[]
]|{
abcdefghij"a": 1
}|{"c":3,"a":1}|{"a":{"a":1}}|"\u001fÿ"|"\ud800"|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|SyntaxError|TypeError|TypeError|2,4|true|A😀|{"__proto__":1}"#,
    );
}

#[test]
fn map_set_mutation_during_iteration() {
    check(
        r#"(()=>{var r=[];var m=new Map([[1,'a'],[2,'b'],[3,'c']]);var k1=[];for(var [k,v] of m){k1.push(k);if(k==1){m.delete(2);m.set(4,'d')}if(k==3){m.delete(1);m.set(1,'again')}if(k1.length>10)break}r.push(k1.join());var m2=new Map([[1,1],[2,2]]);var k2=[];for(var [k] of m2){k2.push(k);if(k==1)m2.clear();if(k==1)m2.set(9,9)}r.push(k2.join());var m3=new Map([[NaN,1],[-0,2]]);r.push(m3.get(NaN),m3.get(0),m3.has(-0),Object.is([...m3.keys()][1],0),new Set([-0]).has(0),Object.is([...new Set([-0])][0],0));var s=new Set([1,2,3]);var k3=[];s.forEach(x=>{k3.push(x);if(x==1){s.delete(2);s.add(2)}if(k3.length>6)throw 1});r.push(k3.join());var s2=new Set([1]);var k4=[];for(var x of s2){k4.push(x);if(x<5){s2.delete(x);s2.add(x+1)}}r.push(k4.join());var m4=new Map;var it=m4.entries();m4.set(1,1);var a=it.next();m4.delete(1);var b=it.next();m4.set(2,2);var c=it.next();r.push(JSON.stringify([a,b,c]));var m5=new Map([[1,1],[2,2],[3,3]]);var it5=m5.keys();it5.next();m5.delete(1);m5.delete(2);m5.set(1,1);r.push([...it5].join());var big=new Set;for(var i=0;i<1000;i++)big.add(i);for(var i=0;i<1000;i+=2)big.delete(i);for(var i=0;i<1000;i++)big.add(1000+i);r.push(big.size,[...big].slice(0,3).join(),[...big].slice(-2).join());var m6=new Map;for(var i=0;i<2000;i++){m6.set(i,i);m6.delete(i-5)}r.push(m6.size,[...m6.keys()].join());return r.join('|')})()"#,
        r#"1,3,4,1|1,9|1|2|true|true|true|true|1,3,2|1,2,3,4,5|[{"value":[1,1],"done":false},{"done":true},{"done":true}]|3,1|1500|1,3,5|1998,1999|5|1995,1996,1997,1998,1999"#,
    );
}

#[test]
fn typed_array_resizable_and_detach() {
    check(
        r#"(()=>{var r=[];var b=new ArrayBuffer(8,{maxByteLength:16});var a=new Uint8Array(b);var c=new Uint8Array(b,4,2);var d=new Uint8Array(b,4);r.push([a.length,c.length,d.length].join());b.resize(12);r.push([a.length,c.length,d.length].join());b.resize(5);r.push([a.length,c.length,d.length,c.byteOffset,d.byteOffset].join());b.resize(3);r.push([a.length,c.length,d.length,c.byteOffset,d.byteOffset,c.byteLength].join());var b2=new ArrayBuffer(8);var a2=new Uint8Array(b2);var t=b2.transfer();r.push([b2.detached,b2.byteLength,a2.length,a2.byteOffset,t.byteLength,a2[0]].join());try{a2.fill(0)}catch(e){r.push(e.name)}r.push(new ArrayBuffer(4).transfer(8).byteLength,new ArrayBuffer(4,{maxByteLength:8}).transfer().resizable,new ArrayBuffer(4,{maxByteLength:8}).transferToFixedLength().resizable);try{new ArrayBuffer(4,{maxByteLength:8}).resize(9)}catch(e){r.push(e.name)}var dv=new DataView(new ArrayBuffer(4,{maxByteLength:8}),1);var q=[dv.byteLength];dv.buffer.resize(8);q.push(dv.byteLength);dv.buffer.resize(0);try{dv.byteLength}catch(e){q.push(e.name)}r.push(q.join());return r.join('|')})()"#,
        r#"8,2,4|12,2,8|5,0,1,0,4|3,0,0,0,0,0|true,0,0,0,8,|TypeError|8|true|false|RangeError|3,7,TypeError"#,
    );
}

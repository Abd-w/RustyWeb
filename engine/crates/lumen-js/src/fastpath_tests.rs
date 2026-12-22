//! Edge cases of the direct paths for common operations (`builtins::leaf`, `eval::fastpaths`,
//! RegExp calls): each case runs several times in one engine, so that the later runs meet the
//! caches the first one filled.

use crate::{Completion, Engine};

const HELPERS: &str = r#"
var RP = RegExp.prototype;
function keys(o, body) { var s = ''; for (var k in o) { s += k + ','; if (body) body(k, o); } return s; }
function mk() { return {a: 1, b: 2, c: 3, d: 4}; }
function show(f) {
  try { var v = f(); return typeof v === 'string' ? v : JSON.stringify(v); }
  catch (e) { return 'throws ' + e.name; }
}
"#;

fn check(cases: &[(&str, &str)]) {
    let mut e = Engine::new();
    e.eval(HELPERS, false).expect("parse");
    for (body, expected) in cases {
        let src = format!("(() => {{ var f = () => {body}; return [show(f), show(f), show(f), show(f)].join('\\n'); }})()");
        match e.eval(&src, false).expect("parse") {
            Completion::Value(v) => {
                for got in v.split('\n') {
                    assert_eq!(got, *expected, "{body}");
                }
            }
            Completion::Throw { name, message } => panic!("{body} threw {name}: {message}"),
        }
    }
}

#[test]
fn for_in_follows_changes_to_the_object() {
    check(&[
        (
            "keys(mk(),(k,o)=>{if(k==='a')delete o.c;})",
            "a,b,d,",
        ),
        (
            "keys(mk(),(k,o)=>{delete o[k];})",
            "a,b,c,d,",
        ),
        (
            "keys(mk(),(k,o)=>{if(k==='a'){delete o.b;o.b=9;}})",
            "a,b,c,d,",
        ),
        (
            "keys(mk(),(k,o)=>{o[k+'x']=1;})",
            "a,b,c,d,",
        ),
        (
            "{var o={a:1,get b(){delete this.c;return 1},c:2,d:3};var s='';for(var k in o){s+=k+o[k]+',';}return s;}",
            "a1,b1,d3,",
        ),
        (
            "keys(mk(),(k,o)=>{if(k==='a')Object.defineProperty(o,'c',{enumerable:false});})",
            "a,b,c,d,",
        ),
        (
            "{var p={x:1};var o=Object.create(p);o.a=1;var s=keys(o);p.y=2;s+='|'+keys(o);delete p.x;return s+'|'+keys(o);}",
            "a,x,|a,x,y,|a,y,",
        ),
        (
            "{var p={x:1,y:2};var o=Object.create(p);Object.defineProperty(o,'x',{value:1,enumerable:false,configurable:true});return keys(o);}",
            "y,",
        ),
        (
            "{var p={x:1,y:2};var o=Object.create(p);o.a=1;return keys(o,k=>{if(k==='a')delete p.x;});}",
            "a,y,",
        ),
        (
            "{var p={c:1};var o=Object.create(p);o.a=1;o.c=2;return keys(o,k=>{if(k==='a')delete o.c;});}",
            "a,c,",
        ),
        (
            "{class A{m(){}};class B extends A{n(){}};var b=new B;b.q=1;var s=keys(b);B.prototype.en=1;s+=keys(b);A.prototype.em=1;return s+keys(b);}",
            "q,q,en,q,en,em,",
        ),
        (
            "{var o={b:1,2:1,a:1,1:1};o[0]=1;return keys(o)+Object.keys(o)+keys([5,,6])+keys('ab')+keys(null)+keys(undefined)+keys(5);}",
            "0,1,2,b,a,0,1,2,b,a0,2,0,1,",
        ),
        (
            "{var a=[1,2];a.foo=1;a[5]=1;return keys(a)+Object.keys(a)}",
            "0,1,5,foo,0,1,5,foo",
        ),
        (
            "{var o=mk();return keys(o,k=>{if(k==='b')Object.setPrototypeOf(o,{zz:1});});}",
            "a,b,c,d,",
        ),
        (
            "{var o={};for(var i=0;i<100;i++)o['k'+i]=i;delete o.k3;var s=keys(o,k=>{if(k==='k0'){delete o.k5}});return s.length+','+Object.keys(o).length+Object.keys({...o}).length+Object.keys(Object.assign({},o)).length;}",
            "384,989898",
        ),
    ]);
}

#[test]
fn copying_properties_keeps_getters_setters_and_identity() {
    check(&[
        (
            "{var n=0;var o={get a(){n++;return n},b:2};var c={...o,e:1};var d=Object.assign({},o);return [c,d,n,Object.getOwnPropertyDescriptor(c,'a')];}",
            r#"[{"a":1,"b":2,"e":1},{"a":2,"b":2},2,{"value":1,"writable":true,"enumerable":true,"configurable":true}]"#,
        ),
        (
            "[{...{a:1,b:2},b:3,...{a:5,c:9}},{a:0,...{b:1,a:2}},{...null,...undefined,...'hi',...[1,2],...5}]",
            r#"[{"a":5,"b":3,"c":9},{"a":2,"b":1},{"0":1,"1":2}]"#,
        ),
        (
            "{var o={a:1};Object.defineProperty(o,'h',{value:1});return [{...o},Object.assign({},o),Object.keys(o)]}",
            r#"[{"a":1},{"a":1},["a"]]"#,
        ),
        (
            "{var o=Object.freeze({a:1,b:2});var c={...o};c.a=5;c.z=1;var d=Object.assign({},o);d.a=7;return [o,c,d,Object.isFrozen(c),Object.getOwnPropertyDescriptor(d,'b')]}",
            r#"[{"a":1,"b":2},{"a":5,"b":2,"z":1},{"a":7,"b":2},false,{"value":2,"writable":true,"enumerable":true,"configurable":true}]"#,
        ),
        (
            r#"{var o=JSON.parse('{"__proto__":{"q":1},"a":1}');var c={...o};var d=Object.assign({},o);return [Object.keys(c),c.q===undefined,Object.keys(d),d.q]}"#,
            r#"[["__proto__","a"],true,["a"],1]"#,
        ),
        (
            "{var log=[];var t={set a(v){log.push(v)},b:1};var r=Object.assign(t,{a:5,b:6,c:7});return [log,r===t,Object.keys(t),t.b,t.c]}",
            r#"[[5],true,["a","b","c"],6,7]"#,
        ),
        (
            "{var log=[];Object.defineProperty(Object.prototype,'qq',{set(v){log.push(v)},configurable:true});var r=Object.assign({},{qq:5,b:6});var s={...{qq:5}};delete Object.prototype.qq;return [log,Object.keys(r),Object.keys(s)]}",
            r#"[[5],["b"],["qq"]]"#,
        ),
        (
            "{var t={};var r=Object.assign(t,{a:1});var u={};var w={u:u};Object.assign(u,{b:2});var m=new WeakMap;var z={};m.set(z,1);var zz=Object.assign(z,{c:1});var pr=Object.create(t);return [r===t,t,w,m.get(zz),pr.a]}",
            r#"[true,{"a":1},{"u":{"b":2}},1,1]"#,
        ),
        (
            "{function f(t){return Object.assign(t,{a:1})===t&&t.a===1&&arguments[0].a===1}return [f({}),f({z:1})]}",
            "[true,true]",
        ),
        (
            "Object.assign(Object.freeze({}),{a:1})",
            "throws TypeError",
        ),
        (
            "{var t={};Object.defineProperty(t,'a',{value:1,writable:false});return Object.assign(t,{a:2})}",
            "throws TypeError",
        ),
        (
            "Object.assign(Object.preventExtensions({b:1}),{b:3}).b",
            "3",
        ),
        (
            "[Object.assign({},{a:1},{b:2},null,{a:3}),Object.assign({a:1}),Object.assign({x:1},[1,2]),Object.assign([],{a:1}).a]",
            r#"[{"a":3,"b":2},{"a":1},{"0":1,"1":2,"x":1},1]"#,
        ),
        (
            "{var t=Object.create(null);var r=Object.assign(t,{a:1});return [Object.getPrototypeOf(r)===null,r===t,r.a]}",
            "[true,true,1]",
        ),
        (
            "{var o={a:1,b:2};var k=Object.keys(o);k.push('z');k[0]='q';return [k,Object.keys(o),keys(o)]}",
            r#"[["q","b","z"],["a","b"],"a,b,"]"#,
        ),
        (
            "Object.keys(null)",
            "throws TypeError",
        ),
    ]);
}

#[test]
fn membership_tests_see_every_kind_of_object() {
    check(&[
        (
            "{var h=Object.prototype.hasOwnProperty;var o={a:1,1:2,get g(){return 1}};class C{#p=1;s(){return this.hasOwnProperty('#p')}};return [h.call(o,'a'),h.call(o,'b'),h.call(o,1),h.call(o,'1'),h.call(o,'g'),h.call([1,2],0),h.call([1,2],'0'),h.call([1,,2],'1'),h.call([1],'length'),h.call('ab',1),h.call('ab','length'),h.call(function f(){},'name'),h.call(function f(){},'prototype'),h.call(new Uint8Array(2),'1'),h.call(new Uint8Array(2),'2'),o.hasOwnProperty('toString'),new C().s(),Object.hasOwn(o,'a'),Object.hasOwn(o,'z'),h.call(5,'a')]}",
            "[true,false,true,true,true,true,true,false,true,true,true,true,true,true,false,false,false,true,false,false]",
        ),
        (
            "Object.prototype.hasOwnProperty.call(null,'a')",
            "throws TypeError",
        ),
        (
            "{function K(){};class A{};class B extends A{};class C extends B{};var o=[];o.push(new K instanceof K,{} instanceof K,5 instanceof K,new C instanceof A,new C instanceof B,new A instanceof C,Object.create(null) instanceof Object,new Proxy(new C,{}) instanceof A,(()=>1) instanceof Function,[] instanceof Array,[] instanceof Object);K.prototype={};o.push(new K instanceof K);return o;}",
            "[true,false,false,true,true,false,false,true,true,true,true,true]",
        ),
        (
            "{function K(){};var k=new K;var r=[];for(var i=0;i<6;i++){if(i===3)K.prototype={};r.push(k instanceof K);}Object.setPrototypeOf(k,K.prototype);r.push(k instanceof K);return r;}",
            "[true,true,true,false,false,false,true]",
        ),
        (
            "{class E{static [Symbol.hasInstance](v){return v===5}};class F extends E{};var r=[];for(var i=0;i<4;i++)r.push(5 instanceof E,5 instanceof F,new E instanceof E);class G{};class H extends G{};var h=new H;for(var i=0;i<6;i++){if(i===3)Object.defineProperty(G,Symbol.hasInstance,{value:()=>false,configurable:true});r.push(h instanceof H);}return r;}",
            "[true,true,false,true,true,false,true,true,false,true,true,false,true,true,true,false,false,false]",
        ),
        (
            "({} instanceof {})",
            "throws TypeError",
        ),
        (
            "{var l=[];class A{};var a=new A;var p=new Proxy(a,{getPrototypeOf(t){l.push('gp');return A.prototype}});var o=Object.create(p);return [o instanceof A,l]}",
            r#"[true,["gp"]]"#,
        ),
        (
            "{var o={a:undefined,get b(){throw 1}};var p=Object.create(o);var r=['a' in o,'b' in o,'c' in o,'a' in p,'toString' in p,0 in [1],1 in [1],'0' in [1],'length' in [],1 in [1,,2],0 in new Uint8Array(1),5 in new Uint8Array(1),Symbol.iterator in []];delete o.a;r.push('a' in p);return r;}",
            "[true,true,false,true,true,true,false,true,true,false,true,false,true,false]",
        ),
        (
            "'a' in 'abc'",
            "throws TypeError",
        ),
        (
            "{var l=[];var p=new Proxy({a:1,b:2},{ownKeys(t){l.push('ok');return Reflect.ownKeys(t)},getOwnPropertyDescriptor(t,k){l.push('g'+String(k));return Reflect.getOwnPropertyDescriptor(t,k)},has(t,k){l.push('h'+String(k));return k in t}});var s=keys(p);l.push('|');Object.keys(p);l.push('|');({...p});l.push('|');Object.assign({},p);l.push('|');Object.prototype.hasOwnProperty.call(p,'a');l.push('a' in p);return s+l;}",
            "a,b,ok,ga,gb,ha,hb,|,ok,ga,gb,|,ok,ga,gb,|,ok,ga,gb,|,ga,ha,true",
        ),
    ]);
}

#[test]
fn direct_string_natives_match_the_general_ones() {
    check(&[
        (
            "['abc'.charCodeAt(0),'abc'.charCodeAt(3),'abc'.charCodeAt(-1),'abc'.charCodeAt(1.7),'abc'.charCodeAt(),'abc'.charCodeAt('1'),'é😀'.charCodeAt(0),'é😀'.charCodeAt(1),'é😀'.charCodeAt(2),'abc'.charCodeAt(NaN),'abc'.charCodeAt(-0.5),String.prototype.charCodeAt.call(123,1)].map(String)",
            r#"["97","NaN","NaN","98","97","98","233","55357","56832","97","97","50"]"#,
        ),
        (
            "['hello'.substring(1),'hello'.substring(3,1),'hello'.substring(-5,2),'hello'.substring(NaN,3),'hello'.substring(1,undefined),'hello'.substring(1,Infinity),'hello'.substring(2,2),'héllo'.substring(1,3),'hello'.substring('1','3'),'hello'.substring()]",
            r#"["ello","el","he","hel","ello","ello","","él","el","hello"]"#,
        ),
        (
            "[String.fromCharCode(65),String.fromCharCode(65,66),String.fromCharCode(233),String.fromCharCode(65536+65),String.fromCharCode(-1),String.fromCharCode(NaN),String.fromCharCode(),String.fromCharCode('66')]",
            r#"["A","AB","é","A","￿","\u0000","","B"]"#,
        ),
        (
            "[String(1),String(-0),String(1.5),String(NaN),String(1e21),String(null),String(undefined),String(true),String(),String(Symbol('a')),String({}),String([1,2]),String({toString(){return 'x'}}),String(10n)]",
            r#"["1","0","1.5","NaN","1e+21","null","undefined","true","","Symbol(a)","[object Object]","1,2","x","10"]"#,
        ),
        (
            "['a b c'.split(' '),'abc'.split(''),''.split(' '),' a '.split(' '),'abc'.split(),'abc'.split(undefined),'a,b,c'.split(',',2),'a--b--'.split('--'),'aaa'.split('aa'),'é,b'.split(','),'a1b'.split(1),'a b'.split(/ /),'a b'.split({[Symbol.split]:(s)=>[s+'!']}),''.split('')]",
            r#"[["a","b","c"],["a","b","c"],[""],["","a",""],["abc"],["abc"],["a","b"],["a","b",""],["","a"],["é","b"],["a","b"],["a","b"],["a b!"],[]]"#,
        ),
        (
            "{var s=Array.from({length:400},(_, i)=>i).join(',');var a=s.split(',');a.push('x');a[0]='q';return [a.length,a[0],a[399],a.join('').length,Object.keys(a).length]}",
            r#"[401,"q","399",1091,401]"#,
        ),
        (
            "{var o={toString(){return 'S'},valueOf(){return 'V'}};return [`${1}a`,`${-0}`,`${NaN}|${1.5}|${1e21}|${1e-7}`,`${null}${undefined}${true}`,`${o}`,`${o+''}`,`a${[1,2]}b`,`${10n}`,`é${1}`,`${'x'.repeat(200)}${1}`.length,`${{[Symbol.toPrimitive](h){return h}}}`,1+'',''+-0,'a'+1.5,1+2+'x']}",
            r#"["1a","0","NaN|1.5|1e+21|1e-7","nullundefinedtrue","S","V","a1,2b","10","é1",201,"string","1","0","a1.5","3x"]"#,
        ),
        (
            "`${Symbol('a')}`",
            "throws TypeError",
        ),
        (
            "{var l=[];var f=n=>({toString(){l.push(n);return n}});`${f('a')}${(l.push('e'),f('b'))}`;return l}",
            r#"["a","e","b"]"#,
        ),
    ]);
}

#[test]
fn direct_array_natives_match_the_general_ones() {
    check(&[
        (
            "{var a=[1];var r=[a.push(2),a.push(),a.push(3,4),a.push(undefined)];a.length=10;r.push(a.push(5));return [a,r]}",
            "[[1,2,3,4,null,null,null,null,null,null,5],[2,2,4,5,11]]",
        ),
        (
            "Object.freeze([1]).push(2)",
            "throws TypeError",
        ),
        (
            "{var a=[1];Object.defineProperty(a,'length',{writable:false});try{a.push(2)}catch(e){return [e.name,a.length,a]}}",
            r#"["TypeError",1,[1]]"#,
        ),
        (
            "{var l=[];Object.defineProperty(Array.prototype,'1',{set(v){l.push(v)},configurable:true});var a=[0];a.push(7);delete Array.prototype[1];return [l,a.length,Object.keys(a)]}",
            r#"[[7],2,["0"]]"#,
        ),
        (
            "{var a=[];a[4294967294]=1;try{a.push(2)}catch(e){return [e.name,a.length]}}",
            r#"["RangeError",4294967295]"#,
        ),
        (
            "{var a=[1,2,,];var r=[a.pop(),a.length,a.pop(),a.pop(),a.pop(),a.length];return r}",
            "[null,2,2,1,null,0]",
        ),
        (
            "{Array.prototype[2]='P';var a=[1,2,,];var r=a.pop();delete Array.prototype[2];return [r,a.length]}",
            r#"["P",2]"#,
        ),
        (
            "{var a=[1,2];Object.defineProperty(a,1,{configurable:false});try{a.pop()}catch(e){return [e.name,a.length]}}",
            r#"["TypeError",2]"#,
        ),
        (
            "{var o={};var a=[1,'b',NaN,o,null,undefined,,-0,'b'];return [a.indexOf(1),a.indexOf('b'),a.indexOf(NaN),a.indexOf(o),a.indexOf(null),a.indexOf(undefined),a.indexOf(0),a.indexOf('z'),a.indexOf('b',2),a.indexOf('b',-1),a.includes(NaN),a.includes(undefined),a.includes({}),[1,2].indexOf(),[1,2].includes(),[undefined].indexOf(),[1n].indexOf(1n),[1n].includes(1n),['a'+'b'].indexOf('ab'),[1].indexOf('1'),[true].indexOf(true),[NaN,2].includes(2)]}",
            "[0,1,-1,3,4,5,7,-1,8,8,true,true,false,-1,false,0,0,true,0,-1,0,true]",
        ),
        (
            "{Array.prototype[1]='P';var r=[1,,2].indexOf('P');delete Array.prototype[1];return [r,[1,,2].indexOf('P'),[1,,2].includes(undefined)]}",
            "[1,-1,true]",
        ),
        (
            "{var a=[0,1,2,3,4,5];var h=[1,,3];var c=h.slice();return [a.slice(),a.slice(2),a.slice(-2),a.slice(1,-1),a.slice(4,2),a.slice(9),a.slice(undefined,2),a.slice('1','3'),a.slice(NaN,Infinity),1 in c,c.length,a.slice()!==a]}",
            "[[0,1,2,3,4,5],[2,3,4,5],[4,5],[1,2,3,4],[],[],[0,1],[1,2],[0,1,2,3,4,5],false,3,true]",
        ),
        (
            "[[1,2,3].join(),[1,'a',null,undefined,,true].join('-'),[].join(),['é','b'].join('ü'),[1.5,-3,-0,1e21].join('|'),[[1,2],[3]].join(';'),[1,2].join(undefined),[1,2].join(null),[1,2].join(0),['x'.repeat(200),'y'].join('').length,[Object('s')].join()]",
            r#"["1,2,3","1-a----true","","éüb","1.5|-3|0|1e+21","1,2;3","1,2","1null2","102",201,"s"]"#,
        ),
        (
            "{Array.prototype[1]='P';var r=[1,,2].join();delete Array.prototype[1];return r}",
            "1,P,2",
        ),
        (
            "{var a=[1];a.push(a);return a.join()}",
            "1,",
        ),
    ]);
}

#[test]
fn array_species_and_spreadable_are_honoured() {
    check(&[
        (
            "{var a=[1,2,3];class S extends Array{};var s=S.from([1,2,3]);var r=[s.slice(1) instanceof S,s.concat([1]) instanceof S];a.constructor={[Symbol.species]:function(n){this.n=n;this.len=5}};var q=a.slice(1);r.push(Array.isArray(q),q.n,q);delete a.constructor;r.push(Array.isArray(a.slice(1)));return r}",
            r#"[true,true,false,2,{"0":2,"1":3,"n":2,"len":5,"length":2},true]"#,
        ),
        (
            "{var o=Array.prototype.constructor;Array.prototype.constructor=undefined;var x=[1,2].slice(0);Array.prototype.constructor=function(){};var y=[1,2].slice(0);Array.prototype.constructor={[Symbol.species]:function(){this.me=1}};var z=[1,2].slice(0),w=[1].concat([2]);Array.prototype.constructor=o;return [Array.isArray(x),Array.isArray(y),z,w,[1,2].slice(0),[1].concat(2)]}",
            r#"[true,true,{"0":1,"1":2,"me":1,"length":2},{"0":1,"1":2,"me":1,"length":2},[1,2],[1,2]]"#,
        ),
        (
            "{var d=Object.getOwnPropertyDescriptor(Array,Symbol.species);Object.defineProperty(Array,Symbol.species,{value:function(){this.sp=1},configurable:true});var a=[1,2].slice(),b=[1].concat([3]);Object.defineProperty(Array,Symbol.species,d);return [a,b,[1,2].slice()]}",
            r#"[{"0":1,"1":2,"sp":1,"length":2},{"0":1,"1":3,"sp":1,"length":2},[1,2]]"#,
        ),
        (
            "{var h=[1,,2].concat([,3]);return [[1].concat(2,[3,[4]]),[].concat(),[1].concat('ab',null,undefined,{length:1,0:'x'}),h.length,1 in h,3 in h,[1].concat({length:1,0:'x',[Symbol.isConcatSpreadable]:true}),[].concat(new Proxy([1,2],{}))]}",
            r#"[[1,2,3,[4]],[],[1,"ab",null,null,{"0":"x","length":1}],5,false,false,[1,"x"],[1,2]]"#,
        ),
        (
            "{var a=[1,2];a[Symbol.isConcatSpreadable]=false;var r=[[0].concat(a).length];Array.prototype[Symbol.isConcatSpreadable]=false;r.push([1].concat([2,3]).length);delete Array.prototype[Symbol.isConcatSpreadable];r.push([1].concat([2,3]).length);Object.prototype[Symbol.isConcatSpreadable]=true;var o=[1].concat({length:2,0:1,1:2}).length;delete Object.prototype[Symbol.isConcatSpreadable];r.push(o,[1].concat({length:2}).length);return r}",
            "[2,2,3,3,2]",
        ),
    ]);
}

#[test]
fn direct_collection_natives_match_the_general_ones() {
    check(&[
        (
            "{var m=new Map;var r=[m.set('a',1)===m,m.get('a'),m.get('b'),m.has('a'),m.has('q'),m.get(),m.set().size,m.get(undefined)];m.set(NaN,1).set(-0,'z');r.push(m.get(NaN),m.get(0),Object.is([...m.keys()][3],0));r.push(m.set('k').get('k'));m.set('a',5,6);r.push(m.get('a'),m.size);m.delete('a');r.push(m.get('a'),[...m.keys()].length);return r.map(String)}",
            r#"["true","1","undefined","true","false","undefined","2","undefined","1","z","true","undefined","5","5","undefined","4"]"#,
        ),
        (
            "{var s=new Set;var r=[s.add(1)===s,s.has(1),s.has(2),s.add(1).size,s.has(),s.add().has(),s.add(-0).has(0),s.add('1').size];return r}",
            "[true,true,false,1,false,true,true,4]",
        ),
        (
            "Map.prototype.get.call(new Set,1)",
            "throws TypeError",
        ),
        (
            "{var m=new Map([[1,1],[2,2]]);var l=[];for(var [k,v] of m){l.push(k);if(k<6)m.set(k+2,1);if(k===1)m.delete(2);}return l}",
            "[1,3,5,7]",
        ),
        (
            "{class M extends Map{get(k){return 'sub'+super.get(k)}};var m=new M;m.set('a',1);return m.get('a')}",
            "sub1",
        ),
        (
            "{var s='abc';return [String.prototype.charCodeAt.call(s,1),String.prototype.slice.apply(s,[1]),Array.prototype.slice.call([1,2,3],1),(function(){return Array.prototype.slice.call(arguments,1)})(1,2,3),[].concat.apply([],[[1],[2]]),Math.max.apply(null,[1,3]),[].push.apply([1],[2,3]),Array.prototype.indexOf.call('abc','b'),Object.prototype.hasOwnProperty.apply({a:1},['a'])]}",
            r#"[98,"bc",[2,3],[2,3],[1,2],3,3,1,true]"#,
        ),
    ]);
}

#[test]
fn regexp_fast_paths_keep_last_index() {
    check(&[
        (
            "{var r=/a/g,l=[];for(var i=0;i<5;i++)l.push(r.test('aba'),r.lastIndex);r.lastIndex=99;l.push(r.test('aba'),r.lastIndex);r.lastIndex=-3;l.push(r.test('aba'),r.lastIndex);r.lastIndex='1';l.push(r.test('aba'),r.lastIndex);return l}",
            "[true,1,true,3,false,0,true,1,true,3,false,0,true,1,true,3]",
        ),
        (
            "{var r=/a/y,l=[];for(var i=0;i<4;i++)l.push(r.test('aab'),r.lastIndex);r.lastIndex=1;l.push(r.exec('xab').index,r.lastIndex);return l}",
            "[true,1,true,2,false,0,true,1,1,2]",
        ),
        (
            "{var r=/a/;r.lastIndex=5;var l=[r.test('a'),r.lastIndex];var n=0;r.lastIndex={valueOf(){n++;return 0}};r.test('a');r.exec('a');return [l,n,typeof r.lastIndex]}",
            r#"[[true,5],2,"object"]"#,
        ),
        (
            "{var r=/a/g;Object.defineProperty(r,'lastIndex',{writable:false,value:0});return r.test('a')}",
            "throws TypeError",
        ),
        (
            "{var r=/a/g;Object.defineProperty(r,'lastIndex',{writable:false,value:0});return 'aa'.replace(r,'b')}",
            "throws TypeError",
        ),
        (
            "{var r=/a/g;r.lastIndex=2;var s='aaa'.replace(r,'b');return [s,r.lastIndex]}",
            r#"["bbb",0]"#,
        ),
        (
            "{var r=/a/y;r.lastIndex=1;var s='aaa'.replace(r,'b');var t=/a/gy;t.lastIndex=1;var u='aaba'.replace(t,'b');return [s,r.lastIndex,u,t.lastIndex]}",
            r#"["aba",2,"bbba",0]"#,
        ),
        (
            "{var r=/a/g;var l=[];var s='aaa'.replace(r,()=>{l.push(r.lastIndex);r.lastIndex=1;return 'b'});return [s,l,r.lastIndex]}",
            r#"["bbb",[0,1,1],1]"#,
        ),
        (
            "{var r=/(?:)/g;return ['ab'.replace(r,'-'),r.lastIndex,'ab'.match(r),r.exec('ab').index,r.lastIndex,r.exec('ab').index]}",
            r#"["-a-b-",0,["","",""],0,0,0]"#,
        ),
        (
            "{var r=/./gu;r.lastIndex=1;return [r.exec('😀b').index,r.lastIndex]}",
            "[0,2]",
        ),
        (
            "{var l=[];var r=/a/g;r.lastIndex={valueOf(){l.push('li');return 0}};r.test({toString(){l.push('s');return 'a'}});return l}",
            r#"["s","li"]"#,
        ),
        (
            "{var r=/a/g;return ['aaa'.replace(r,()=>{r.compile('b','g');return 'x'}),r.source]}",
            r#"["xxx","b"]"#,
        ),
    ]);
}

#[test]
fn regexp_fast_paths_see_patched_methods() {
    check(&[
        (
            r#"['a-b-c'.replace(/-/g,'_'),'a-b-c'.replace(/-/,'_'),'abc'.replace(/(b)(c)?/,'[$1$2$3$&$`$\'$$]'),'abc'.replace(/x/g,'y'),'aaa'.replace(/a*/g,'x'),'abc'.replace(/(?<n>b)/,'<$<n>>'),'abc'.replace(/b/,'$<n>'),''.replace(/^/,'x'),'é-é'.replace(/-/g,'ü'),'😀a'.replace(/(?:)/gu,'.'),'😀'.replace(/(?:)/g,'.').length,'a b'.replace(/ /g,''),'abc'.replace(/b/),'abc'.replace(/b/,undefined),'abc'.replace(/b/,null),'abc'.replace(/b/,5),'aBc'.replace(/b/gi,'-')]"#,
            r#"["a_b_c","a_b-c","a[bc$3bca$]","abc","xx","a<b>c","a$<n>c","x","éüé",".😀.a.",5,"ab","aundefinedc","aundefinedc","anullc","a5c","a-c"]"#,
        ),
        (
            r#"{var l=[];var r='a1b2'.replace(/([a-z])(\d)/g,function(){l.push([].slice.call(arguments));return l.length});return [r,l,'abc'.replace(/(?<n>b)/,(...a)=>JSON.stringify(a[a.length-1])),'ab'.replace(/a|b/g,()=>'$&')]}"#,
            r#"["12",[["a1","a","1",0,"a1b2"],["b2","b","2",2,"a1b2"]],"a{\"n\":\"b\"}c","$&$&"]"#,
        ),
        (
            "{var o=RP[Symbol.replace];RP[Symbol.replace]=()=>'P';var r='a'.replace(/a/,'b');RP[Symbol.replace]=o;return [r,'a'.replace(/a/,'b')]}",
            r#"["P","b"]"#,
        ),
        (
            "{var r=/a/;r[Symbol.replace]=()=>'O';return 'a'.replace(r,'b')}",
            "O",
        ),
        (
            "{var o=RP.exec;var n=0;RP.exec=function(s){n++;return o.call(this,s)};var r=['aba'.replace(/a/g,'x'),/a/.test('a')];RP.exec=o;return [r,n]}",
            r#"[["xbx",true],4]"#,
        ),
        (
            "{var r=/a/;r.exec=()=>null;return [r.test('a'),'a'.replace(r,'b')]}",
            r#"[false,"a"]"#,
        ),
        (
            "{var d=Object.getOwnPropertyDescriptor(RP,'flags');Object.defineProperty(RP,'flags',{get(){return ''},configurable:true});var r='aa'.replace(/a/g,'b');Object.defineProperty(RP,'flags',d);return [r,'aa'.replace(/a/,'b')]}",
            r#"["ba","ba"]"#,
        ),
        (
            "{var d=Object.getOwnPropertyDescriptor(RP,'global');var n=0;Object.defineProperty(RP,'global',{get(){n++;return false},configurable:true});var r='aa'.replace(/a/g,'b');Object.defineProperty(RP,'global',d);return [r,n,'aa'.replace(/a/g,'b')]}",
            r#"["ba",1,"bb"]"#,
        ),
        (
            "{class R extends RegExp{exec(s){var m=super.exec(s);if(m)m[0]=m[0]+'';return m}get z(){return 1}};var r=new R('a','g');return ['aba'.replace(r,'x'),r.test('a'),r instanceof R,'aba'.split(new R('b')),'aba'.match(new R('a','g'))]}",
            r#"["xbx",true,true,["a","a"],["a","a"]]"#,
        ),
        (
            "{var r=/a/g;Object.setPrototypeOf(r,{exec(){return null}});return 'a'.replace(r,'b')}",
            "a",
        ),
        (
            "{var r=/a/g;Object.setPrototypeOf(r,null);return ['/a/'.replace(r,'b')]}",
            "throws TypeError",
        ),
        (
            r#"{/(b)(c)/.test('abcd');var r=[RegExp.$1,RegExp.$2,RegExp.lastMatch,RegExp['$`'],RegExp["$'"],RegExp.input,RegExp.lastParen];'xyx'.replace(/(x)/g,'q');r.push(RegExp.$1,RegExp.lastMatch,RegExp.leftContext,RegExp.rightContext);/z/.test('abc');r.push(RegExp.$1);'k-l'.replace(/-(l)/,(m,a)=>{r.push(RegExp.$1);return a});return r}"#,
            r#"["b","c","bc","a","d","abcd","c","x","x","xy","","x","l"]"#,
        ),
        (
            "{var f=()=>/a/g;var a=f();a.x=1;a.lastIndex=5;var b=f();return [a!==b,b.x===undefined,b.lastIndex,Object.getOwnPropertyDescriptor(b,'lastIndex'),b.source,b.flags,String(b)]}",
            r#"[true,true,0,{"value":0,"writable":true,"enumerable":false,"configurable":false},"a","g","/a/g"]"#,
        ),
    ]);
}

#[test]
fn literal_properties_after_a_spread_keep_order_and_values() {
    check(&[
        (
            "[{...mk(), e: 5}, {...mk(), b: 9}, {...mk(), 1: 'i', e: 6}, {...{}, e: 1, a: 2}, {...{e: 1}, a: 2, e: 3}]",
            r#"[{"a":1,"b":2,"c":3,"d":4,"e":5},{"a":1,"b":9,"c":3,"d":4},{"1":"i","a":1,"b":2,"c":3,"d":4,"e":6},{"e":1,"a":2},{"e":3,"a":2}]"#,
        ),
        (
            "{ var o = {}; for (var k = 0; k < 90; k++) o['k' + k] = k; var c = {...o, e: 1}; return [Object.keys(c).length, c.e, c.k89, 'e' in o]; }",
            "[91,1,89,false]",
        ),
        (
            "{ var o = {...{get a() { return 1; }}, a: 2, b: 3}; o.a = 7; return [o, Object.getOwnPropertyDescriptor(o, 'b')]; }",
            r#"[{"a":7,"b":3},{"value":3,"writable":true,"enumerable":true,"configurable":true}]"#,
        ),
    ]);
}

#[test]
fn typeof_of_a_free_name_follows_its_binding() {
    check(&[
        (
            "{ var x = 1, r = []; var t = () => typeof x + (typeof x === 'number'); for (x of [1, 'a', null, t, undefined, 2]) r.push(t()); return r; }",
            r#"["numbertrue","stringfalse","objectfalse","functionfalse","undefinedfalse","numbertrue"]"#,
        ),
        (
            "{ var r = []; var t = () => typeof later1 + (typeof later1 === 'undefined'); for (var k = 0; k < 6; k++) { if (k === 2) globalThis.later1 = 5; if (k === 4) delete globalThis.later1; r.push(t()); } return r; }",
            r#"["undefinedtrue","undefinedtrue","numberfalse","numberfalse","undefinedtrue","undefinedtrue"]"#,
        ),
        (
            "{ var t = () => typeof tdz; var early; try { early = t(); } catch (e) { early = e.name; } let tdz = 1; return [early, t(), t()]; }",
            r#"["ReferenceError","number","number"]"#,
        ),
        (
            "{ var n = 0; Object.defineProperty(globalThis, 'viaGetter', {get() { return ++n; }, configurable: true}); var r = [typeof viaGetter, typeof viaGetter, n]; delete globalThis.viaGetter; return r; }",
            r#"["number","number",2]"#,
        ),
    ]);
}

/// What the compiler may not do to spare a copy: a variable read twice may change in between.
#[test]
fn values_read_before_a_change_stay_as_they_were() {
    let mut e = Engine::new();
    let src = r###"
var out=[];
function a1(x){ return x + (x = 5) + x }
function a2(x){ var r = x + (arguments[0] = 7); return [r, x] }
function a3(x){ var g = {get y(){ x = 9; return 1 }}; return [x + g.y, x] }
function a4(x){ var f = function(){ x++ ; return 1}; return x + f() + x }
function a5(a,b){ if (!(a < b)) return "ge/nan"; if (!!(a >= b)) return "x"; return "lt" }
function a6(a){ var r = !a; if (r) out.push("neg"); return r }
function a7(a,b){ return a && b && a || b }
function a8(a,b){ var c; while((c = a - b) > 0 && c !== 3) { a-- } return [a,b,c] }
function a9(o){ o = o.n; o = o.n; return o === o && o }
function b1(x){ try { x = x.y.z } catch(e) { return x } return 0 }
function b2(x){ var y = 1; try { y = x.y.z } catch(e) { return y } return 0 }
function b3(x){ var y = x; x = y + 1; y = x; return [x,y] }
function* b4(x){ var y = x + (yield x); x = (yield y) + x; return [x,y] }
function b5(a,i){ return a[i] = a[i++] + a[i++] , [a,i] }
function b6(i){ return i++ + i++ * i-- }
function b7(a,b){ return (a ? !b : !a) ? 1 : (a === b ? 2 : a == b ? 3 : 4) }
function b8(f){ return f()()(1) }
function b9(o){ return (0, o.m)() === undefined && o.m() === o }
function c1(n){ var s=0; for (var i=0;i<n;i++){ if(!(i&1)) continue; if(i>6||i==5) break; s+=i } return s }
function c2(a){ switch(a){case 1: return "1"; case "1": return "s"; case NaN: return "n"; default: return "d"} }
function c3(x){ x += x += 2; return x }
function c4(x,y){ [x,y]=[y,x]; return [x,y] }
function c5(x){ return typeof x === "function" && x !== c5 ? x(x) : x }
function r(v){ out.push(JSON.stringify(v)) }
r(a1(1));r(a2(1));r(a3(1));r(a4(1));r(a5(1,2));r(a5(2,1));r(a5(NaN,1));r(a6(0));r(a6(1));
r(a7(1,2));r(a7(0,2));r(a7(1,0));r(a8(5,1));r(a8(5,4));r(a9({n:{n:3}}));r(b1({}));r(b2({}));r(b3(1));
var g=b4(1);r(g.next());r(g.next(10));r(g.next(100));
r(b5([1,2,3],0));r(b6(3));r(b7(1,1));r(b7(1,0));r(b7(0,1));r(b7("1",1));
r(b8(function(){return function(){return function(x){return x+1}}}));
r(b9({m:function(){"use strict";return this}}));r(c1(20));r([1,"1",NaN,2].map(c2));r(c3(3));r(c4(1,2));r(c5(function(f){return typeof f}));r(c5(4));
out.join("\n")
"###;
    match e.eval(src, false).expect("parse") {
        Completion::Value(v) => assert_eq!(v, r###"11
[8,7]
[2,9]
4
"lt"
"ge/nan"
"ge/nan"
neg
true
false
1
2
0
[4,1,3]
[4,4,0]
3
{}
1
[2,2]
{"value":1,"done":false}
{"value":11,"done":false}
{"value":[101,11],"done":true}
[[3,2,3],2]
23
2
1
1
3
2
true
4
["1","s","d","d"]
8
[2,1]
"function"
4"###),
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

#[test]
fn var_in_a_loop_head_keeps_the_parameter_of_its_name() {
    let mut e = Engine::new();
    let src = r###"
function a(p,m){ var c=m.k(); for(var m of c){ if(m) return m } return 0 }
function b(p,m){ var c=m.k().filter(m=>m); for(var m of c){ if(m) return m } return 0 }
function c(p,m){ var r=m; for(var m in {x:1}){} return [r,m] }
function d(m){ var r=m; for(var m=1;m<2;m++){} return [r,m] }
function e(m){ var r=m; { var m=3 } return [r,m] }
function f(m){ var r=m; var [m]=[4]; return [r,m] }
function g(m){ var r=m; for (var {m} of [{m:4}]); return [r,m] }
function h(m){ var r=m; for (var m of [4]) (()=>m)(); return [r,m] }
var o={k(){return [5]}};
var out = [];
for (var F of [()=>a(1,o),()=>b(1,o),()=>c(1,2),()=>d(1),()=>e(1),()=>f(1),()=>g(1),()=>h(1)]) for (var i=0;i<2;i++) out.push(JSON.stringify(F()));
out.join(' ')
"###;
    match e.eval(src, false).expect("parse") {
        Completion::Value(v) => assert_eq!(v, r###"5 5 5 5 [2,"x"] [2,"x"] [1,2] [1,2] [1,3] [1,3] [1,4] [1,4] [1,4] [1,4] [1,4] [1,4]"###),
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

#[test]
fn static_initializers_can_make_instances() {
    let mut e = Engine::new();
    let src = r###"
var out = [], log = (...a) => out.push(a.join(" "));
class A { static I = new A(); a = 1; b; c = {}; #p = 5; get p(){return this.#p} constructor(){ this.d = this.a + this.#p } }
log(JSON.stringify(A.I), A.I.p, JSON.stringify(new A));
class B { static { B.x = new B } static y = new B; z = 3; static w = B.x.z + B.y.z; #m(){return 7} q = this.#m(); }
log(B.x.z, B.y.z, B.w, B.x.q);
class C extends A { static I2 = new C; e = 2 } log(JSON.stringify(C.I2));
function f(){ return class { static s = new this; k = 1 } } log(f().s.k);
out.join("\n")
"###;
    match e.eval(src, false).expect("parse") {
        Completion::Value(v) => assert_eq!(v, r###"{"a":1,"c":{},"d":6} 5 {"a":1,"c":{},"d":6}
3 3 6 7
{"a":1,"c":{},"d":6,"e":2}
1"###),
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

/// Reads of a `let` are only checked where its declaration may not have run; these are the
/// places where it has not.
#[test]
fn reads_before_a_declaration_still_throw() {
    let src = r#"
        function early() { let r = 0; for (let i = 0; i < 3; i++) r += i; return r + x; let x = 1; }
        function again(n) {
            let out = "";
            for (let k = 0; k < n; k++) {
                switch (k) {
                    case 0: let y = "a"; out += y; break;
                    case 1: out += y;
                }
            }
            return out;
        }
        function caught() {
            let out = "";
            for (let k = 0; k < 2; k++) {
                try { if (k) out += z; let z = k; out += z; } catch (e) { out += e.name; }
            }
            return out;
        }
        function self() { let a = a + 1; return a; }
        function update() { b++; let b = 0; }
        function branch(t) { if (t) { let c = 1; return c; } return c; let c = 2; }
        function fine() { let a = 1, b = 2; { let a = b; b = a + 1; } while (a < 5) a++; return a + b; }
        let out = [];
        for (const f of [early, () => again(1), () => again(2), caught, self, update, () => branch(1), () => branch(0), fine])
            for (let k = 0; k < 3; k++) {
                let r;
                try { r = f(); } catch (e) { r = e.message.replace("Cannot access ", ""); }
                if (k == 2) out.push(r);
            }
        out.join()
    "#;
    let mut e = Engine::new();
    e.set_tier(crate::bytecode::Tier::Bytecode);
    e.set_tier_threshold(0);
    match e.eval(src, false).unwrap() {
        Completion::Value(v) => assert_eq!(
            v.to_string(),
            "'x' before initialization,a,'y' before initialization,0ReferenceError,\
             'a' before initialization,'b' before initialization,1,'c' before initialization,8"
        ),
        Completion::Throw { message, .. } => panic!("{message}"),
    }
}

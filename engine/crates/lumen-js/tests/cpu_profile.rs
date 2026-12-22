//! The sampling CPU profiler attributes a hot loop to the function running it, with its callers
//! above it, on the tree-walker, the bytecode interpreter and the JIT; it records nothing unless
//! started.
use lumen_js::{bytecode::Tier, Completion, Engine, JitMode};

const HZ: u32 = 2000;

const SCRIPT: &str = r#"
function inner(n) {
    let s = 0;
    for (let i = 0; i < n; i++) { s = (s + i * 3) % 1000003; }
    return s;
}
function outer() {
    let t = 0;
    const end = Date.now() + 400;
    while (Date.now() < end) { t += inner(20000); }
    return t;
}
outer();
"#;

fn run(engine: &mut Engine) {
    match engine.eval(SCRIPT, false).unwrap() {
        Completion::Value(_) => {}
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

fn names(stack: &str) -> Vec<&str> {
    stack
        .split(';')
        .map(|f| f.split(" (").next().unwrap())
        .collect()
}

/// `(samples with outer;inner as the innermost two frames, samples with outer innermost)`.
fn split(folded: &str) -> (u64, u64) {
    let (mut inner, mut outer) = (0, 0);
    for line in folded.lines() {
        let (stack, count) = line.rsplit_once(' ').unwrap();
        let count: u64 = count.parse().unwrap();
        let frames = names(stack);
        match frames.as_slice() {
            [.., "outer", "inner"] => inner += count,
            [.., "outer"] => outer += count,
            _ => {}
        }
    }
    (inner, outer)
}

fn profiled(tier: Tier, jit: JitMode) -> String {
    let mut engine = Engine::new();
    engine.set_tier(tier);
    engine.set_tier_threshold(0);
    engine.set_jit_mode(jit);
    engine.start_cpu_profile(None, HZ);
    run(&mut engine);
    engine.cpu_profile_folded().unwrap()
}

fn check(tier: Tier, jit: JitMode) {
    let folded = profiled(tier, jit);
    let (inner, outer) = split(&folded);
    assert!(inner > 0, "{tier:?} {jit:?}: no outer;inner stacks in\n{folded}");
    assert!(
        inner > outer,
        "{tier:?} {jit:?}: inner {inner} should dominate outer {outer}\n{folded}"
    );
}

#[test]
fn tree_walker_attributes_the_hot_loop_to_inner() {
    check(Tier::Interp, JitMode::Disabled);
}

#[test]
fn bytecode_interpreter_attributes_the_hot_loop_to_inner() {
    check(Tier::Bytecode, JitMode::Disabled);
}

#[test]
fn default_tier_attributes_the_hot_loop_to_inner() {
    check(Tier::Bytecode, JitMode::Hot);
}

#[test]
fn write_puts_folded_stacks_in_the_file() {
    let path = std::env::temp_dir().join(format!("lumen-cpu-profile-{}.folded", std::process::id()));
    let mut engine = Engine::new();
    engine.start_cpu_profile(Some(path.clone()), HZ);
    run(&mut engine);
    assert_eq!(engine.write_cpu_profile().as_deref(), Some(path.as_path()));
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(split(&text).0 > 0, "{text}");
    let _ = std::fs::remove_file(&path);
    let mut lines = path.into_os_string();
    lines.push(".lines");
    let _ = std::fs::remove_file(std::path::PathBuf::from(lines));
}

#[test]
fn disabled_profiler_produces_nothing() {
    let mut engine = Engine::new();
    run(&mut engine);
    assert!(engine.cpu_profile_folded().is_none());
    assert!(engine.write_cpu_profile().is_none());
}

#[test]
fn taken_samples_name_the_functions_and_restart_empty() {
    let mut engine = Engine::new();
    engine.start_cpu_profile(None, HZ);
    run(&mut engine);
    let mut out = lumen_js::cpuprof::CpuSamples::default();
    assert!(engine.take_cpu_samples(&mut out));
    assert!(out.hz > 0);
    let name = |out: &lumen_js::cpuprof::CpuSamples, id: u32| out.frames[(id - out.first_frame) as usize].name.clone();
    let inner: u64 = out
        .stacks
        .iter()
        .filter(|s| out.stack(s).last().is_some_and(|&f| name(&out, f) == "inner"))
        .map(|s| s.ticks)
        .sum();
    assert!(inner > 0, "{out:?}");
    let frame = out.frames.iter().find(|f| f.name == "inner").unwrap();
    assert_eq!((frame.line, frame.column), (2, 1), "where `function inner` starts");
    let reported = out.first_frame + out.frames.len() as u32;
    assert!(engine.take_cpu_samples(&mut out));
    assert!(out.stacks.iter().all(|s| s.ticks < 4), "a take empties the profile: {out:?}");
    assert_eq!(out.first_frame, reported, "frames are reported once");
    assert!(engine.stop_cpu_profile());
    assert!(!engine.cpu_profile_running());
    assert!(!engine.take_cpu_samples(&mut out));
    assert!(!engine.stop_cpu_profile());
}

#[test]
fn discarded_ticks_are_not_credited_to_the_next_stack() {
    let mut engine = Engine::new();
    engine.start_cpu_profile(None, HZ);
    std::thread::sleep(std::time::Duration::from_millis(50));
    engine.discard_cpu_ticks();
    engine.sample_cpu_now();
    let mut out = lumen_js::cpuprof::CpuSamples::default();
    engine.take_cpu_samples(&mut out);
    assert!(out.stacks.iter().map(|s| s.ticks).sum::<u64>() <= 1, "{out:?}");
    std::thread::sleep(std::time::Duration::from_millis(50));
    engine.sample_cpu_now();
    engine.take_cpu_samples(&mut out);
    assert_eq!(out.stacks.len(), 1, "{out:?}");
    assert_eq!(out.stacks[0].len, 0, "no JS on the stack: an empty stack");
    assert!(out.stacks[0].ticks >= 1);
}

#[cfg(feature = "embed")]
#[test]
fn function_info_matches_the_sampled_frame() {
    let mut engine = Engine::new();
    let f = engine.eval_value("\n  function named() {}\n  named").unwrap().ok().expect("no throw");
    let info = engine.ctx().function_info(&f).unwrap();
    assert_eq!((info.name.as_str(), info.line, info.column), ("named", 2, 3));
    let arrow = engine.eval_value("(() => () => 1)()").unwrap().ok().expect("no throw");
    assert_eq!(engine.ctx().function_info(&arrow).unwrap().name, "(anonymous)");
    assert!(engine.ctx().function_info(&lumen_js::embed::Value::Num(1.0)).is_none());
}

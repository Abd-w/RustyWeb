#!/bin/sh
# Builds the browser with our JavaScript engine, arranged for the way web apps use it ("profile-guided optimization").
#
#   js-layer/pgo/build.sh [profile]
#
# It builds a version that counts what runs, opens some of Speedometer's apps in it, and builds again with the counts.
# That needs `rustup component add llvm-tools`, Python for a web server, and a copy of Speedometer: $SPEEDOMETER says
# where one is, or else it comes from GitHub. The program ends up where `cargo build` puts it.
set -eu
cd "$(dirname "$0")/../.."
profile=${1:-release}
target=$(realpath -m "${CARGO_TARGET_DIR:-target}")
work=$target/pgo
port=8129
apps="TodoMVC-Vue TodoMVC-jQuery TodoMVC-Preact TodoMVC-Lit-Complex-DOM TodoMVC-React-Redux TodoMVC-Angular-Complex-DOM
Editor-TipTap Editor-CodeMirror Charts-observable-plot Charts-chartjs NewsSite-Next Perf-Dashboard React-Stockcharts-SVG"
profdata=$(rustc --print target-libdir)/../bin/llvm-profdata
[ -x "$profdata" ] || { echo "llvm-profdata is missing: rustup component add llvm-tools" >&2; exit 1; }
rm -rf "$work/counts"
mkdir -p "$work/counts"

# Building with the layer changes Cargo.lock, which is that of the build with SpiderMonkey.
cp Cargo.lock "$work/Cargo.lock"
server=
trap 'cp "$work/Cargo.lock" Cargo.lock; [ -z "$server" ] || kill "$server"' EXIT

export RUSTC_WRAPPER="$PWD/js-layer/pgo/rustc.sh"
cargo() { command cargo --config js-layer/browser.toml "$@"; }
# Cargo does not see that the wrapper's flags changed.
forget() {
    cargo clean --quiet --profile "$profile" -p lumen-bind -p lumen-codegen -p lumen-common -p lumen-js -p lumen-os \
        -p lumen-vm -p lumen-wasm -p mozjs -p mozjs_sys -p servo-script -p servo-script-bindings
}

if [ -z "${SPEEDOMETER:-}" ]; then
    SPEEDOMETER=$work/speedometer
    if [ ! -d "$SPEEDOMETER" ]; then
        git init --quiet "$SPEEDOMETER"
        git -C "$SPEEDOMETER" fetch --quiet --depth 1 https://github.com/WebKit/Speedometer \
            a9ba16a2e6536c0d0aa44d3af271154d96ba12d0
        git -C "$SPEEDOMETER" checkout --quiet FETCH_HEAD
    fi
fi
# Its page, which also says when it is done, as the test that opens it expects.
sed 's|</body>|<script type="module">import "./resources/main.mjs"; const c = globalThis.benchmarkClient, f = c.didRunSuites; c.didRunSuites = function (m) { console.log("DONE"); return f.call(this, m); };</script></body>|' \
    "$SPEEDOMETER/index.html" > "$SPEEDOMETER/counting.html"

forget
export RUSTYWEB_PGO="-Cprofile-generate=$work/counts"
test=$(cargo test --profile "$profile" --test media --no-run --message-format=json |
    sed -n 's/.*"name":"media".*"executable":"\([^"]*\)".*/\1/p' | tail -1)
python3 -m http.server "$port" --bind 127.0.0.1 --directory "$SPEEDOMETER" >"$work/server.log" 2>&1 &
server=$!
sleep 1
for app in $apps; do
    echo "Counting in $app"
    PAGES="http://127.0.0.1:$port/counting.html?startAutomatically=true&iterationCount=1&suites=$app" \
        "$test" --nocapture >"$work/$app.log" 2>&1 || echo "$app did not end well, see $work/$app.log" >&2
done
"$profdata" merge -o "$work/counts.profdata" "$work/counts"

forget
export RUSTYWEB_PGO="-Cprofile-use=$work/counts.profdata"
cargo build --profile "$profile"

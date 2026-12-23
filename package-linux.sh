#!/bin/sh
# Builds RustyWeb and packs it as dist/rustyweb-linux-x86_64.tar.gz.
# `./package-linux.sh production` makes a smaller and faster program, but takes much longer.
# With `own-engine` after the profile, our JavaScript engine takes the place of SpiderMonkey (see js-layer/README.md).
set -eu
cd "$(dirname "$0")"
profile=${1:-release}
if [ "${2:-}" = own-engine ]; then
    js-layer/pgo/build.sh "$profile"
else
    cargo build --locked --profile "$profile"
fi

out=dist/rustyweb
rm -rf "$out"
mkdir -p "$out"
cp "${CARGO_TARGET_DIR:-target}/$profile/rustyweb" assets/icon.png linux/rustyweb.desktop linux/install.sh "$out/"
tar -C dist -czf "dist/rustyweb-linux-$(uname -m).tar.gz" rustyweb
echo "Done: dist/rustyweb-linux-$(uname -m).tar.gz"

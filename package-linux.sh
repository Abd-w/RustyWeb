#!/bin/sh
# Builds RustyWeb and packs it as dist/rustyweb-linux-x86_64.tar.gz.
# `./package-linux.sh production` makes a smaller and faster program, but takes much longer.
set -eu
cd "$(dirname "$0")"
profile=${1:-release}
cargo build --locked --profile "$profile"

out=dist/rustyweb
rm -rf "$out"
mkdir -p "$out"
cp "${CARGO_TARGET_DIR:-target}/$profile/rustyweb" assets/icon.png linux/rustyweb.desktop linux/install.sh "$out/"
tar -C dist -czf "dist/rustyweb-linux-$(uname -m).tar.gz" rustyweb
echo "Done: dist/rustyweb-linux-$(uname -m).tar.gz"

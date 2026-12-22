#!/bin/sh
# Installs RustyWeb for the current user, without root. Run it again to update.
set -eu
cd "$(dirname "$0")"
bin=$HOME/.local/bin
share=${XDG_DATA_HOME:-$HOME/.local/share}
mkdir -p "$bin" "$share/applications" "$share/icons/hicolor/256x256/apps"
# Written under another name first, because a running program cannot be overwritten.
cp rustyweb "$bin/rustyweb.new"
mv "$bin/rustyweb.new" "$bin/rustyweb"
cp icon.png "$share/icons/hicolor/256x256/apps/rustyweb.png"
sed "s|^Exec=.*|Exec=\"$bin/rustyweb\" %u|" rustyweb.desktop > "$share/applications/rustyweb.desktop"
echo "RustyWeb is in your applications menu. You can also run $bin/rustyweb"

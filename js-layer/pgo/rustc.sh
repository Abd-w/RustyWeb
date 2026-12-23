#!/bin/sh
# Compiles for profile-guided optimization, as Cargo's RUSTC_WRAPPER: $RUSTYWEB_PGO goes to rustc for the crates that
# run scripts and the document tree, and for no others. (See build.sh.) The programs get it too, or else nothing in them
# would write the counts.
rustc=$1
shift
case " $* " in
*" --crate-name lumen_"* | *" --crate-name mozjs"* | *" --crate-name script "* | *" --crate-name script_bindings "* | \
    *" --crate-name media "* | *" --crate-name rustyweb "*)
    exec "$rustc" "$@" $RUSTYWEB_PGO
    ;;
esac
exec "$rustc" "$@"

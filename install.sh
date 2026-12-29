#!/bin/sh
# Builds AgentMemory and installs it for this user. Arguments go to `agentmemory install`, such as --agent claude.
set -eu
command -v cargo >/dev/null || { echo "Rust is missing. Install it from https://rustup.rs and run this again." >&2; exit 1; }
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cores=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
cd "$here"
cargo build --release --locked --jobs $(( cores > 1 ? cores / 2 : 1 ))
exec "${CARGO_TARGET_DIR:-target}/release/agentmemory" install "$@"

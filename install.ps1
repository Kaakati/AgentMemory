# Builds AgentMemory and installs it for this user. Arguments go to `agentmemory install`, such as --agent claude.
$ErrorActionPreference = 'Stop'
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw 'Rust is missing. Install it from https://rustup.rs and run this again.' }
$jobs = [Math]::Max(1, [int][Math]::Floor([Environment]::ProcessorCount / 2))
$manifest = Join-Path $PSScriptRoot 'Cargo.toml'
cargo build --release --locked --jobs $jobs --manifest-path $manifest
if ($LASTEXITCODE -ne 0) { throw 'The build failed.' }
$target = (cargo metadata --no-deps --format-version 1 --manifest-path $manifest | ConvertFrom-Json).target_directory
& (Join-Path $target 'release\agentmemory.exe') install @args
exit $LASTEXITCODE

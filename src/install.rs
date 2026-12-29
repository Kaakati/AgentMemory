//! `agentmemory install`: looks at the graphics card, fetches what that card needs, proves it works, and connects
//! Claude Code and Codex through a plugin written around this program's own path. Running it again repairs or updates.

use crate::config::Config;
use crate::encoder::{Encoder, LocalEncoder};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const PLUGIN: [(&str, &str); 8] = [
    (
        ".claude-plugin/marketplace.json",
        include_str!("../plugin/.claude-plugin/marketplace.json"),
    ),
    (
        ".agents/plugins/marketplace.json",
        include_str!("../plugin/.agents/plugins/marketplace.json"),
    ),
    (
        "agentmemory/.claude-plugin/plugin.json",
        include_str!("../plugin/agentmemory/.claude-plugin/plugin.json"),
    ),
    (
        "agentmemory/.codex-plugin/plugin.json",
        include_str!("../plugin/agentmemory/.codex-plugin/plugin.json"),
    ),
    ("agentmemory/.mcp.json", include_str!("../plugin/agentmemory/.mcp.json")),
    (
        "agentmemory/hooks/hooks.json",
        include_str!("../plugin/agentmemory/hooks/hooks.json"),
    ),
    (
        "agentmemory/hooks/codex.json",
        include_str!("../plugin/agentmemory/hooks/codex.json"),
    ),
    (
        "agentmemory/skills/memory/SKILL.md",
        include_str!("../plugin/agentmemory/skills/memory/SKILL.md"),
    ),
];
const ID: &str = "agentmemory@agentmemory";
const AGENTS: [&str; 2] = ["claude", "codex"];

/// Installs for one agent, or for each one found. Returns the installed program.
pub fn install(cfg: &Config, agent: Option<&str>) -> Result<PathBuf> {
    ensure!(agent.is_none_or(|a| AGENTS.contains(&a)), "--agent is claude or codex");
    println!("1. Graphics card");
    prepare_gpu(cfg);
    println!("2. Models and a speed test");
    let encoder = LocalEncoder::new(&cfg.home, cfg.gpu);
    encoder.fetch()?;
    speed(&encoder)?;
    println!("3. Program");
    let exe = place(&cfg.home)?;
    println!("   {}", exe.display());
    match on_path(exe.parent().context("the program has no folder")?, true) {
        Ok(said) => println!("   {said}"),
        Err(e) => println!("   `agentmemory` is not on your PATH ({e:#}); use the full path above"),
    }
    println!("4. Agents");
    let plugin = cfg.home.join("plugin");
    write_plugin(&plugin, &exe)?;
    for name in AGENTS.into_iter().filter(|a| agent.is_none_or(|b| b == *a)) {
        match program(name) {
            None => println!("   {name}: not installed here, skipped"),
            Some(cli) => match connect(name, &cli, &plugin) {
                Ok(()) => println!("   {name}: connected; takes effect in new sessions"),
                Err(e) => println!("   {name}: NOT connected: {e:#}"),
            },
        }
    }
    Ok(exe)
}

/// Disconnects the agents. The memory itself stays.
pub fn uninstall(cfg: &Config) -> Result<()> {
    for name in AGENTS {
        let Some(cli) = program(name) else { continue };
        let verb = if name == "claude" { "uninstall" } else { "remove" };
        let done = run(&cli, &["plugin", verb, ID])
            .and_then(|()| run(&cli, &["plugin", "marketplace", "remove", "agentmemory"]));
        match done {
            Ok(()) => println!("{name}: disconnected"),
            Err(e) => println!("{name}: {e:#}"),
        }
    }
    if let Err(e) = on_path(&cfg.home.join("bin"), false) {
        println!("PATH: {e:#}");
    }
    println!(
        "Your memory is still in {}. Delete that folder to remove it.",
        cfg.home.display()
    );
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn prepare_gpu(_: &Config) {
    println!("   this build uses the CPU only");
}

#[cfg(feature = "gpu")]
fn prepare_gpu(cfg: &Config) {
    use crate::gpu;
    if cfg.gpu == crate::config::Gpu::Off {
        println!("   turned off in the settings; using the CPU");
        return;
    }
    let plan = gpu::detect(&cfg.home);
    let Some((kind, name)) = &plan.card else {
        println!("   none found; using the CPU");
        return;
    };
    println!("   {name}");
    if *kind == gpu::Kind::Nvidia && cfg!(windows) && !plan.backends.contains(&gpu::Backend::Cuda) {
        if gpu::has_cuda() {
            println!("   CUDA 13 found; fetching NVIDIA cuDNN (400 MB, once, under NVIDIA's licence)");
            if let Err(e) = gpu::install_cudnn(&cfg.home) {
                println!("   cuDNN failed, so DirectML it is: {e:#}");
            }
        } else {
            println!(
                "   CUDA 13 toolkit not found, so DirectML it is; install the toolkit and run this again for more speed"
            );
        }
    }
    let backends = gpu::detect(&cfg.home).backends;
    println!(
        "   will use: {}",
        backends
            .iter()
            .map(|b| b.name())
            .chain(["CPU"])
            .collect::<Vec<_>>()
            .join(", then ")
    );
}

/// Embeds a small batch the way a real job does, and says how fast that was.
pub fn speed(encoder: &LocalEncoder) -> Result<()> {
    let passage =
        "We moved the billing service to another provider, and this is roughly how long a stored passage is. "
            .repeat(12);
    let docs = vec![passage.as_str(); 128];
    encoder.begin_job(docs.len());
    // The CPU needs over ten seconds for what a card does at once.
    let docs = if encoder.on_gpu() { &docs[..] } else { &docs[..16] };
    encoder.embed_docs(&docs[..8])?;
    let start = std::time::Instant::now();
    encoder.embed_docs(docs)?;
    println!(
        "   {:.0} long passages a second",
        docs.len() as f64 / start.elapsed().as_secs_f64()
    );
    encoder.end_job();
    Ok(())
}

/// Copies this program and its libraries to `home/bin`, so moving or cleaning the build folder breaks nothing.
fn place(home: &Path) -> Result<PathBuf> {
    let from = std::env::current_exe()?;
    let bin = home.join("bin");
    std::fs::create_dir_all(&bin)?;
    let to = bin.join(from.file_name().context("this program has no name")?);
    if same(&from, &to) {
        return Ok(to);
    }
    let library = |p: &Path| {
        let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        name == "directml.dll" || name.starts_with("onnxruntime") || name.starts_with("libonnxruntime")
    };
    let folder = from.parent().context("this program has no folder")?;
    let libraries = std::fs::read_dir(folder)?
        .flatten()
        .map(|f| f.path())
        .filter(|p| library(p));
    for file in libraries.chain([from.clone()]) {
        let target = bin.join(file.file_name().unwrap_or_default());
        if target.exists() {
            // Windows lets a running program be renamed, but not overwritten.
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_millis();
            std::fs::rename(&target, target.with_extension(format!("{stamp}.old")))?;
        }
        std::fs::copy(&file, &target).with_context(|| format!("copying to {}", target.display()))?;
    }
    for old in std::fs::read_dir(&bin)?
        .flatten()
        .filter(|f| f.path().extension().is_some_and(|e| e == "old"))
    {
        // One still in use by an open session stays until the next install.
        let _ = std::fs::remove_file(old.path());
    }
    Ok(to)
}

fn same(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

fn write_plugin(dir: &Path, exe: &Path) -> Result<()> {
    // Forward slashes work everywhere on Windows and need no escaping in JSON.
    let exe = if cfg!(windows) {
        exe.to_string_lossy().replace('\\', "/")
    } else {
        exe.to_string_lossy().into_owned()
    };
    for (file, text) in PLUGIN {
        let text = text
            .replace("{{EXE}}", &exe)
            .replace("{{VERSION}}", env!("CARGO_PKG_VERSION"));
        let path = dir.join(file);
        std::fs::create_dir_all(path.parent().context("a plugin file has no folder")?)?;
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

fn connect(agent: &str, cli: &Path, plugin: &Path) -> Result<()> {
    let folder = plugin.to_str().context("the data folder's name is not text")?;
    // An older copy may be there: Codex keeps its own, and takes a new one only after removal.
    let _ = quiet(cli, &["plugin", "marketplace", "add", folder]);
    if agent == "claude" {
        let _ = quiet(cli, &["plugin", "marketplace", "update", "agentmemory"]);
        run(cli, &["plugin", "install", ID, "--scope", "user"])
    } else {
        let _ = quiet(cli, &["plugin", "remove", ID]);
        run(cli, &["plugin", "add", ID])
    }
}

/// The agent's command, including the `.cmd` files npm makes on Windows.
/// Makes `agentmemory` a command in new terminals, or undoes that.
#[cfg(windows)]
fn on_path(bin: &Path, on: bool) -> Result<String> {
    // Read and written unexpanded, so entries such as %USERPROFILE%\\x stay as they are. At the end of the list, so the
    // libraries beside the program never come before another program's own. The last lines tell running programs.
    const SCRIPT: &str = "$ErrorActionPreference = 'Stop'
$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
$old = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
$rest = @($old.Split(';') | Where-Object { $_ -and $_.TrimEnd('\\') -ne $env:AM_BIN })
$has = $rest.Count -ne @($old.Split(';') | Where-Object { $_ }).Count
if ($has -eq ($env:AM_ON -eq '1')) { 'same'; exit }
if ($env:AM_ON -eq '1') { $new = $old.TrimEnd(';') + ';' + $env:AM_BIN } else { $new = $rest -join ';' }
$kind = if ($old) { $key.GetValueKind('Path') } else { 'ExpandString' }
$key.SetValue('Path', $new.TrimStart(';'), $kind)
[Environment]::SetEnvironmentVariable('AGENTMEMORY_PATH_SET', '1', 'User')
[Environment]::SetEnvironmentVariable('AGENTMEMORY_PATH_SET', $null, 'User')
'changed'";
    let out = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", SCRIPT])
        .env("AM_BIN", bin)
        .env("AM_ON", if on { "1" } else { "0" })
        .stdin(Stdio::null())
        .output()?;
    ensure!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr).trim());
    Ok(if String::from_utf8_lossy(&out.stdout).contains("changed") {
        "added to your PATH; `agentmemory` works in new terminals".into()
    } else {
        "`agentmemory` is on your PATH".into()
    })
}

#[cfg(unix)]
fn on_path(bin: &Path, on: bool) -> Result<String> {
    let user = std::env::home_dir().context("this user has no home folder")?;
    let folder = user.join(".local/bin");
    let link = folder.join("agentmemory");
    let program = bin.join("agentmemory");
    let ours = std::fs::read_link(&link).is_ok_and(|to| to == program);
    if ours {
        std::fs::remove_file(&link)?;
    }
    if !on {
        return Ok(String::new());
    }
    std::fs::create_dir_all(&folder)?;
    std::os::unix::fs::symlink(&program, &link).with_context(|| format!("linking {}", link.display()))?;
    let listed = std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d == folder));
    Ok(if listed {
        "`agentmemory` is on your PATH".into()
    } else {
        format!("linked in {}; add that folder to your PATH", folder.display())
    })
}

pub fn program(name: &str) -> Option<PathBuf> {
    let endings: &[&str] = if cfg!(windows) { &[".exe", ".cmd"] } else { &[""] };
    std::env::split_paths(&std::env::var_os("PATH")?)
        .flat_map(|d| endings.iter().map(move |e| d.join(format!("{name}{e}"))))
        .find(|p| p.is_file())
}

fn quiet(cli: &Path, args: &[&str]) -> Result<std::process::Output> {
    Ok(Command::new(cli).args(args).stdin(Stdio::null()).output()?)
}

fn run(cli: &Path, args: &[&str]) -> Result<()> {
    let out = quiet(cli, args)?;
    let said = [out.stderr, out.stdout].concat();
    ensure!(out.status.success(), "{}", String::from_utf8_lossy(&said).trim());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plugin_files_are_valid_for_paths_with_spaces() {
        let dir = std::env::temp_dir().join(format!("agentmemory-plugin-{}", std::process::id()));
        for exe in ["C:\\Users\\Ann Lee\\bin\\agentmemory.exe", "C:\\bin\\agentmemory.exe"] {
            write_plugin(&dir, Path::new(exe)).unwrap();
            for (file, _) in PLUGIN {
                let text = std::fs::read_to_string(dir.join(file)).unwrap();
                assert!(!text.contains("{{"), "{file}");
                if file.ends_with(".json") {
                    serde_json::from_str::<serde_json::Value>(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

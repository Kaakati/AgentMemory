//! Where everything lives and what gets indexed: `config.json` in the data folder, plus environment overrides.

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ToolOutput {
    None,
    Apps,
    All,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gpu {
    Auto,
    On,
    Off,
}

/// The Claude model for each step of learning from chats. Codex has no choice here: it uses its own default.
#[derive(Clone, Debug)]
pub struct Models {
    pub learn: String,
    pub compare: String,
    pub decide: String,
}

/// The names Claude Code takes for the latest model of each kind, cheapest first.
pub const MODELS: [&str; 4] = ["haiku", "sonnet", "opus", "fable"];

#[derive(Clone, Debug)]
pub struct Config {
    pub home: PathBuf,
    pub claude_projects: PathBuf,
    pub codex_home: PathBuf,
    pub pi_sessions: PathBuf,
    pub antigravity_home: PathBuf,
    pub opencode_db: PathBuf,
    /// `None` reads every agent.
    pub agents: Option<Vec<String>>,
    pub tools: ToolOutput,
    pub redact_secrets: bool,
    /// Rules found in chats are decided by an agent instead of waiting for the user.
    pub approve_auto: bool,
    pub gpu: Gpu,
    pub distill: bool,
    pub distill_daily: usize,
    pub models: Models,
    pub folders: Vec<PathBuf>,
    pub ticket_prefixes: Vec<String>,
    /// Project key to checkout folder, for reading files and git history.
    pub repo_roots: HashMap<String, PathBuf>,
}

fn user_home() -> Result<PathBuf> {
    std::env::home_dir().context("this user has no home folder")
}

fn expand(path: &str, user: &Path) -> PathBuf {
    match path.strip_prefix('~') {
        Some(rest) => user.join(rest.trim_start_matches(['/', '\\'])),
        None => PathBuf::from(path),
    }
}

/// The setting an agent may not change: it decides whether rules need the user.
pub const APPROVE: &str = "approveRules";

/// The settings that `agentmemory config <name> <value>` can save.
pub const SETTINGS: [(&str, &str); 14] = [
    (
        "agents",
        "list of claude, codex, pi, opencode, antigravity; or \"all\" (default)",
    ),
    (
        "tools",
        "which tool output is stored and searchable: none (default), apps (MCP tools), all",
    ),
    (
        "redactSecrets",
        "blank known secret formats in stored tool output: true (default) or false",
    ),
    (
        "gpu",
        "embedding device: auto (default, GPU for larger jobs, CPU otherwise), on, off",
    ),
    ("folders", "list of folders of .md, .markdown and .txt notes to index"),
    (
        "ticketPrefixes",
        "list of ticket prefixes such as [\"SHA\"], so SHA-417 is recognised",
    ),
    (
        "repoRoots",
        "object from project key to checkout folder; usually learned from the chats",
    ),
    (
        "distill",
        "let the agent a finished chat was held with read it for lessons, decisions and facts: on (default) or off",
    ),
    ("distillDaily", "how many such readings a day, default 40"),
    (
        "learnModel",
        "Claude model that reads chats for notes: haiku (default), sonnet, opus or fable. Codex uses its own default model",
    ),
    (
        "compareModel",
        "Claude model that checks whether a new note repeats or contradicts an old one: haiku, sonnet (default), opus or fable",
    ),
    (
        "decideModel",
        "Claude model that decides about rules found in chats: haiku, sonnet (default), opus or fable",
    ),
    (
        APPROVE,
        "who decides about rules found in chats: ask (default, the user) or auto (the agent that read them, for all of them). Only the user can set this",
    ),
    ("claudeHome", "Claude Code's folder, default ~/.claude"),
];

/// The data folder an installed program sits in, as `<home>/bin/agentmemory` beside `<home>/plugin`. Codex starts MCP
/// servers without the user's environment variables, so the variable alone would send them to another database.
pub fn installed_home() -> Option<PathBuf> {
    // The command may be a link to the program.
    let exe = std::env::current_exe().ok()?;
    let exe = if cfg!(windows) { exe } else { exe.canonicalize().ok()? };
    let bin = exe.parent().filter(|b| b.ends_with("bin"))?;
    bin.parent()
        .filter(|h| h.join("plugin/agentmemory").is_dir())
        .map(Path::to_owned)
}

impl Config {
    pub fn load() -> Result<Config> {
        let user = user_home()?;
        let home = std::env::var_os("AGENTMEMORY_HOME")
            .map(PathBuf::from)
            .or_else(installed_home)
            .unwrap_or_else(|| user.join(".agentmemory"));
        std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
        let raw = read_file(&home)?;
        Config::from_value(home, &user, &raw)
    }

    pub fn from_value(home: PathBuf, user: &Path, raw: &Map<String, Value>) -> Result<Config> {
        let path = |key: &str, env: &str, default: PathBuf| {
            std::env::var(env)
                .ok()
                .or_else(|| raw.get(key).and_then(Value::as_str).map(str::to_owned))
                .map_or(default, |p| expand(&p, user))
        };
        let strings = |key: &str| -> Result<Vec<String>> {
            match raw.get(key) {
                None | Some(Value::Null) => Ok(vec![]),
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .with_context(|| format!("{key} must be a list of strings"))
                    })
                    .collect(),
                Some(_) => bail!("{key} in config.json must be a list of strings"),
            }
        };
        let model = |key: &str, default: &str| -> Result<String> {
            match raw.get(key) {
                None | Some(Value::Null) => Ok(default.to_owned()),
                Some(Value::String(m)) if MODELS.contains(&m.as_str()) => Ok(m.clone()),
                Some(other) => bail!("{key} must be one of {}, not {other}", MODELS.join(", ")),
            }
        };
        let claude = path("claudeHome", "CLAUDE_CONFIG_DIR", user.join(".claude"));
        let agents = match raw.get("agents") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if s == "all" => None,
            _ => Some(strings("agents")?),
        };
        Ok(Config {
            claude_projects: claude.join("projects"),
            codex_home: path("codexHome", "CODEX_HOME", user.join(".codex")),
            pi_sessions: path(
                "piSessions",
                "PI_CODING_AGENT_SESSION_DIR",
                user.join(".pi/agent/sessions"),
            ),
            antigravity_home: path(
                "antigravityHome",
                "ANTIGRAVITY_HOME",
                user.join(".gemini/antigravity-cli"),
            ),
            opencode_db: path(
                "opencodeDb",
                "OPENCODE_DB",
                user.join(".local/share/opencode/opencode.db"),
            ),
            agents,
            tools: match raw.get("tools").and_then(Value::as_str).unwrap_or("none") {
                "none" => ToolOutput::None,
                "apps" => ToolOutput::Apps,
                "all" => ToolOutput::All,
                other => bail!("tools must be none, apps or all, not {other:?}"),
            },
            redact_secrets: raw.get("redactSecrets").and_then(Value::as_bool).unwrap_or(true),
            gpu: match raw.get("gpu").map_or("auto", |v| match v {
                Value::Bool(true) => "on",
                Value::Bool(false) => "off",
                other => other.as_str().unwrap_or("auto"),
            }) {
                "auto" => Gpu::Auto,
                "on" => Gpu::On,
                "off" => Gpu::Off,
                other => bail!("gpu must be auto, on or off, not {other:?}"),
            },
            distill: match raw.get("distill") {
                None | Some(Value::Null | Value::Bool(true)) => true,
                Some(Value::Bool(false)) => false,
                Some(v) if v == "on" => true,
                Some(v) if v == "off" => false,
                Some(other) => bail!("distill must be on or off, not {other}"),
            },
            distill_daily: match raw.get("distillDaily") {
                None | Some(Value::Null) => 40,
                Some(v) => v.as_u64().context("distillDaily must be a number")? as usize,
            },
            models: Models {
                learn: model("learnModel", "haiku")?,
                compare: model("compareModel", "sonnet")?,
                decide: model("decideModel", "sonnet")?,
            },
            approve_auto: match raw.get(APPROVE) {
                None | Some(Value::Null) => false,
                Some(v) if v == "ask" => false,
                Some(v) if v == "auto" => true,
                Some(other) => bail!("{APPROVE} must be ask or auto, not {other}"),
            },
            folders: strings("folders")?.iter().map(|p| expand(p, user)).collect(),
            ticket_prefixes: strings("ticketPrefixes")?
                .into_iter()
                .filter(|p| (2..=6).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_uppercase()))
                .collect(),
            repo_roots: raw
                .get("repoRoots")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.clone(), expand(v.as_str()?, user))))
                .collect(),
            home,
        })
    }

    pub fn db_path(&self) -> PathBuf {
        self.home.join("memory.db")
    }

    pub fn reads(&self, agent: &str) -> bool {
        self.agents.as_ref().is_none_or(|list| list.iter().any(|a| a == agent))
    }

    pub fn keeps_tool(&self, name: &str) -> bool {
        // Its own search replies would only feed old hits back into the index.
        if name.contains("agentmemory") || name.contains("memhole") {
            return false;
        }
        match self.tools {
            ToolOutput::None => false,
            ToolOutput::Apps => name.starts_with("mcp__"),
            ToolOutput::All => true,
        }
    }
}

pub fn read_file(home: &Path) -> Result<Map<String, Value>> {
    let path = home.join("config.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text).with_context(|| format!("{} does not parse", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// Saves one setting after checking that the whole file still loads. `default` removes it.
pub fn save(home: &Path, key: &str, value: &str) -> Result<()> {
    if !SETTINGS.iter().any(|(name, _)| *name == key) {
        bail!("no setting named {key}; run `agentmemory config` to list them");
    }
    let mut raw = read_file(home)?;
    if value == "default" {
        raw.remove(key);
    } else {
        raw.insert(key.into(), serde_json::from_str(value).unwrap_or_else(|_| json!(value)));
    }
    Config::from_value(home.to_owned(), &user_home()?, &raw)?;
    let tmp = home.join("config.json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&raw)?)?;
    std::fs::rename(&tmp, home.join("config.json"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_step_has_its_own_model() {
        let load = |raw: Value| Config::from_value("h".into(), Path::new("u"), raw.as_object().unwrap());
        let m = load(json!({})).unwrap().models;
        assert_eq!([&*m.learn, &*m.compare, &*m.decide], ["haiku", "sonnet", "sonnet"]);
        let m = load(json!({"learnModel": "opus", "decideModel": "fable"}))
            .unwrap()
            .models;
        assert_eq!([&*m.learn, &*m.compare, &*m.decide], ["opus", "sonnet", "fable"]);
        assert!(load(json!({"compareModel": "--tools"})).is_err());
    }
}

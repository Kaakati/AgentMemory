//! One reader per agent: each turns a session file into the same [`Row`] shape.

use crate::config::Config;
use crate::text::{by_an_agent, is_injected, iso, project_key, redact, sha};
use anyhow::{Context, Result};
use regex::Regex;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

#[derive(Clone, Debug)]
pub struct Row {
    /// `transcript`, `memory` (notes) or `tool`.
    pub source: &'static str,
    pub agent: &'static str,
    pub project: String,
    pub cwd: Option<String>,
    pub session: Option<String>,
    /// `user`, `assistant`, `agent-prompt` (a task written by an agent for its helper) or `tool`.
    pub role: Option<&'static str>,
    pub ts: Option<String>,
    pub text: String,
    pub hash: String,
    /// `conversation` is searchable; `injected`, `refusal` are archived; `tool` has its own lane.
    pub kind: &'static str,
    pub tool: Option<String>,
    /// Another agent's words, which this agent copied into a chat of its own.
    pub imported: bool,
}

/// A `memory_private` call found in a chat: which messages it covers is worked out at indexing.
#[derive(Clone, Debug)]
pub struct Marker {
    pub session: String,
    pub ts: String,
    pub action: String,
}

#[derive(Default, Debug)]
pub struct Parsed {
    pub rows: Vec<Row>,
    pub markers: Vec<Marker>,
    /// Hashes of messages that are not worth keeping. An earlier version may have stored them.
    pub discarded: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reader {
    Claude,
    ClaudeMemory,
    Codex,
    Pi,
    Antigravity,
    Opencode,
    Notes,
}

#[derive(Clone, Debug)]
pub struct Source {
    pub reader: Reader,
    pub path: PathBuf,
    pub mark: String,
    /// The key of the chat that this one was imported from, if that chat is read too.
    pub copy_of: Option<String>,
}

impl Source {
    pub fn key(&self) -> String {
        slashed(&self.path)
    }

    /// Notes follow their file: an edit or a deletion replaces what is stored.
    pub fn mirrors(&self) -> bool {
        matches!(self.reader, Reader::ClaudeMemory | Reader::Notes)
    }
}

pub fn slashed(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

const NOTE_MAX_BYTES: u64 = 256 * 1024;
const SKIPPED_FOLDERS: [&str; 5] = [
    "node_modules",
    "site-packages",
    "tool-results",
    "steps",
    ".user_uploaded",
];
/// Bump when a reader's output changes, so unchanged files are read again.
const READER_VERSION: u32 = 3;

fn walk(dir: &Path, skip_hidden: bool, visit: &mut dyn FnMut(PathBuf)) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if (skip_hidden && name.starts_with('.')) || SKIPPED_FOLDERS.contains(&&*name) {
            continue;
        }
        // Links are not followed: a cycle would never end and a target would be read twice.
        match entry.file_type() {
            Ok(t) if t.is_dir() => walk(&entry.path(), skip_hidden, visit),
            Ok(t) if t.is_file() => visit(entry.path()),
            _ => {}
        }
    }
}

/// The chats that Codex copied from Claude Code: Codex's id for the copy, and the key of the original.
fn codex_imports(cfg: &Config) -> HashMap<String, String> {
    let list = std::fs::read(cfg.codex_home.join("external_agent_session_imports.json")).unwrap_or_default();
    let list: Value = serde_json::from_slice(&list).unwrap_or_default();
    list["records"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let original = r["source_path"].as_str()?;
            let original = original.strip_prefix(r"\\?\").unwrap_or(original);
            Some((string(&r["imported_thread_id"])?, slashed(Path::new(original))))
        })
        .collect()
}

/// Every file to read, newest first, so the most useful chats are searchable soonest.
pub fn sources(cfg: &Config) -> Vec<Source> {
    let mut found: Vec<(std::time::SystemTime, Source)> = Vec::new();
    let imports = if cfg.reads("claude") && cfg.reads("codex") {
        codex_imports(cfg)
    } else {
        HashMap::new()
    };
    let mut add = |reader: Reader, path: PathBuf| {
        let Ok(meta) = std::fs::metadata(&path) else {
            return;
        };
        if reader == Reader::Notes && meta.len() > NOTE_MAX_BYTES {
            return;
        }
        let modified = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        let mut mark = format!("{READER_VERSION}:{:?}:{}:{}", cfg.tools, cfg.redact_secrets, meta.len());
        mark += &format!(":{}", iso(modified));
        if reader == Reader::Opencode {
            // SQLite writes land in the log first, so the main file alone can look unchanged.
            let wal = std::fs::metadata(format!("{}-wal", path.display()));
            mark += &format!(":{:?}", wal.and_then(|m| m.modified()).ok().map(iso));
        }
        let copy_of = (reader == Reader::Codex)
            .then(|| imports.get(thread_id(&path)?).cloned())
            .flatten();
        if let Some(original) = &copy_of {
            // Codex can add a chat to its list after writing it, so that has to count as a change.
            mark += &format!(":{original}");
        }
        found.push((
            modified,
            Source {
                reader,
                path,
                mark,
                copy_of,
            },
        ));
    };
    let ext = |p: &Path| {
        p.extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    };
    if cfg.reads("claude") {
        walk(&cfg.claude_projects, false, &mut |p| {
            if ext(&p) == "jsonl" {
                add(Reader::Claude, p);
            } else if ext(&p) == "md" && slashed(&p).contains("/memory/") && !p.ends_with("MEMORY.md") {
                add(Reader::ClaudeMemory, p);
            }
        });
    }
    if cfg.reads("codex") {
        for dir in ["sessions", "archived_sessions"] {
            walk(&cfg.codex_home.join(dir), false, &mut |p| {
                let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
                if name.starts_with("rollout-") && (name.ends_with(".jsonl") || name.ends_with(".jsonl.zst")) {
                    add(Reader::Codex, p);
                }
            });
        }
    }
    if cfg.reads("pi") {
        walk(&cfg.pi_sessions, false, &mut |p| {
            if ext(&p) == "jsonl" {
                add(Reader::Pi, p);
            }
        });
    }
    if cfg.reads("antigravity") {
        walk(&cfg.antigravity_home.join("brain"), false, &mut |p| {
            if slashed(&p).ends_with("/.system_generated/logs/transcript_full.jsonl") {
                add(Reader::Antigravity, p);
            }
        });
    }
    if cfg.reads("opencode") && cfg.opencode_db.is_file() {
        add(Reader::Opencode, cfg.opencode_db.clone());
    }
    for folder in &cfg.folders {
        walk(folder, true, &mut |p| {
            if matches!(ext(&p).as_str(), "md" | "markdown" | "txt") {
                add(Reader::Notes, p);
            }
        });
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    let mut seen = std::collections::HashSet::new();
    found
        .into_iter()
        .map(|(_, s)| s)
        .filter(|s| seen.insert(s.key()))
        .collect()
}

pub fn read(source: &Source, cfg: &Config) -> Result<Parsed> {
    let path = &source.path;
    match source.reader {
        Reader::Claude => claude(path, cfg),
        Reader::Codex => codex(path, cfg),
        Reader::Pi => pi(path, cfg),
        Reader::Antigravity => antigravity(path, cfg),
        Reader::Opencode => opencode(path, cfg),
        Reader::ClaudeMemory => note(path, &claude_project(path), "claude"),
        Reader::Notes => {
            let root = cfg
                .folders
                .iter()
                .filter(|f| path.starts_with(f))
                .max_by_key(|f| f.as_os_str().len());
            note(
                path,
                &project_key(&root.map(|r| r.to_string_lossy()).unwrap_or_default()),
                "notes",
            )
        }
    }
    .with_context(|| format!("reading {}", path.display()))
}

/// Calls `each` with every line that parses. Lines are read one at a time: some rollouts are gigabytes.
fn json_lines(reader: impl Read, wanted: impl Fn(&[u8]) -> bool, mut each: impl FnMut(Value)) -> Result<()> {
    let mut reader = BufReader::with_capacity(1 << 20, reader);
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        if wanted(&line)
            && let Ok(value) = serde_json::from_slice(&line)
        {
            each(value);
        }
    }
}

fn contains(line: &[u8], needle: &str) -> bool {
    line.windows(needle.len()).any(|w| w == needle.as_bytes())
}

fn string(v: &Value) -> Option<String> {
    v.as_str().map(str::to_owned)
}

/// The text of a message whose content is a string or a list of typed blocks.
fn block_text(content: &Value, types: &[&str]) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|b| b["type"].as_str().is_some_and(|t| types.contains(&t)))
            .filter_map(|b| b["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// What every row of one session shares.
#[derive(Clone)]
struct Place {
    agent: &'static str,
    project: String,
    cwd: Option<String>,
    session: Option<String>,
}

impl Place {
    fn turn(&self, role: &'static str, ts: Option<String>, text: String, hash: String) -> Row {
        let kind = if is_injected(&text) { "injected" } else { "conversation" };
        let role = if role == "user" && by_an_agent(&text) {
            "agent-prompt"
        } else {
            role
        };
        Row {
            source: "transcript",
            agent: self.agent,
            project: self.project.clone(),
            cwd: self.cwd.clone(),
            session: self.session.clone(),
            role: Some(role),
            ts,
            text,
            hash,
            kind,
            tool: None,
            imported: false,
        }
    }

    fn tool(&self, cfg: &Config, id: &str, name: &str, input: &str, output: &str, ts: Option<String>) -> Option<Row> {
        if !cfg.keeps_tool(name) {
            return None;
        }
        let raw = format!("{name}\n{input}\n{output}");
        let text = if cfg.redact_secrets { redact(&raw) } else { raw };
        let hash = sha(&format!("tool:{}:{id}", self.agent));
        let mut row = self.turn("tool", ts, text, hash);
        (row.source, row.kind, row.tool) = ("tool", "tool", Some(name.to_owned()));
        Some(row)
    }

    fn marker(&self, name: &str, input: &Value, ts: Option<&str>) -> Option<Marker> {
        if !name.ends_with("memory_private") {
            return None;
        }
        let parsed;
        let input = match input {
            Value::String(s) => {
                parsed = serde_json::from_str(s).unwrap_or(Value::Null);
                &parsed
            }
            other => other,
        };
        Some(Marker {
            session: self.session.clone()?,
            ts: ts?.to_owned(),
            action: string(&input["action"])?,
        })
    }
}

fn claude_project(path: &Path) -> String {
    let path = slashed(path);
    path.split("/projects/")
        .nth(1)
        .and_then(|p| p.split('/').next())
        .unwrap_or("?")
        .to_owned()
}

/// Whether a person wrote this prompt. Scripts and other agents drive Claude Code too, often far more than people do.
fn by_hand(ev: &Value) -> bool {
    match ev["origin"]["kind"].as_str() {
        Some(kind) => kind == "human",
        None => {
            !ev["entrypoint"].as_str().is_some_and(|e| e.starts_with("sdk"))
                && ev["promptSource"] != "system"
                && !ev["message"]["content"]
                    .as_str()
                    .is_some_and(|t| t.starts_with("Another Claude session sent a message"))
        }
    }
}

fn claude(path: &Path, cfg: &Config) -> Result<Parsed> {
    let project = claude_project(path);
    let helper = slashed(path).contains("/subagents/");
    let mut out = Parsed::default();
    let mut calls: HashMap<String, (String, String)> = HashMap::new();
    let turn = |l: &[u8]| contains(l, r#""message""#) && (contains(l, r#""user""#) || contains(l, r#""assistant""#));
    json_lines(File::open(path)?, turn, |ev| {
        let role = match ev["type"].as_str() {
            Some("user") if helper || ev["isSidechain"] == true || !by_hand(&ev) => "agent-prompt",
            Some("user") => "user",
            Some("assistant") => "assistant",
            _ => return,
        };
        let msg = &ev["message"];
        let ts = string(&ev["timestamp"]);
        let place = Place {
            agent: "claude",
            project: project.clone(),
            cwd: string(&ev["cwd"]),
            session: string(&ev["sessionId"]),
        };
        for block in msg["content"].as_array().into_iter().flatten() {
            if block["type"] == "tool_use" {
                let name = block["name"].as_str().unwrap_or_default();
                out.markers.extend(place.marker(name, &block["input"], ts.as_deref()));
                if cfg.keeps_tool(name)
                    && let Some(id) = block["id"].as_str()
                {
                    calls.insert(id.to_owned(), (name.to_owned(), block["input"].to_string()));
                }
            } else if block["type"] == "tool_result"
                && let Some(id) = block["tool_use_id"].as_str()
                && let Some((name, input)) = calls.remove(id)
            {
                let output = block_text(&block["content"], &["text"]);
                out.rows.extend(place.tool(cfg, id, &name, &input, &output, ts.clone()));
            }
        }
        let text = block_text(&msg["content"], &["text"]).trim().to_owned();
        if text.is_empty() {
            return;
        }
        let hash = sha(&format!("claude:{}{text}", ev["uuid"].as_str().unwrap_or_default()));
        let mut row = place.turn(role, ts, text, hash);
        if ev["isApiErrorMessage"] == true || msg["model"] == "<synthetic>" || row.text.starts_with("API Error:") {
            row.kind = "refusal";
        } else if ev["isMeta"] == true {
            row.kind = "injected";
        }
        out.rows.push(row);
    })?;
    Ok(out)
}

/// How Codex begins a tool call or its output when it copies them from another agent's chat.
pub const IMPORTED_TOOL: &str = "[external_agent_tool_";

/// The chat's id, which ends a rollout's file name.
fn thread_id(path: &Path) -> Option<&str> {
    let name = path.file_name()?.to_str()?.split('.').next()?;
    name.get(name.len().checked_sub(36)?..)
}

fn codex(path: &Path, cfg: &Config) -> Result<Parsed> {
    let file = File::open(path)?;
    let input: Box<dyn Read> = if path.extension().is_some_and(|e| e == "zst") {
        Box::new(ruzstd::decoding::StreamingDecoder::new(BufReader::new(file)).context("zstd")?)
    } else {
        Box::new(file)
    };
    let mut place: Option<Place> = None;
    let mut scripted = false;
    let mut chain = String::new();
    // When the turns now being read were said, if they were imported.
    let mut imported: Option<String> = None;
    let mut out = Parsed::default();
    let mut calls: HashMap<String, (String, String)> = HashMap::new();
    let wanted = |l: &[u8]| {
        let head = &l[..l.len().min(400)];
        ["session_meta", "response_item", "task_started"]
            .iter()
            .any(|w| contains(head, w))
    };
    json_lines(input, wanted, |ev| {
        let p = &ev["payload"];
        if ev["type"] == "session_meta" {
            // A forked chat repeats its parent's header; the first one names this session.
            place.get_or_insert_with(|| {
                let cwd = string(&p["cwd"]);
                // claude-mem drives an agent of its own from its folder, and Codex imports those chats too.
                scripted = p["source"] == "exec"
                    || !p["source"]["subagent"].is_null()
                    || cwd.as_deref().is_some_and(|c| c.contains(".claude-mem"));
                Place {
                    agent: "codex",
                    project: cwd.as_deref().map_or("?".into(), project_key),
                    cwd,
                    session: string(&p["id"]),
                }
            });
            return;
        }
        let Some(place) = &place else { return };
        let ts = string(&ev["timestamp"]);
        match p["type"].as_str() {
            Some("task_started") => {
                let turn = p["turn_id"].as_str().unwrap_or_default();
                // An import can break off a turn and go on under a name like `rollout-2377`.
                if turn.starts_with("rollout-") {
                    return;
                }
                let copied = turn.starts_with("external-import-");
                // The lines of an imported turn carry the time of the import.
                imported = copied.then(|| {
                    p["started_at"]
                        .as_u64()
                        .map(|s| iso(std::time::UNIX_EPOCH + std::time::Duration::from_secs(s)))
                        .or(ts)
                        .unwrap_or_default()
                });
            }
            Some("function_call" | "custom_tool_call") => {
                let name = match (p["namespace"].as_str(), p["name"].as_str().unwrap_or_default()) {
                    (Some(ns), name) if ns.starts_with("mcp__") => {
                        format!("{}__{name}", ns.trim_end_matches("__"))
                    }
                    (_, name) => name.to_owned(),
                };
                let input = if p["arguments"].is_null() {
                    &p["input"]
                } else {
                    &p["arguments"]
                };
                out.markers.extend(place.marker(&name, input, ts.as_deref()));
                if cfg.keeps_tool(&name)
                    && let Some(id) = p["call_id"].as_str()
                {
                    calls.insert(id.to_owned(), (name, input.as_str().unwrap_or_default().to_owned()));
                }
            }
            Some("function_call_output" | "custom_tool_call_output") => {
                if let Some(id) = p["call_id"].as_str()
                    && let Some((name, input)) = calls.remove(id)
                {
                    let output = block_text(&p["output"], &["input_text", "output_text"]);
                    out.rows.extend(place.tool(cfg, id, &name, &input, &output, ts));
                }
            }
            Some("message") => {
                let role = match p["role"].as_str() {
                    Some("user") => "user",
                    Some("assistant") => "assistant",
                    _ => return,
                };
                let text = block_text(&p["content"], &["input_text", "output_text"])
                    .trim()
                    .to_owned();
                // Codex messages have no id. Chaining the hash tells two identical messages in one chat
                // apart, and a fork that repeats its parent's turns still matches them.
                chain = sha(&format!("codex:{chain}\n{role}\n{text}"));
                if text.is_empty() {
                    return;
                }
                // Imports spell out every tool call and its output as a message.
                if imported.is_some() && text.starts_with(IMPORTED_TOOL) {
                    out.discarded.push(chain.clone());
                    return;
                }
                let kinds = &p["internal_chat_message_metadata_passthrough"]["content_item_kinds"];
                let harness = role == "user"
                    && kinds.as_array().is_some_and(|k| {
                        !k.is_empty() && k.iter().all(|k| !k.as_str().unwrap_or_default().starts_with("user."))
                    });
                let shown = if scripted && role == "user" {
                    "agent-prompt"
                } else {
                    role
                };
                let mut row = place.turn(shown, imported.clone().or(ts), text, chain.clone());
                row.imported = imported.is_some();
                if harness {
                    row.kind = "injected";
                }
                out.rows.push(row);
            }
            _ => {}
        }
    })?;
    Ok(out)
}

fn pi(path: &Path, cfg: &Config) -> Result<Parsed> {
    let mut place: Option<Place> = None;
    let mut out = Parsed::default();
    let mut calls: HashMap<String, (String, Value)> = HashMap::new();
    json_lines(
        File::open(path)?,
        |_| true,
        |e| {
            if e["type"] == "session" {
                place.get_or_insert_with(|| {
                    let cwd = string(&e["cwd"]);
                    Place {
                        agent: "pi",
                        project: cwd.as_deref().map_or("?".into(), project_key),
                        cwd,
                        session: string(&e["id"]),
                    }
                });
                return;
            }
            let (Some(place), "message", Some(ts)) =
                (&place, e["type"].as_str().unwrap_or_default(), e["timestamp"].as_str())
            else {
                return;
            };
            let m = &e["message"];
            let id = format!(
                "pi:{ts}:{}:{}",
                m["role"].as_str().unwrap_or_default(),
                m["toolCallId"].as_str().unwrap_or_default()
            );
            let mut turn = |role, text: &str| {
                let text = text.trim();
                if !text.is_empty() {
                    out.rows
                        .push(place.turn(role, Some(ts.into()), text.into(), sha(&format!("{id}\n{text}"))));
                }
            };
            match m["role"].as_str() {
                Some("user") => turn("user", &block_text(&m["content"], &["text"])),
                Some("assistant") => {
                    turn("assistant", &block_text(&m["content"], &["text"]));
                    for b in m["content"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter(|b| b["type"] == "toolCall")
                    {
                        let name = b["name"].as_str().unwrap_or_default();
                        out.markers.extend(place.marker(name, &b["arguments"], Some(ts)));
                        calls.insert(
                            b["id"].as_str().unwrap_or_default().into(),
                            (name.into(), b["arguments"].clone()),
                        );
                    }
                }
                Some("bashExecution") => turn("user", &format!("!{}", m["command"].as_str().unwrap_or_default())),
                Some("toolResult") => {
                    if let Some((name, input)) = calls.remove(m["toolCallId"].as_str().unwrap_or_default()) {
                        let output = block_text(&m["content"], &["text"]);
                        out.rows
                            .extend(place.tool(cfg, &id, &name, &input.to_string(), &output, Some(ts.into())));
                    }
                }
                _ => {}
            }
        },
    )?;
    Ok(out)
}

fn antigravity(path: &Path, cfg: &Config) -> Result<Parsed> {
    static REQUEST: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?s)<USER_REQUEST>\n?(.*?)\n?</USER_REQUEST>").expect("request"));
    let chat_dir = path.ancestors().nth(3).context("unexpected antigravity path")?;
    let chat = chat_dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let cwd = chat_dir
        .ancestors()
        .nth(2)
        .and_then(|home| antigravity_folder(home, &chat));
    let place = Place {
        agent: "antigravity",
        project: cwd.as_deref().map_or("?".into(), project_key),
        cwd,
        session: Some(chat.clone()),
    };
    let mut out = Parsed::default();
    let mut pending: std::collections::VecDeque<(String, String)> = Default::default();
    json_lines(
        File::open(path)?,
        |_| true,
        |e| {
            let (Some(step), Some(ts)) = (e["step_index"].as_i64(), string(&e["created_at"])) else {
                return;
            };
            let kind = e["type"].as_str().unwrap_or_default();
            let content = e["content"].as_str().unwrap_or_default();
            let id = format!("agy:{chat}:{step}:{kind}");
            let mut turn = |role, text: &str, injected: bool| {
                let text = text.trim();
                if !text.is_empty() {
                    let mut row = place.turn(role, Some(ts.clone()), text.into(), sha(&format!("{id}\n{text}")));
                    if injected {
                        row.kind = "injected";
                    }
                    out.rows.push(row);
                }
            };
            match kind {
                "USER_INPUT" => {
                    pending.clear();
                    turn(
                        "user",
                        REQUEST
                            .captures(content)
                            .map_or(content, |c| c.get(1).map_or("", |m| m.as_str())),
                        false,
                    );
                }
                "PLANNER_RESPONSE" => {
                    turn("assistant", content, false);
                    pending.clear();
                    for c in e["tool_calls"].as_array().into_iter().flatten() {
                        let args = &c["args"];
                        let (name, input) = match (
                            c["name"].as_str(),
                            args["ServerName"].as_str(),
                            args["ToolName"].as_str(),
                        ) {
                            (Some("call_mcp_tool"), Some(s), Some(t)) => (format!("mcp__{s}__{t}"), &args["Arguments"]),
                            (name, ..) => (name.unwrap_or("tool").to_owned(), args),
                        };
                        out.markers.extend(place.marker(&name, input, Some(&ts)));
                        pending.push_back((name, input.to_string()));
                    }
                }
                "GENERIC" => {
                    if let Some((name, input)) = pending.pop_front() {
                        out.rows.extend(place.tool(cfg, &id, &name, &input, content, Some(ts)));
                    }
                }
                "SYSTEM_MESSAGE" => turn("user", content, true),
                _ => {}
            }
        },
    )?;
    Ok(out)
}

fn open_readonly(path: &Path) -> Result<Connection> {
    let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
    db.busy_timeout(std::time::Duration::from_secs(5))?;
    Ok(db)
}

fn antigravity_folder(home: &Path, chat: &str) -> Option<String> {
    let db = open_readonly(&home.join("conversation_summaries.db")).ok()?;
    let sql = "SELECT workspace_uris FROM conversation_summaries WHERE conversation_id = ?";
    let uris: String = db.query_row(sql, [chat], |r| r.get(0)).ok()?;
    let first: Vec<String> = serde_json::from_str(&uris).ok()?;
    let path = first
        .first()?
        .strip_prefix("file://")?
        .replace("%20", " ")
        .replace("%3A", ":");
    // file:///c:/x names c:/x, while file:///home/x names /home/x.
    let drive = path.as_bytes().get(2) == Some(&b':');
    Some(if drive { path[1..].to_owned() } else { path })
}

fn opencode(path: &Path, cfg: &Config) -> Result<Parsed> {
    let db = open_readonly(path)?;
    let mut stmt = db.prepare(
        "SELECT p.session_id, p.time_created, p.data, m.data, m.time_created, s.directory, s.parent_id IS NOT NULL
           FROM part p JOIN message m ON m.id = p.message_id JOIN session s ON s.id = p.session_id
          ORDER BY m.time_created, m.id, p.id",
    )?;
    let mut out = Parsed::default();
    let mut found = stmt.query([])?;
    while let Some(r) = found.next()? {
        let (Ok(part), Ok(message)) = (
            serde_json::from_str::<Value>(&r.get::<_, String>(2)?),
            serde_json::from_str::<Value>(&r.get::<_, String>(3)?),
        ) else {
            continue;
        };
        let role = match message["role"].as_str() {
            Some("user") if r.get(6)? => "agent-prompt",
            Some("user") => "user",
            Some("assistant") => "assistant",
            _ => continue,
        };
        let cwd: Option<String> = r.get(5)?;
        let place = Place {
            agent: "opencode",
            project: cwd.as_deref().map_or("?".into(), project_key),
            cwd,
            session: Some(r.get(0)?),
        };
        let at = std::time::UNIX_EPOCH + std::time::Duration::from_millis(r.get::<_, i64>(1)?.max(0) as u64);
        let ts = iso(at);
        let id = format!(
            "opencode:{}:{role}:{}",
            r.get::<_, i64>(4)?,
            part["callID"].as_str().unwrap_or_default()
        );
        if part["type"] == "tool" {
            let state = &part["state"];
            let name = part["tool"].as_str().unwrap_or_default();
            out.markers.extend(place.marker(name, &state["input"], Some(&ts)));
            let output = state["output"].as_str().or(state["error"].as_str()).unwrap_or_default();
            out.rows
                .extend(place.tool(cfg, &id, name, &state["input"].to_string(), output, Some(ts)));
        } else if part["type"] == "text" {
            let text = part["text"].as_str().unwrap_or_default().trim().to_owned();
            if !text.is_empty() {
                let hash = sha(&format!("{id}\n{text}"));
                let mut row = place.turn(role, Some(ts), text, hash);
                if part["synthetic"] == true {
                    row.kind = "injected";
                }
                out.rows.push(row);
            }
        }
    }
    Ok(out)
}

fn note(path: &Path, project: &str, agent: &'static str) -> Result<Parsed> {
    static FRONT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\A\u{feff}?---\r?\n(?s:.*?)\r?\n---\r?\n").expect("front matter"));
    let bytes = std::fs::read(path)?;
    if bytes.contains(&0) {
        return Ok(Parsed::default());
    }
    let raw = String::from_utf8_lossy(&bytes);
    let body = FRONT.replace(&raw, "").trim().to_owned();
    if body.is_empty() {
        return Ok(Parsed::default());
    }
    let title = path.file_stem().unwrap_or_default().to_string_lossy();
    let text = format!("{title}\n\n{body}");
    let ts = iso(std::fs::metadata(path)?.modified()?);
    let place = Place {
        agent,
        project: project.into(),
        cwd: None,
        session: None,
    };
    let hash = sha(&format!("note:{}\n{text}", slashed(path)));
    let mut row = place.turn("user", Some(ts), text, hash);
    (row.source, row.role, row.kind) = ("memory", None, "conversation");
    Ok(Parsed {
        rows: vec![row],
        markers: vec![],
        discarded: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn setup(name: &str) -> (PathBuf, Config) {
        let dir = std::env::temp_dir().join(format!("agentmemory-readers-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = json!({"tools": "all"});
        let cfg = Config::from_value(dir.clone(), &dir, raw.as_object().unwrap()).unwrap();
        (dir, cfg)
    }

    fn write(path: &Path, lines: &[Value]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            path,
            lines.iter().map(|l| format!("{l}\n")).collect::<String>() + "{half a li",
        )
        .unwrap();
    }

    #[test]
    fn claude_turns_tools_and_markers() {
        let (dir, cfg) = setup("claude");
        let path = dir.join("projects/H--app/s1.jsonl");
        let ev = |kind: &str, content: Value| json!({"type": kind, "sessionId": "s1", "uuid": kind, "timestamp": "2026-09-01T10:00:00.000Z", "cwd": "H:\\app", "message": {"content": content}});
        write(
            &path,
            &[
                ev("user", json!("Move us to GCP")),
                ev(
                    "assistant",
                    json!([{"type": "text", "text": "Done"}, {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
                {"type": "tool_use", "id": "t2", "name": "mcp__agentmemory__memory_private", "input": {"action": "start"}}]),
                ),
                ev(
                    "user",
                    json!([{"type": "tool_result", "tool_use_id": "t1", "content": "a.txt"}]),
                ),
                ev("user", json!("<command-name>/clear</command-name>")),
            ],
        );
        let got = claude(&path, &cfg).unwrap();
        let kinds: Vec<_> = got.rows.iter().map(|r| (r.role.unwrap(), r.kind)).collect();
        assert_eq!(
            kinds,
            [
                ("user", "conversation"),
                ("assistant", "conversation"),
                ("tool", "tool"),
                ("user", "injected")
            ]
        );
        assert_eq!(got.rows[0].project, "H--app");
        assert_eq!(got.rows[2].text, "Bash\n{\"command\":\"ls\"}\na.txt");
        assert_eq!(got.markers[0].action, "start");
        assert!(!by_hand(&json!({"entrypoint": "sdk-ts"})));
        assert!(by_hand(&json!({"entrypoint": "sdk-cli", "origin": {"kind": "human"}})));
        assert!(!by_hand(&json!({"entrypoint": "cli", "origin": {"kind": "peer"}})));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn codex_repeats_get_their_own_hash() {
        let (dir, cfg) = setup("codex");
        let path = dir.join("rollout-1.jsonl");
        let msg = |role: &str, text: &str| json!({"type": "response_item", "timestamp": "2026-09-01T10:00:00.000Z", "payload": {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}});
        write(
            &path,
            &[
                json!({"type": "session_meta", "payload": {"id": "c1", "cwd": "/home/me/app"}}),
                msg("user", "continue"),
                msg("developer", "rules"),
                msg("user", "continue"),
            ],
        );
        let rows = codex(&path, &cfg).unwrap().rows;
        assert_eq!(rows.len(), 2);
        assert_ne!(rows[0].hash, rows[1].hash);
        assert_eq!(
            (rows[0].project.as_str(), rows[0].session.as_deref()),
            ("-home-me-app", Some("c1"))
        );
        assert_eq!(rows[0].role, Some("user"));
        write(
            &path,
            &[
                json!({"type": "session_meta", "payload": {"id": "c2", "source": "exec"}}),
                msg("user", "continue"),
            ],
        );
        assert_eq!(codex(&path, &cfg).unwrap().rows[0].role, Some("agent-prompt"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

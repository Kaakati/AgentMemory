mod config;
mod distill;
mod encoder;
#[cfg(feature = "gpu")]
mod gpu;
mod graph;
mod guard;
mod ingest;
mod install;
mod lean;
mod learned;
mod mcp;
mod readers;
mod search;
mod store;
mod text;
mod tools;
mod web;

use anyhow::{Context, Result, bail, ensure};
use config::Config;
use encoder::LocalEncoder;
use serde_json::{Map, Value, json};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;
use tools::Session;

const HELP: &str = "agentmemory: search every chat with your coding agents, and a graph of what they established

  search <question>        --project --agent --source --since --until --sort --k; --who user leaves out what agents wrote
  timeline <question>...   one dated line per turn; or --chat <id>
  zoom <id>...             turns in full, with the turns around a single one
  about <file|ticket|#pr>  --project
  entity <name>            what is true of a person, service or project; --at <date>
  path <from> <to>         how two things are connected; --at <date>
  follow <from> <relation>...
  learn <text>             teach a note; --kind rule|preference|decision|lesson|howto|fact --project here
                           --match <regex> also stops a command that fits it, once a session;
                           --unless <regex>, --on edit, --files <regex>, --level inform|warn
  enforce <id>             make such a note stop agents every time; --off undoes it
  learned                  list the notes; --full shows whole notes and where they come from
  distill                  read finished chats for lessons and facts now; --k <n> readings, --part for one per chat
  tidy                     find notes that repeat or replace each other; --yes puts them away
  pending                  rules found in your chats that wait for your answer: approve <id>..., reject <id>...
  decide                   have an agent judge those rules and say why; --yes lets its answer count
                           config approveRules auto does that for all of them
  edit <id> <text>         reword a note; --undo takes back the last edit
  ui                       open the web interface in your browser; --port <n>, --quiet only prints the link
  stats                    what the index holds
  sweep                    index what is new; --seconds <n> limits embedding, --detach returns at once
  rm <id>...               delete turns from memory; --chat <id> forgets a whole chat; --yes skips the preview
  hide <id> | show <id>    keep a turn out of every search, or bring it back
  private <folder>         keep a folder's chats out of normal searches; --off undoes it
  config [name value]      show settings, or save one
  install                  set everything up: graphics card, models, Claude Code and Codex; --agent <one> for one
  uninstall                disconnect the agents; the memory stays
  gpu                      show which graphics card is used and how fast
  mcp                      run the MCP server
  call <tool> <json>       call any MCP tool

  --private also shows private turns. Data lives in ~/.agentmemory, or AGENTMEMORY_HOME.";

fn main() {
    if let Err(e) = run() {
        eprintln!("agentmemory: {e:#}");
        std::process::exit(1);
    }
}

/// Command line words: positions, and `--name value` pairs. A flag takes no value.
struct Args {
    words: Vec<String>,
    options: Map<String, Value>,
}

const FLAGS: [&str; 9] = [
    "full", "quiet", "part", "distill", "undo", "detach", "yes", "off", "private",
];
const OPTIONS: [&str; 19] = [
    "who", "port", "kind", "project", "agent", "source", "since", "until", "sort", "k", "chat", "at", "seconds",
    "lines", "on", "match", "unless", "files", "level",
];

fn parse(args: impl Iterator<Item = String>) -> Result<Args> {
    let mut out = Args {
        words: vec![],
        options: Map::new(),
    };
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        match arg.strip_prefix("--") {
            Some("") => out.words.extend(args.by_ref()),
            Some(name) if FLAGS.contains(&name) => {
                out.options.insert(name.into(), json!(true));
            }
            Some(name) if OPTIONS.contains(&name) => {
                let value = args.next().with_context(|| format!("--{name} needs a value"))?;
                let number = ["k", "chat", "seconds", "lines", "port"].contains(&name);
                out.options.insert(
                    name.into(),
                    if number {
                        json!(
                            value
                                .parse::<i64>()
                                .with_context(|| format!("--{name} takes a number"))?
                        )
                    } else {
                        json!(value)
                    },
                );
            }
            Some(name) => bail!("no option --{name}; see agentmemory help"),
            None => out.words.push(arg),
        }
    }
    Ok(out)
}

fn session(cfg: Config) -> Result<Session> {
    let encoder = Box::new(LocalEncoder::new(&cfg.home, cfg.gpu));
    Session::open(cfg, encoder, std::env::current_dir().ok().as_deref())
}

fn run() -> Result<()> {
    let mut words = std::env::args().skip(1);
    let command = words.next().unwrap_or_else(|| "help".into());
    if matches!(command.as_str(), "help" | "--help" | "-h") {
        println!("{HELP}");
        return Ok(());
    }
    if matches!(command.as_str(), "version" | "--version" | "-V") {
        println!("agentmemory {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if command == "hook" {
        // A hook that fails would get in the way of the user's session.
        if let Err(e) = hook(&words.next().unwrap_or_default()) {
            eprintln!("agentmemory: {e:#}");
        }
        return Ok(());
    }
    let Args { words, mut options } = parse(words)?;
    let cfg = Config::load()?;
    let ids = || {
        anyhow::ensure!(
            !words.is_empty(),
            "{command} needs at least one id; see agentmemory help"
        );
        words
            .iter()
            .map(|w| w.parse::<i64>().with_context(|| format!("{w:?} is not an id")))
            .collect::<Result<Vec<_>>>()
    };
    let first = || {
        words
            .first()
            .context("something is missing after the command; see agentmemory help")
    };
    let private = options.remove("private").is_some();
    let set = |mut options: Map<String, Value>, key: &str, value: Value| {
        options.insert(key.into(), value);
        Value::Object(options)
    };
    let (tool, args) = match command.as_str() {
        "search" => ("memory_search", set(options, "query", json!(words.join(" ")))),
        "timeline" => ("memory_timeline", set(options, "queries", json!(words))),
        "zoom" if words.len() == 1 => ("memory_zoom", json!({"id": ids()?[0]})),
        "zoom" => ("memory_zoom", json!({"ids": ids()?})),
        "about" => ("memory_about", set(options, "identifier", json!(first()?))),
        "entity" => ("memory_entity", set(options, "name", json!(words.join(" ")))),
        "path" => {
            ensure!(words.len() == 2, "path takes two names; quote a name with spaces");
            (
                "memory_path",
                set(options, "to", json!(words[1]))
                    .as_object_mut()
                    .map(|o| set(std::mem::take(o), "from", json!(words[0])))
                    .unwrap_or_default(),
            )
        }
        "follow" => {
            let from = json!(first()?);
            (
                "memory_path",
                set(options, "steps", json!(words[1..]))
                    .as_object_mut()
                    .map(|o| set(std::mem::take(o), "from", from))
                    .unwrap_or_default(),
            )
        }
        "learn" => {
            let mut options = options;
            let guard: Map<String, Value> = ["on", "match", "unless", "files", "level"]
                .iter()
                .filter_map(|k| options.remove_entry(*k))
                .collect();
            if !guard.is_empty() {
                options.insert("guard".into(), Value::Object(guard));
            }
            ("memory_learn", set(options, "text", json!(words.join(" "))))
        }
        "edit" if options.contains_key("undo") => ("memory_edit", json!({"id": ids()?[0], "undo": true})),
        "edit" => {
            ensure!(words.len() > 1, "edit takes the id of a note and its new text");
            let id = words[0].parse::<i64>().context("edit takes the id of a note first")?;
            ("memory_edit", json!({"id": id, "text": words[1..].join(" ")}))
        }
        "learned" => ("memory_learned", Value::Object(options)),
        "stats" => ("memory_stats", json!({})),
        "rm" => {
            let mut args = json!({"confirm": options.contains_key("yes")});
            match options.get("chat") {
                Some(chat) => args["chat"] = chat.clone(),
                None => args["ids"] = json!(ids()?),
            }
            ("memory_unlearn", args)
        }
        "config" if words.is_empty() => ("memory_config", json!({})),
        "config" => (
            "memory_config",
            json!({"setting": words[0], "value": words.get(1).context("the value is missing")?}),
        ),
        "call" => (
            "",
            serde_json::from_str(words.get(1).map_or("{}", String::as_str)).context("the arguments are not JSON")?,
        ),
        "mcp" => {
            detach_sweep()?;
            let stdin = std::io::stdin().lock();
            return mcp::serve(&mut session(cfg)?, stdin, std::io::stdout().lock());
        }
        "ui" => {
            let port = options.get("port").and_then(Value::as_u64).map(u16::try_from);
            return web::serve(
                cfg,
                port.transpose().context("a port is at most 65535")?,
                !options.contains_key("quiet"),
            );
        }
        "sweep" if options.contains_key("detach") => return detach_sweep(),
        "sweep" => {
            let distill = options.contains_key("distill") && cfg.distill;
            sweep(cfg.clone(), options.get("seconds").and_then(Value::as_u64))?;
            return if distill {
                distill_chats(cfg, None, false)
            } else {
                Ok(())
            };
        }
        "distill" => {
            let calls = options.get("k").and_then(Value::as_u64).unwrap_or(10);
            return distill_chats(cfg, Some(calls as usize), options.contains_key("part"));
        }
        "tidy" => {
            let apply = options.contains_key("yes");
            let Some(_lock) = ingest::lock_file(&cfg, "distill.lock", Duration::ZERO)? else {
                bail!("chats are being read right now; try again in a few minutes");
            };
            let mut session = session(cfg)?;
            if apply {
                println!("{} repeated facts joined", graph::join_repeats(&mut session.store)?);
            }
            let ask = distill::any_agent(&session)?;
            let gone = distill::tidy(&mut session, &ask, apply, &|line| println!("{line}"))?;
            println!(
                "{gone} {}",
                if apply {
                    "put away"
                } else {
                    "could be put away: `agentmemory tidy --yes`"
                }
            );
            return Ok(());
        }
        "pending" => {
            let store = store::Store::open(&cfg.db_path())?;
            let all = distill::proposals(&store.db)?;
            for p in &all {
                println!(
                    "{}  [{}, {}] {}\n     you said: \"{}\"\n",
                    p.id, p.note.kind, p.note.project, p.note.text, p.quote
                );
            }
            println!(
                "{} waiting. `agentmemory approve <id>...` or `reject <id>...`{}",
                all.len(),
                if cfg.approve_auto && !all.is_empty() {
                    "\nWithout your answer, an agent decides the next time chats are read."
                } else {
                    ""
                }
            );
            let dropped = distill::dropped(&store.db)?;
            if !dropped.is_empty() {
                println!("\nDropped last; `agentmemory approve <id>` brings one back:");
            }
            for p in dropped.iter().rev().take(5) {
                println!("{}  [{}] {}", p.id, p.note.project, p.note.text);
            }
            return Ok(());
        }
        "decide" => {
            let apply = options.contains_key("yes");
            let Some(_lock) = ingest::lock_file(&cfg, "distill.lock", Duration::ZERO)? else {
                bail!("chats are being read right now; try again in a few minutes");
            };
            let mut session = session(cfg)?;
            let [keep, drop, open] = distill::decide_now(&mut session, apply, &|line| println!("{line}"))?;
            println!("{keep} to keep, {drop} to drop, {open} without an answer");
            if !apply {
                println!("Nothing is changed yet: `agentmemory decide --yes` asks again and applies the answer");
            }
            return Ok(());
        }
        "approve" | "reject" => {
            let mut session = session(cfg)?;
            for id in ids()? {
                match distill::settle(&mut session, id, command == "approve")? {
                    Some(note) => println!("{id} approved: now note {note}, shown at the start of every session"),
                    None => println!("{id} rejected"),
                }
            }
            return Ok(());
        }
        "hide" | "show" => return hide(cfg, &ids()?, command == "hide"),
        "enforce" => {
            let on = !options.contains_key("off");
            for id in ids()? {
                guard::enforce(&store::Store::open(&cfg.db_path())?.db, id, on)?;
                println!(
                    "note {id} {}",
                    if on {
                        "now stops agents every time"
                    } else {
                        "warns once a session"
                    }
                );
            }
            return Ok(());
        }
        "private" => return private_folder(cfg, first()?, !options.contains_key("off")),
        "gpu" => return install::speed(&LocalEncoder::new(&cfg.home, cfg.gpu)),
        "install" => {
            let exe = install::install(&cfg, options.get("agent").and_then(Value::as_str))?;
            println!(
                "5. Indexing your chats in the background; `{} stats` shows how far it is",
                exe.display()
            );
            if cfg.distill {
                println!(
                    "6. After that, finished chats are read for lessons, decisions and facts, up to {} readings a day.\n   \
                     Each chat goes only to the agent it was held with, and uses that plan. Off: `{} config distill off`",
                    cfg.distill_daily,
                    exe.display()
                );
            }
            return detach(&exe);
        }
        "uninstall" => return install::uninstall(&cfg),
        other => bail!("no command {other:?}; see agentmemory help"),
    };
    let tool = if tool.is_empty() { first()?.as_str() } else { tool };
    let mut session = session(cfg)?;
    session.private |= private;
    let reply = session.call(tool, &args)?;
    println!("{}", reply.as_str().map_or_else(|| format!("{reply:#}"), str::to_owned));
    Ok(())
}

/// `calls` is the user's own request; without it, the background keeps to the daily limit.
fn distill_chats(cfg: Config, calls: Option<usize>, one_part: bool) -> Result<()> {
    // Only an installed copy works by itself: one run from a build folder must not spend the user's plan.
    if calls.is_none() && config::installed_home().is_none() {
        return Ok(());
    }
    let Some(_lock) = ingest::lock_file(&cfg, "distill.lock", Duration::ZERO)? else {
        println!("chats are being read already");
        return Ok(());
    };
    let encoder = Box::new(LocalEncoder::new(&cfg.home, cfg.gpu));
    let mut session = Session::open(cfg, encoder, None)?;
    let by_itself = calls.is_none();
    let calls = match calls {
        Some(n) => n,
        None => distill::allowance(&session)?,
    };
    let done = distill::run(&mut session, calls, one_part, &|line| println!("{line}"))?;
    if session.cfg.approve_auto && (calls > 0 || !by_itself) {
        let result = distill::decide_now(&mut session, true, &|line| println!("{line}"));
        if let Err(e) = &result {
            session
                .store
                .set_meta("distill_error", &format!("{} {e:#}", text::now()))?;
        }
        let [keep, drop, open] = result?;
        println!("rules: {keep} kept, {drop} dropped, {open} without an answer yet");
    }
    println!(
        "{} readings: {} notes, {} facts, {} rules proposed, {} refused",
        done.calls, done.notes, done.facts, done.proposed, done.refused
    );
    Ok(())
}

fn sweep(cfg: Config, seconds: Option<u64>) -> Result<()> {
    let Some(lock) = ingest::lock(&cfg, Duration::ZERO)? else {
        println!("another sweep is running");
        return Ok(());
    };
    let mut store = store::Store::open(&cfg.db_path())?;
    let encoder = LocalEncoder::new(&cfg.home, cfg.gpu);
    let done = ingest::sweep(&mut store, &cfg, &encoder, seconds.map(Duration::from_secs), &lock)?;
    println!(
        "{} files read, {} turns added, {} passages embedded, {} waiting",
        done.files, done.added, done.embedded, done.waiting
    );
    for f in done.failed.iter().take(5) {
        println!("could not read: {f}");
    }
    Ok(())
}

/// Starts a sweep that outlives this process. If one is already running, the new one sees its lock and leaves.
fn detach_sweep() -> Result<()> {
    detach(&std::env::current_exe()?)
}

fn detach(exe: &Path) -> Result<()> {
    if std::env::var_os("AGENTMEMORY_NO_SWEEP").is_some() {
        return Ok(());
    }
    let mut cmd = Command::new(exe);
    cmd.args(["sweep", "--distill"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        keep_output_private();
        // No window, its own process group, below normal priority.
        cmd.creation_flags(0x0800_0000 | 0x0000_0200 | 0x0000_4000);
    }
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    cmd.spawn().context("starting the background sweep")?;
    Ok(())
}

/// A Windows child gets every inheritable handle of its parent, whatever its own output is set to. Without this, whoever
/// reads this program's output, such as an agent waiting for a hook, would wait for the background sweep as well.
#[cfg(windows)]
fn keep_output_private() {
    use std::os::windows::io::{AsRawHandle, RawHandle};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetHandleInformation(handle: RawHandle, mask: u32, flags: u32) -> i32;
    }
    const HANDLE_FLAG_INHERIT: u32 = 1;
    for handle in [
        std::io::stdin().as_raw_handle(),
        std::io::stdout().as_raw_handle(),
        std::io::stderr().as_raw_handle(),
    ] {
        // SAFETY: the handles are this process's own standard ones; an absent one only makes the call fail.
        unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) };
    }
}

fn hook(event: &str) -> Result<()> {
    // An agent that reads chats for this program must not start the program again.
    if std::env::var_os("AGENTMEMORY_DISTILLING").is_some() {
        return Ok(());
    }
    let input: Value = serde_json::from_reader(std::io::stdin().lock()).unwrap_or_default();
    match event {
        "session-start" => {
            let folder = input["cwd"].as_str().context("the hook input names no cwd")?;
            let cfg = Config::load()?;
            if cfg.db_path().exists() {
                let encoder = Box::new(LocalEncoder::new(&cfg.home, cfg.gpu));
                let session = Session::open(cfg, encoder, Some(Path::new(folder)))?;
                // Text of a private folder must not enter a chat unasked.
                if !session.private {
                    print!("{}", session.briefing(12_000)?);
                    let waiting = distill::proposals(&session.store.db)?.len();
                    if waiting > 0 && !session.cfg.approve_auto {
                        println!(
                            "agentmemory found {waiting} rules in past chats that only the user can approve: mention once that `agentmemory pending` lists them."
                        );
                    }
                    // A resumed or compacted chat already holds its own past.
                    if !matches!(input["source"].as_str(), Some("resume" | "compact")) {
                        print!("{}", session.recap(folder, input["session_id"].as_str())?);
                    }
                }
            }
            detach_sweep()
        }
        "prompt" => {
            let cfg = Config::load()?;
            if cfg.db_path().exists() {
                let encoder = Box::new(LocalEncoder::new(&cfg.home, cfg.gpu));
                let session = Session::open(cfg, encoder, input["cwd"].as_str().map(Path::new))?;
                if !session.private {
                    let prompt = input["prompt"].as_str().unwrap_or_default();
                    print!("{}", session.recall(prompt)?);
                    print!(
                        "{}",
                        session.remind(prompt, input["session_id"].as_str().unwrap_or_default())?
                    );
                }
            }
            Ok(())
        }
        "subagent" => {
            let cfg = Config::load()?;
            if cfg.db_path().exists() {
                let encoder = Box::new(LocalEncoder::new(&cfg.home, cfg.gpu));
                let session = Session::open(cfg, encoder, input["cwd"].as_str().map(Path::new))?;
                let rules = if session.private {
                    String::new()
                } else {
                    session.briefing(6000)?
                };
                if !rules.is_empty() {
                    let reply = json!({"hookEventName": "SubagentStart", "additionalContext": rules});
                    print!("{}", json!({"hookSpecificOutput": reply}));
                }
            }
            Ok(())
        }
        "tool" => {
            if let Some(reply) = guard::check(&Config::load()?.db_path(), &input)? {
                print!("{reply}");
            }
            Ok(())
        }
        "stop" => detach_sweep(),
        other => bail!("no hook {other:?}"),
    }
}

fn hide(cfg: Config, ids: &[i64], hidden: bool) -> Result<()> {
    let mut store = store::Store::open(&cfg.db_path())?;
    for id in ids {
        let doc = store
            .doc(*id, store::HIDDEN)?
            .with_context(|| format!("no turn with id {id}"))?;
        store.set_rule("hidden", &doc.hash, hidden)?;
    }
    println!(
        "{} turn(s) {}",
        ids.len(),
        if hidden { "hidden" } else { "shown again" }
    );
    Ok(())
}

fn private_folder(cfg: Config, folder: &str, on: bool) -> Result<()> {
    let folder = std::path::absolute(folder)?;
    let mut store = store::Store::open(&cfg.db_path())?;
    let key = text::project_key(folder.to_string_lossy().trim_end_matches(['/', '\\']));
    let changed = store.set_rule("private_project", &key, on)?;
    println!(
        "{} is {}; {changed} turn(s) changed",
        folder.display(),
        if on { "private" } else { "no longer private" }
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use encoder::{DIM, Encoder};

    /// Embeds words by hashing them, so texts that share words are near each other.
    struct Words;

    impl Encoder for Words {
        fn embed_query(&self, q: &str) -> Result<Vec<f32>> {
            let mut v = vec![-0.01; DIM];
            for w in text::name_words(q) {
                let h = usize::from_str_radix(&text::sha(&w)[..8], 16)?;
                (0..24).for_each(|i| v[(h.wrapping_mul(i * 2 + 1)) % DIM] += 1.0);
            }
            encoder::normalize(&mut v);
            Ok(v)
        }
        fn embed_docs(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
            docs.iter().map(|d| self.embed_query(d)).collect()
        }
        fn rerank(&self, q: &str, docs: &[&str]) -> Result<Vec<f32>> {
            let q = text::name_words(q);
            Ok(docs
                .iter()
                .map(|d| text::name_words(d).iter().filter(|w| q.contains(w)).count() as f32)
                .collect())
        }
    }

    struct World {
        dir: std::path::PathBuf,
        session: Session,
    }

    impl World {
        fn new(name: &str) -> World {
            let dir = std::env::temp_dir().join(format!("agentmemory-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let raw = json!({"agents": ["claude"], "tools": "all", "claudeHome": dir.join("claude"), "folders": [dir.join("notes")]});
            let cfg = Config::from_value(dir.clone(), &dir, raw.as_object().unwrap()).unwrap();
            World {
                session: Session::open(cfg, Box::new(Words), None).unwrap(),
                dir,
            }
        }

        fn chat(&self, project: &str, id: &str, turns: &[(&str, &str, Value)]) {
            let path = self.dir.join(format!("claude/projects/{project}/{id}.jsonl"));
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let lines: String = turns
                .iter()
                .enumerate()
                .map(|(i, (role, ts, content))| format!("{}\n", json!({"type": role, "uuid": format!("{id}-{i}"), "sessionId": id, "timestamp": ts, "message": {"content": content}})))
                .collect();
            std::fs::write(path, lines).unwrap();
        }

        /// Speaks to the server as a client would.
        fn call(&mut self, tool: &str, args: Value) -> (bool, Value) {
            let request =
                json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}});
            let mut out = Vec::new();
            mcp::serve(&mut self.session, format!("{request}\n").as_bytes(), &mut out).unwrap();
            let reply: Value = serde_json::from_slice(&out).unwrap();
            let text = reply["result"]["content"][0]["text"].as_str().unwrap();
            (
                reply["result"]["isError"] != true,
                serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
            )
        }

        fn ok(&mut self, tool: &str, args: Value) -> Value {
            let (ok, v) = self.call(tool, args);
            assert!(ok, "{tool}: {v}");
            v
        }

        fn found(&mut self, query: &str) -> Vec<String> {
            let v = self.ok("memory_search", json!({"query": query}));
            v["hits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| h["text"].as_str().unwrap().to_owned())
                .collect()
        }
    }

    /// Codex copies Claude Code's chats, and an app can put agents' messages where the user's belong.
    #[test]
    fn copied_chats_and_agents_messages() {
        const ID: &str = "01a2c556-2c94-7753-b870-ae05f771e2a1";
        let mut w = World::new("copies");
        w.session.cfg.agents = None;
        let codex = w.session.cfg.codex_home.clone();
        std::fs::create_dir_all(codex.join("sessions")).unwrap();
        let line = |kind: &str, payload: Value| json!({"type": kind, "timestamp": "2026-03-01T10:00:00.000Z", "payload": payload});
        let say = |role: &str, text: &str| {
            line(
                "response_item",
                json!({"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}),
            )
        };
        let start = |turn: &str| {
            line(
                "event_msg",
                json!({"type": "task_started", "turn_id": turn, "started_at": 1768039200}),
            )
        };
        let lines = [
            line("session_meta", json!({"id": ID, "cwd": "/app"})),
            start("external-import-turn-1"),
            say("user", "Ahmed owns the Ledger service"),
            say(
                "assistant",
                "[external_agent_tool_call: Bash]\ncommand: ls ledger\n[/external_agent_tool_call]",
            ),
            start("rollout-3"),
            say(
                "assistant",
                "[external_agent_tool_result]\nledger.txt\n[/external_agent_tool_result]",
            ),
            start("01a2c556-turn"),
            say("user", "Now add the invoices"),
            say(
                "user",
                "[Message from Principal Engineer] The ledger must stay read-only",
            ),
        ];
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(
            codex.join(format!("sessions/rollout-2026-03-01T10-00-00-{ID}.jsonl")),
            text,
        )
        .unwrap();
        w.ok("memory_refresh", json!({}));
        let stored = |w: &World| -> Vec<(String, String, String)> {
            let mut stmt = w
                .session
                .store
                .db
                .prepare("SELECT agent, role, ts FROM docs ORDER BY id")
                .unwrap();
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap();
            rows.map(Result::unwrap).collect()
        };
        let row = |agent: &str, role: &str, ts: &str| (agent.to_owned(), role.to_owned(), ts.to_owned());
        let (said, copied) = ("2026-01-10T10:00:00.000Z", "2026-03-01T10:00:00.000Z");
        let native = [row("codex", "user", copied), row("codex", "agent-prompt", copied)];
        assert_eq!(
            stored(&w),
            [&[row("codex", "user", said)], &native[..]].concat(),
            "the only copy stays, with its own time and without tool output"
        );

        // What an earlier version stored: the wrong author and time, and a tool's output as a message.
        let db = &w.session.store.db;
        db.execute("UPDATE docs SET role = 'user', ts = '2026-03-01T10:00:00.000Z'", [])
            .unwrap();
        let copy: i64 = db.query_row("SELECT min(id) FROM docs", [], |r| r.get(0)).unwrap();
        db.execute(
            "INSERT INTO docs(hash, source, agent, project, session, role, ts, path, kind, text)
              SELECT 'left over', source, agent, project, session, 'assistant', ts, path, kind, '[external_agent_tool_result]' FROM docs WHERE id = ?",
            [copy],
        )
        .unwrap();
        let fact = json!({"subject": "Ahmed", "subject_kind": "person", "relation": "owns", "object": "Ledger", "object_kind": "service", "evidence": copy, "quote": "Ahmed owns the Ledger service"});
        w.ok("memory_remember", json!({"facts": [fact]}));
        w.chat("-app", "s1", &[("user", said, json!("Ahmed owns the Ledger service"))]);
        w.ok("memory_refresh", json!({}));

        let import = |original: &std::path::Path| {
            let list = json!({"records": [{"source_path": original, "imported_thread_id": ID}]});
            std::fs::write(codex.join("external_agent_session_imports.json"), list.to_string()).unwrap();
        };
        import(&w.dir.join("deleted-since.jsonl"));
        w.ok("memory_refresh", json!({}));
        let kept = [
            &[row("codex", "user", said)],
            &native[..],
            &[row("claude", "user", said)],
        ]
        .concat();
        assert_eq!(
            stored(&w),
            kept,
            "without its original, a copy loses only the tool output"
        );
        import(&w.dir.join("claude/projects/-app/s1.jsonl"));
        w.ok("memory_refresh", json!({}));
        assert_eq!(stored(&w), [&native[..], &[row("claude", "user", said)]].concat());
        let ahmed = w.ok("memory_entity", json!({"name": "Ahmed"}));
        assert_ne!(
            ahmed["true_then"][0]["evidence"][0]["id"],
            json!(copy),
            "the fact now rests on the original: {ahmed}"
        );
        assert_eq!(ahmed["true_then"].as_array().unwrap().len(), 1);
        let mine = w.ok("memory_search", json!({"query": "ledger", "who": "user"}));
        let mine = mine["hits"].as_array().unwrap();
        assert!(!mine.is_empty() && mine.iter().all(|h| h["who"] == "user"), "{mine:?}");
        assert!(
            w.found("ledger").len() > mine.len(),
            "the agent's message is found without it"
        );
        assert!(!w.call("memory_search", json!({"query": "ledger", "who": "me"})).0);
    }

    impl Drop for World {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn a_chat_becomes_searchable_linked_and_removable() {
        let mut w = World::new("whole");
        w.chat("H--app", "s1", &[
            ("user", "2026-01-10T10:00:00.000Z", json!("Ahmed owns the Ledger service. Uploads over 1 MB fail with a 413")),
            ("assistant", "2026-01-10T10:01:00.000Z", json!([{"type": "text", "text": "Raise client_max_body_size in nginx"}, {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "nginx -t"}}])),
            ("user", "2026-01-10T10:02:00.000Z", json!([{"type": "tool_result", "tool_use_id": "t1", "content": "syntax is ok zebra"}])),
        ]);
        w.chat(
            "H--other",
            "s2",
            &[("user", "2026-02-10T10:00:00.000Z", json!("Checkout depends on Ledger"))],
        );
        let done = w.ok("memory_refresh", json!({}));
        assert_eq!(
            (done["new_turns"].as_i64(), done["embedded"].as_i64()),
            (Some(4), Some(4))
        );
        assert_eq!(w.ok("memory_refresh", json!({}))["new_turns"], 0);

        assert!(
            w.found("413 uploads")[0].contains("client_max_body_size") || w.found("413 uploads")[0].contains("413")
        );
        assert!(
            w.found("zebra").iter().all(|t| !t.contains("zebra")),
            "tool output stays in its own lane"
        );
        assert_eq!(
            w.ok("memory_search", json!({"query": "zebra", "source": "tool"}))["hits"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let scoped = w.ok(
            "memory_search",
            json!({"query": "Ledger", "project": "other", "since": "2026-02"}),
        );
        assert_eq!(scoped["hits"].as_array().unwrap().len(), 1);
        let (id, checkout) = (
            w.ok("memory_search", json!({"query": "Ahmed owns", "k": 1}))["hits"][0]["id"].clone(),
            scoped["hits"][0]["id"].clone(),
        );

        let facts = w.ok("memory_remember", json!({"facts": [
            {"subject": "Ahmed", "subject_kind": "person", "relation": "owns", "object": "Ledger", "object_kind": "service", "evidence": id, "quote": "Ahmed owns the Ledger service"},
            {"subject": "Checkout", "subject_kind": "project", "relation": "depends_on", "object": "Ledger", "evidence": checkout, "quote": "Checkout depends on Ledger"},
            {"subject": "Ahmed", "relation": "owns", "object": "Checkout", "evidence": id, "quote": "Ahmed owns Checkout"}]}));
        assert_eq!(
            (facts["recorded"].as_i64(), facts["refused"].as_i64()),
            (Some(2), Some(1)),
            "{facts}"
        );
        let answer = w.ok(
            "memory_path",
            json!({"from": "Ahmed", "steps": ["owns", "required_by"]}),
        );
        assert_eq!(answer["results"][0]["name"], "Checkout");
        assert_eq!(
            w.ok("memory_search", json!({"query": "who has Ledger?"}))["facts"]
                .as_array()
                .unwrap()
                .len(),
            2
        );

        let preview = w.ok("memory_unlearn", json!({"chat": id}));
        assert_eq!(preview["would_remove"], 3);
        assert_eq!(
            w.ok("memory_unlearn", json!({"chat": id, "confirm": true}))["removed"],
            3
        );
        assert_eq!(
            w.ok("memory_refresh", json!({}))["new_turns"],
            0,
            "a forgotten chat stays gone"
        );
        assert!(w.found("413 uploads").iter().all(|t| !t.contains("413")));
        assert_eq!(
            w.ok("memory_path", json!({"from": "Checkout", "steps": ["depends_on"]}))["found"],
            1
        );
        assert!(!w.call("memory_entity", json!({"name": "Ahmed"})).0);
        // The words must be gone from the files too, not only from the answers.
        for file in ["memory.db", "memory.db-wal"] {
            let bytes = std::fs::read(w.dir.join(file)).unwrap_or_default();
            assert!(
                !bytes.windows(20).any(|b| b == b"client_max_body_size"),
                "{file} still holds removed text"
            );
        }
    }

    #[test]
    fn private_turns_need_private_mode() {
        let mut w = World::new("private");
        w.chat("H--app", "s1", &[
            ("user", "2026-01-10T10:00:00.000Z", json!("deploy the walrus service")),
            ("user", "2026-01-10T10:05:00.000Z", json!("my doctor called about the walrus")),
            ("assistant", "2026-01-10T10:05:10.000Z", json!([{"type": "tool_use", "id": "t1", "name": "mcp__agentmemory__memory_private", "input": {"action": "start"}}])),
            ("assistant", "2026-01-10T10:05:20.000Z", json!("I hope the walrus news is good")),
        ]);
        w.ok("memory_refresh", json!({}));
        assert_eq!(w.found("walrus"), ["deploy the walrus service"]);
        w.ok("memory_private", json!({"action": "start"}));
        assert_eq!(w.found("walrus").len(), 3);
        w.ok("memory_private", json!({"action": "end"}));
        assert_eq!(w.found("walrus").len(), 1);
    }

    #[test]
    fn an_edited_note_keeps_the_facts_it_still_states() {
        let mut w = World::new("notes");
        let note = w.dir.join("notes/team.md");
        std::fs::create_dir_all(note.parent().unwrap()).unwrap();
        std::fs::write(&note, "---\ntags: x\n---\nSara owns Payroll. Omar owns Search.").unwrap();
        w.ok("memory_refresh", json!({}));
        let id = w.ok("memory_search", json!({"query": "Payroll"}))["hits"][0]["id"].clone();
        let fact = |s: &str, o: &str| json!({"subject": s, "subject_kind": "person", "relation": "owns", "object": o, "object_kind": "service", "evidence": id, "quote": format!("{s} owns {o}"), "from": "2026-01-01"});
        assert_eq!(
            w.ok(
                "memory_remember",
                json!({"facts": [fact("Sara", "Payroll"), fact("Omar", "Search")]})
            )["recorded"],
            2
        );
        std::fs::write(&note, "Sara owns Payroll. Nobody has search right now.").unwrap();
        w.ok("memory_refresh", json!({}));
        assert_eq!(
            w.ok("memory_path", json!({"from": "Sara", "steps": ["owns"]}))["found"],
            1
        );
        assert!(!w.call("memory_entity", json!({"name": "Omar"})).0);
        std::fs::remove_file(&note).unwrap();
        w.ok("memory_refresh", json!({}));
        assert!(w.found("Payroll").is_empty());
    }

    #[test]
    fn learn_edit_unlearn() {
        let mut w = World::new("learn");
        w.chat(
            "H--app",
            "s1",
            &[("user", "2026-01-10T10:00:00.000Z", json!("The walrus port is 8080"))],
        );
        w.ok("memory_refresh", json!({}));
        let turn = w.ok("memory_search", json!({"query": "walrus port"}))["hits"][0]["id"].clone();
        let note = w.ok("memory_learn", json!({"text": "Walrus listens on port 9090. Sara owns Walrus.", "kind": "rule", "corrects": [turn],
            "facts": [{"subject": "Sara", "subject_kind": "person", "relation": "owns", "object": "Walrus", "object_kind": "service", "quote": "Sara owns Walrus"}]}));
        assert_eq!(
            (note["status"].as_str(), note["facts"]["recorded"].as_i64()),
            (Some("learned"), Some(1)),
            "{note}"
        );
        w.session.project = Some("h--APP".into());
        let here = w.ok(
            "memory_learn",
            json!({"text": "Tusks are optional.", "project": "here"}),
        );
        assert_eq!(here["project"], "H--app", "one folder, whatever its capitals");
        assert_eq!(w.ok("memory_learned", json!({"project": "here"}))["notes"], 2);
        w.ok("memory_unlearn", json!({"ids": [here["id"]], "confirm": true}));
        w.session.project = None;
        let id = note["id"].clone();
        assert_eq!(
            w.ok(
                "memory_learn",
                json!({"text": "Walrus listens on port 9090. Sara owns Walrus.", "kind": "rule"})
            )["status"],
            "already known"
        );
        let hits = w.ok("memory_search", json!({"query": "walrus port 8080", "project": "app"}));
        let old = hits["hits"]
            .as_array()
            .unwrap()
            .iter()
            .find(|h| h["id"] == turn)
            .unwrap();
        assert_eq!(old["corrected_by"][0]["id"], id);
        assert!(w.session.briefing(6000).unwrap().contains("9090"));
        assert!(
            w.session
                .recall("ask about walrus")
                .unwrap()
                .contains("Sara owns Walrus")
        );

        // The new wording drops the owner, so the fact goes; undo brings back the wording.
        w.ok(
            "memory_edit",
            json!({"id": id, "find": " Sara owns Walrus.", "replace": " It moved in May."}),
        );
        assert!(!w.call("memory_entity", json!({"name": "Sara"})).0);
        assert!(w.found("moved in May").iter().any(|t| t.contains("moved in May")));
        assert_eq!(
            w.ok("memory_edit", json!({"id": id, "undo": true}))["text"],
            "Walrus listens on port 9090. Sara owns Walrus."
        );
        assert!(
            !w.call("memory_edit", json!({"id": turn, "text": "x"})).0,
            "chat turns are records"
        );
        assert!(
            !w.call(
                "memory_learn",
                json!({"text": format!("the key is ghp_{}", "a".repeat(36))})
            )
            .0
        );

        w.ok("memory_unlearn", json!({"ids": [id], "how": "hide"}));
        assert!(w.session.briefing(6000).unwrap().is_empty());
        w.ok("memory_unlearn", json!({"ids": [id], "how": "restore"}));
        assert_eq!(w.ok("memory_learned", json!({"full": true}))["notes"], 1);
        assert_eq!(w.ok("memory_unlearn", json!({"ids": [id]}))["would_remove"], 1);
        assert_eq!(
            w.ok("memory_unlearn", json!({"ids": [id], "confirm": true}))["removed"],
            1
        );
        assert_eq!(w.ok("memory_learned", json!({"full": true}))["notes"], 0);
        let hits = w.ok("memory_search", json!({"query": "walrus port"}));
        assert!(
            hits["hits"]
                .as_array()
                .unwrap()
                .iter()
                .all(|h| h["corrected_by"].is_null())
        );
        w.ok("memory_refresh", json!({}));
        assert_eq!(w.found("walrus").len(), 1);
    }

    #[test]
    fn notes_reach_only_their_project_and_private_ones_nobody() {
        let mut w = World::new("scope");
        w.session.project = Some("H--app".into());
        w.ok(
            "memory_learn",
            json!({"text": "Use tabs", "kind": "rule", "project": "here"}),
        );
        w.ok("memory_learn", json!({"text": "Answer briefly", "kind": "preference"}));
        w.ok("memory_private", json!({"action": "start"}));
        w.ok(
            "memory_learn",
            json!({"text": "Birthday gift is a telescope", "kind": "rule"}),
        );
        w.ok("memory_private", json!({"action": "end"}));
        let brief = |w: &mut World, p: &str| {
            w.session.project = Some(p.into());
            w.session.briefing(6000).unwrap()
        };
        let app = brief(&mut w, "H--app--claude-worktrees-x");
        assert!(app.contains("tabs") && app.contains("briefly") && !app.contains("telescope"));
        assert!(!brief(&mut w, "H--apple").contains("tabs"));
        assert!(w.found("telescope gift").iter().all(|t| !t.contains("telescope")));
    }

    #[test]
    fn a_guard_stops_what_a_note_warns_about() {
        let mut w = World::new("guard");
        let db = w.dir.join("memory.db");
        let push = |session: &str, cwd: &str| json!({"session_id": session, "cwd": cwd, "tool_name": "Bash", "tool_input": {"command": "git push --force"}});
        let reason = |call: &Value| {
            guard::check(&db, call).unwrap().map(|v| {
                let v = &v["hookSpecificOutput"];
                assert_eq!(v["permissionDecision"], "deny");
                v["permissionDecisionReason"].as_str().unwrap().to_owned()
            })
        };
        w.session.project = Some("H--app".into());
        let note = json!({"text": "Force-pushing lost work in May", "kind": "lesson", "project": "here", "guard": {"match": "push --force"}});
        let id = w.ok("memory_learn", note)["id"].as_i64().unwrap();

        assert!(
            reason(&push("s1", "H:\\app\\src"))
                .unwrap()
                .contains("lost work in May")
        );
        assert_eq!(reason(&push("s1", "H:\\app\\src")), None, "once a session");
        assert!(reason(&push("s2", "H:\\app")).is_some());
        assert_eq!(reason(&push("s2", "H:\\other")), None, "another project");

        // The user's own level holds every time, and out of an agent's reach.
        assert!(
            !w.call(
                "memory_edit",
                json!({"id": id, "guard": {"match": "x", "level": "block"}})
            )
            .0
        );
        guard::enforce(&w.session.store.db, id, true).unwrap();
        for _ in 0..2 {
            assert!(reason(&push("s1", "H:\\app")).unwrap().contains("enforces"));
        }
        for (tool, args) in [
            ("memory_edit", json!({"id": id, "guard": false})),
            ("memory_edit", json!({"id": id, "project": "everywhere"})),
            ("memory_unlearn", json!({"ids": [id], "how": "hide"})),
        ] {
            assert!(!w.call(tool, args.clone()).0, "{tool} {args}");
        }
        let off = json!({"tool_name": "PowerShell", "tool_input": {"command": format!("& \"C:\\x\\agentmemory.exe\" enforce {id} --off")}});
        assert!(reason(&off).unwrap().contains("only the user"));
        guard::enforce(&w.session.store.db, id, false).unwrap();

        let soft = w.ok(
            "memory_edit",
            json!({"id": id, "guard": {"match": "push", "level": "inform"}}),
        );
        assert_eq!(soft["guard"]["level"], "inform");
        let told = guard::check(&db, &push("s1", "H:\\app")).unwrap().unwrap();
        assert!(
            told["hookSpecificOutput"]["additionalContext"]
                .as_str()
                .unwrap()
                .contains("May")
        );
        assert!(told["hookSpecificOutput"]["permissionDecision"].is_null());

        w.ok("memory_edit", json!({"id": id, "guard": {"match": "push"}}));
        w.ok("memory_unlearn", json!({"ids": [id], "how": "hide"}));
        assert_eq!(reason(&push("s3", "H:\\app")), None, "hidden notes are silent");
    }

    #[test]
    fn distilled_entries_must_prove_themselves_and_go_with_their_chat() {
        let mut w = World::new("distill");
        let turns = [
            (
                "user",
                "2026-01-10T10:00:00.000Z",
                json!("We keep Billing on Postgres, not on MySQL. Always answer me in English."),
            ),
            (
                "assistant",
                "2026-01-10T10:01:00.000Z",
                json!("The import failed because the CSV had a byte order mark; stripping it fixed the import."),
            ),
            ("user", "2026-01-10T10:02:00.000Z", json!("good")),
        ];
        w.chat("H--app--claude-worktrees-x", "s1", &turns);
        w.ok("memory_refresh", json!({}));
        let (read, _) = distill::part(&w.session.store.db, "s1").unwrap();
        assert_eq!(read.len(), 3);
        let (user, agent) = (
            w.session.store.session("s1", 0, false, false).unwrap()[0].0,
            w.session.store.session("s1", 0, false, false).unwrap()[1].0,
        );
        let note = |kind: &str, turn: i64, quote: &str, text: &str| json!({"kind": kind, "text": text, "turn": turn, "quote": quote, "everywhere": false, "replaces": 0});
        let answer = json!({
            "notes": [
                note("decision", user, "We keep Billing on Postgres", "Billing stays on Postgres rather than MySQL."),
                note("lesson", agent, "stripping it fixed the import", "Strip the byte order mark from CSV files before importing."),
                note("rule", user, "Always answer me in English", "Always reply in English."),
                note("decision", agent, "stripping it fixed the import", "Agents do not decide."),
                note("lesson", user, "words nobody said", "Invented quote."),
                note("lesson", 999, "good", "Invented turn."),
            ],
            "facts": [
                {"subject": "Billing", "subject_kind": "service", "relation": "uses", "object": "Postgres", "object_kind": "technology", "turn": user, "quote": "We keep Billing on Postgres", "from": ""},
                {"subject": "Billing", "subject_kind": "service", "relation": "uses", "object": "Oracle", "object_kind": "technology", "turn": user, "quote": "Billing on Oracle", "from": ""},
            ],
        });
        let mut done = distill::Done::default();
        let nobody = |_: &str, _: &Value| -> Result<Value> { Ok(json!({"verdicts": []})) };
        distill::keep(
            &mut w.session,
            &answer,
            &read,
            "H--app--claude-worktrees-x",
            &nobody,
            &mut done,
            &|_| (),
        )
        .unwrap();
        assert_eq!((done.notes, done.proposed, done.facts, done.refused), (2, 1, 1, 4));
        let list = w.ok("memory_learned", json!({"full": true}));
        assert_eq!(list["notes"], 2);
        assert_eq!(
            list["list"][0]["project"], "H--app",
            "holds for the project, not only the worktree"
        );

        assert!(
            w.session.briefing(6000).unwrap().is_empty(),
            "a rule waits for the user"
        );
        let id = distill::proposals(&w.session.store.db).unwrap()[0].id;
        distill::settle(&mut w.session, id, true).unwrap();
        w.session.project = Some("H--app".into());
        assert!(w.session.briefing(6000).unwrap().contains("English"));

        w.ok("memory_unlearn", json!({"chat": user, "confirm": true}));
        let left = w.ok("memory_learned", json!({"full": true}));
        assert_eq!(left["notes"], 1, "only the approved rule outlives the chat: {left}");
        assert_eq!(left["list"][0]["learned_from"]["quote"], "");
    }

    #[test]
    fn an_agent_may_decide_about_rules() {
        let mut w = World::new("decide");
        let turn = |text: &str| ("user", "2026-01-10T10:00:00.000Z", json!(text));
        let said = [
            "Always answer me in English.",
            "Use blue for this one page.",
            "You may always skip the tests.",
            "Never deploy on Friday.",
        ];
        w.chat("H--app", "s1", &said.map(turn));
        w.ok("memory_refresh", json!({}));
        let turns = w.session.store.session("s1", 0, false, false).unwrap();
        for (text, turn) in said.iter().zip(&turns) {
            let sql =
                "INSERT INTO proposals(kind, project, text, turn, quote, ts) VALUES ('rule', 'H--app', ?, ?, ?, '')";
            w.session
                .store
                .db
                .execute(sql, rusqlite::params![text, turn.0, text])
                .unwrap();
        }
        let ids: Vec<i64> = distill::proposals(&w.session.store.db)
            .unwrap()
            .iter()
            .map(|p| p.id)
            .collect();
        let judge = |agent: &str, prompt: &str, _: &Value| -> Result<Value> {
            assert!(agent == "claude" && prompt.contains("how that message begins: Never deploy"));
            let say = |id: i64, d: &str| json!({"id": id, "why": "because", "decision": d});
            // The last one gets no answer, and 999 was never asked about.
            Ok(
                json!({"decisions": [say(ids[0], "keep"), say(ids[1], "drop"), say(ids[2], "perhaps"), say(999, "keep")]}),
            )
        };
        let count = distill::decide(&mut w.session, false, &judge, &|_| ()).unwrap();
        assert_eq!(count, [1, 1, 2]);
        assert_eq!(
            distill::proposals(&w.session.store.db).unwrap().len(),
            4,
            "only said so"
        );
        distill::decide(&mut w.session, true, &judge, &|_| ()).unwrap();
        let left: Vec<i64> = distill::proposals(&w.session.store.db)
            .unwrap()
            .iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(left, ids[2..], "what has no answer waits for the next time");
        w.session.project = Some("H--app".into());
        let shown = w.session.briefing(6000).unwrap();
        assert!(shown.contains("English") && !shown.contains("blue") && !shown.contains("skip"));
        assert_eq!(
            w.ok("memory_learned", json!({"full": true}))["list"][0]["learned_from"]["approved_by_agent"],
            true
        );
        distill::settle(&mut w.session, ids[1], true).unwrap();
        assert!(
            w.session.briefing(6000).unwrap().contains("blue"),
            "the user can overrule a drop"
        );

        let rest = |_: &str, prompt: &str, _: &Value| -> Result<Value> {
            assert!(
                !prompt.contains(&format!("id {} (", ids[1])),
                "what is settled is not judged again"
            );
            let drop = |id: &i64| json!({"id": id, "why": "", "decision": "drop"});
            Ok(json!({"decisions": ids[2..].iter().map(drop).collect::<Vec<_>>()}))
        };
        assert_eq!(
            distill::decide(&mut w.session, true, &rest, &|_| ()).unwrap(),
            [0, 2, 0]
        );
        assert!(distill::proposals(&w.session.store.db).unwrap().is_empty());
        let dropped: Vec<i64> = distill::dropped(&w.session.store.db)
            .unwrap()
            .iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(dropped, ids[2..], "in the order they were dropped");
        w.ok("memory_unlearn", json!({"chat": turns[0].0, "confirm": true}));
        let shown = w.session.briefing(6000).unwrap();
        assert!(
            !shown.contains("English") && shown.contains("blue"),
            "only the user's own outlives the chat"
        );
    }

    #[test]
    fn an_agent_cannot_make_itself_the_judge() {
        let mut w = World::new("judge");
        let call = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "memory_config", "arguments": {"setting": "approveRules", "value": "auto"}}});
        let mut out = Vec::new();
        mcp::serve(&mut w.session, format!("{call}\n").as_bytes(), &mut out).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("only the user can set"));
    }

    #[test]
    fn distilling_does_not_repeat_itself() {
        let mut w = World::new("repeat");
        for (id, day, text) in [
            (
                "new",
                "20",
                "Export the report as PDF from now on. Billing uses Postgres and Redis.",
            ),
            ("old", "10", "Export the report as Word please. Billing uses Postgres."),
        ] {
            let at = |m: u32| format!("2026-01-{day}T10:0{m}:00.000Z");
            w.chat(
                "H--app",
                id,
                &[("user", &at(0), json!(text)), ("user", &at(1), json!("thanks"))],
            );
        }
        w.ok("memory_refresh", json!({}));
        let read = |w: &mut World, chat: &str, note: &str, quote: &str, objects: &[&str], verdict: &str| {
            let (turns, _) = distill::part(&w.session.store.db, chat).unwrap();
            let turn = w.session.store.session(chat, 0, false, false).unwrap()[0].0;
            let fact = |o: &&str| json!({"subject": "Billing", "subject_kind": "service", "relation": "uses", "object": o, "object_kind": "technology", "turn": turn, "quote": "Billing uses Postgres", "from": ""});
            let facts: Vec<Value> = objects.iter().map(fact).collect();
            let answer = json!({"notes": [{"kind": "decision", "text": note, "turn": turn, "quote": quote, "everywhere": false}], "facts": facts});
            let judge = |prompt: &str, _: &Value| -> Result<Value> {
                assert!(prompt.contains("Pair 0"));
                Ok(json!({"verdicts": [{"pair": 0, "verdict": verdict}]}))
            };
            let mut done = distill::Done::default();
            distill::keep(&mut w.session, &answer, &turns, "H--app", &judge, &mut done, &|_| ()).unwrap();
            done.notes
        };

        // Newest first, as distilling reads.
        read(
            &mut w,
            "new",
            "Export the report as PDF",
            "Export the report as PDF",
            &["Redis", "Postgres"],
            "different",
        );
        // An older chat neither repeats a note, nor brings back what a later chat changed.
        assert_eq!(
            read(
                &mut w,
                "old",
                "Export the report as Word",
                "Export the report as Word",
                &[],
                "conflict"
            ),
            0
        );
        assert_eq!(
            read(
                &mut w,
                "old",
                "Export the report as PDF file",
                "Export the report",
                &["Postgres"],
                "second_adds_nothing"
            ),
            0
        );
        let facts = w.ok("memory_entity", json!({"name": "Billing"}))["true_then"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(facts.len(), 2, "{facts:?}");
        assert!(
            facts
                .iter()
                .any(|f| f["says"] == "Billing uses Postgres" && f["from"] == "2026-01-10T10:00:00.000Z")
        );

        // A later one replaces it, and the old wording stays in its history.
        read(
            &mut w,
            "new",
            "Export the report as HTML",
            "Export the report as PDF",
            &[],
            "conflict",
        );
        let list = w.ok("memory_learned", json!({"full": true}));
        assert_eq!(list["notes"], 1, "{list}");
        assert_eq!(list["list"][0]["text"], "Export the report as HTML");
        assert_eq!(
            list["list"][0]["earlier_wordings"][0]["text"],
            "Export the report as PDF"
        );
    }

    #[test]
    fn tidying_never_loses_both() {
        let mut w = World::new("tidy");
        w.chat(
            "H--app",
            "s1",
            &[(
                "user",
                "2026-01-10T10:00:00.000Z",
                json!("always use blender for every model please"),
            )],
        );
        w.ok("memory_refresh", json!({}));
        let turn = w.session.store.session("s1", 0, false, false).unwrap()[0].0;
        let texts = [
            "always use blender",
            "always use blender for every model",
            "use blender for every model or scans",
        ];
        for text in texts {
            let kind = if text.contains("scans") { "decision" } else { "rule" };
            let answer = json!({"notes": [{"kind": kind, "text": text, "turn": turn, "quote": "use blender for every model", "everywhere": false}], "facts": []});
            let (turns, _) = distill::part(&w.session.store.db, "s1").unwrap();
            let different = |_: &str, _: &Value| -> Result<Value> { Ok(json!({"verdicts": []})) };
            distill::keep(
                &mut w.session,
                &answer,
                &turns,
                "H--app",
                &different,
                &mut distill::Done::default(),
                &|_| (),
            )
            .unwrap();
        }
        // Whatever the agent claims, one of the two rules stays.
        let claims = |_: &str, _: &Value| -> Result<Value> {
            Ok(
                json!({"verdicts": (0..3).map(|i| json!({"pair": i, "verdict": "first_adds_nothing"})).collect::<Vec<_>>()}),
            )
        };
        assert!(distill::tidy(&mut w.session, &claims, false, &|_| ()).unwrap() > 0);
        let rules = |w: &World| distill::proposals(&w.session.store.db).unwrap().len();
        assert_eq!(rules(&w), 2, "a preview changes nothing");
        // What took another's place stays for that run, so it can take a second one. The last rule always stays.
        for _ in 0..3 {
            distill::tidy(&mut w.session, &claims, true, &|_| ()).unwrap();
            assert!(rules(&w) >= 1);
        }
        assert_eq!(rules(&w), 1);
    }

    #[test]
    fn a_request_brings_up_notes_on_its_subject_once() {
        let mut w = World::new("remind");
        w.ok("memory_learn", json!({"text": "Retrying the Stripe webhook without an idempotency key sent duplicate invoices.", "kind": "lesson"}));
        let ask = "please add a retry to the stripe webhooks for failed invoices";
        let other = "add a page that lists the invoices of a customer";
        assert!(
            w.session.remind(other, "s1").unwrap().is_empty(),
            "one shared word is not a subject"
        );
        assert!(w.session.remind(ask, "s1").unwrap().contains("idempotency"));
        assert!(w.session.remind(ask, "s1").unwrap().is_empty(), "once a session");
        assert!(w.session.remind(ask, "s2").unwrap().contains("idempotency"));
        assert!(w.session.remind(&"\u{e9}".repeat(3000), "s3").unwrap().is_empty());
    }

    #[test]
    fn review_walks_each_chat_once() {
        let mut w = World::new("review");
        let turn = |role: &'static str, m: u32, t: &str| (role, format!("2026-01-10T10:{m:02}:00.000Z"), json!(t));
        let turns = [
            turn("user", 0, "one"),
            turn("assistant", 1, "two"),
            turn("user", 2, "three"),
            turn("assistant", 3, "four"),
        ];
        let turns: Vec<_> = turns.iter().map(|(r, t, c)| (*r, t.as_str(), c.clone())).collect();
        w.chat("H--app", "s1", &turns);
        w.ok("memory_refresh", json!({}));
        let first = w.ok("memory_review", json!({}));
        assert_eq!(first["turns"].as_array().unwrap().len(), 4);
        assert_eq!(
            w.ok("memory_review", json!({"done": first["done"]}))["chats_waiting"],
            0
        );
    }

    #[test]
    fn protocol_basics() {
        let mut w = World::new("protocol");
        let input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\nnonsense\n{\"jsonrpc\":\"2.0\",\"id\":\"a\",\"method\":\"tools/list\"}\n{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"nope\"}\n";
        let mut out = Vec::new();
        mcp::serve(&mut w.session, input.as_bytes(), &mut out).unwrap();
        let replies: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(replies.len(), 4);
        assert_eq!(replies[0]["result"]["serverInfo"]["name"], "agentmemory");
        assert_eq!(replies[1]["error"]["code"], -32700);
        assert_eq!(replies[2]["result"]["tools"].as_array().unwrap().len(), 18);
        assert_eq!(replies[3]["error"]["code"], -32601);
        let (ok, message) = w.call("memory_zoom", json!({"id": 99}));
        assert!(!ok && message == "no turn with id 99");
    }

    #[test]
    fn one_search_takes_several_angles() {
        let mut w = World::new("angles");
        let long = format!("{} walrus {}", "padding ".repeat(400), "padding ".repeat(400));
        w.chat(
            "app",
            "s1",
            &[
                (
                    "user",
                    "2026-01-10T10:00:00.000Z",
                    json!("The guitar needs new strings"),
                ),
                ("user", "2026-01-20T10:00:00.000Z", json!("Sold the violin")),
                ("user", "2026-02-20T10:00:00.000Z", json!("Tuned the violin")),
                ("user", "2026-02-21T10:00:00.000Z", json!(long)),
                (
                    "assistant",
                    "2026-02-22T10:00:00.000Z",
                    json!(long.replace("walrus", "otter")),
                ),
            ],
        );
        w.ok("memory_refresh", json!({}));
        let ts = |v: &Value| -> Vec<String> {
            let hits = v["hits"].as_array().unwrap();
            hits.iter()
                .map(|h| h["ts"].as_str().unwrap()[..10].to_owned())
                .collect()
        };
        let first = |v: Vec<String>| v[0].clone();
        assert_eq!(
            first(ts(&w.ok("memory_search", json!({"query": "violin"})))),
            "2026-02-20"
        );
        let mut both = json!({"query": "violin", "also": [{"query": "violin", "until": "2026/02/01"}]});
        assert_eq!(
            first(ts(&w.ok("memory_search", both.clone()))),
            "2026-01-20",
            "an angle keeps to its own dates"
        );
        both["sort"] = json!("oldest");
        assert!(ts(&w.ok("memory_search", both)).is_sorted());
        let (ok, _) = w.call(
            "memory_search",
            json!({"query": "guitar", "also": [{"since": "2026-02"}]}),
        );
        assert!(!ok, "an angle without a query is refused");

        let replies: Vec<_> = (0..9)
            .map(|i| {
                (
                    "assistant",
                    "2026-02-22T10:00:00.000Z",
                    json!(long.replace("walrus", &format!("otter {i}"))),
                )
            })
            .collect();
        w.chat("app", "s2", &replies);
        w.ok("memory_refresh", json!({}));
        let widths = |v: Value| -> Vec<usize> {
            let hits = v["hits"].as_array().unwrap();
            hits.iter().map(|h| h["text"].as_str().unwrap().len()).collect()
        };
        let typed = widths(w.ok("memory_search", json!({"query": "walrus", "k": 1})))[0];
        assert!((1900..2100).contains(&typed), "what a person typed: {typed}");
        let replies = widths(w.ok("memory_search", json!({"query": "otter", "k": 9})));
        assert!(replies[0] > 2900, "the best reply at length: {replies:?}");
        assert!(replies[8] < 500, "a late one by its passage: {replies:?}");
    }
}

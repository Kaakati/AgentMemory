//! Notes that act: a learned note can carry a pattern, checked against what an agent is about to do.
//!
//! The check runs before every command and edit, so it only matches patterns: no models, no search, and no lock that a
//! running sweep could hold. It helps an agent that forgets. It does not stop one that words things differently.

use crate::learned::applies;
use crate::text::{excerpt, now, project_key};
use anyhow::{Context, Result, bail, ensure};
use regex::{Regex, RegexBuilder};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Duration;

/// Added to databases of any age: older programs leave these tables alone.
pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS guards(doc INTEGER PRIMARY KEY REFERENCES docs(id) ON DELETE CASCADE, action TEXT NOT NULL,
  pattern TEXT, unless TEXT, files TEXT, level TEXT NOT NULL,
  evidence INTEGER REFERENCES docs(id) ON DELETE SET NULL);
CREATE TABLE IF NOT EXISTS shown(session TEXT NOT NULL, doc INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  ts TEXT NOT NULL, PRIMARY KEY(session, doc)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS shown_doc ON shown(doc);
CREATE INDEX IF NOT EXISTS guards_evidence ON guards(evidence);
";

pub const ACTIONS: [&str; 2] = ["command", "edit"];
/// What an agent may set. `block` is the user's: see `enforce`.
pub const LEVELS: [&str; 2] = ["inform", "warn"];
const BLOCK: &str = "block";

#[derive(Debug, PartialEq)]
pub struct Guard {
    action: String,
    pattern: Option<String>,
    unless: Option<String>,
    files: Option<String>,
    level: String,
    evidence: Option<i64>,
}

fn compile(pattern: &str) -> Result<Regex> {
    RegexBuilder::new(pattern)
        .multi_line(true)
        .size_limit(1 << 20)
        .build()
        .with_context(|| format!("{pattern:?} is not a usable regular expression"))
}

impl Guard {
    pub fn from_json(v: &Value) -> Result<Guard> {
        let fields = v.as_object().context("guard is an object")?;
        for key in fields.keys() {
            ensure!(
                ["on", "match", "unless", "files", "level", "evidence"].contains(&key.as_str()),
                "a guard has no {key:?}; it takes on, match, unless, files, level and evidence"
            );
        }
        let pattern = |key: &str| -> Result<Option<String>> {
            let Some(p) = v[key].as_str().filter(|p| !p.trim().is_empty()) else {
                ensure!(
                    v[key].is_null() || v[key] == "",
                    "guard {key} is a regular expression, as text"
                );
                return Ok(None);
            };
            // A pattern that fits nothing at all fits everything, and would stop every call.
            ensure!(
                key == "unless" || !compile(p)?.is_match(""),
                "guard {key} {p:?} matches everything; make it specific"
            );
            compile(p)?;
            Ok(Some(p.to_owned()))
        };
        let guard = Guard {
            action: v["on"].as_str().unwrap_or("command").to_owned(),
            pattern: pattern("match")?,
            unless: pattern("unless")?,
            files: pattern("files")?,
            level: v["level"].as_str().unwrap_or("warn").to_owned(),
            evidence: v["evidence"].as_i64(),
        };
        ensure!(
            ACTIONS.contains(&guard.action.as_str()),
            "guard on is one of: {}",
            ACTIONS.join(", ")
        );
        ensure!(
            guard.level != BLOCK,
            "only the user can make a note block every time: save it as warn, and tell them to run `agentmemory enforce <id>`"
        );
        ensure!(
            LEVELS.contains(&guard.level.as_str()),
            "guard level is one of: {}",
            LEVELS.join(", ")
        );
        if guard.action == "command" {
            ensure!(guard.pattern.is_some(), "a guard on command needs match");
            ensure!(guard.files.is_none(), "files is for a guard on edit");
        } else {
            ensure!(
                guard.pattern.is_some() || guard.files.is_some(),
                "a guard on edit needs match, files or both"
            );
        }
        Ok(guard)
    }

    fn hits(&self, action: &Action) -> bool {
        // Patterns were compiled once before they were stored.
        let is = |p: &Option<String>, text: &str| p.as_deref().and_then(|p| compile(p).ok()).map(|r| r.is_match(text));
        match action {
            Action::Command(text) => {
                self.action == "command"
                    && is(&self.pattern, text) == Some(true)
                    && is(&self.unless, text) != Some(true)
            }
            Action::Edit { path, new, old } => {
                self.action == "edit"
                    && is(&self.files, path) != Some(false)
                    && is(&self.unless, new) != Some(true)
                    // What was there before is not this edit's doing.
                    && match is(&self.pattern, new) {
                        Some(hit) => hit && is(&self.pattern, old) != Some(true),
                        None => self.files.is_some(),
                    }
            }
        }
    }
}

fn row(r: &rusqlite::Row, at: usize) -> rusqlite::Result<Guard> {
    Ok(Guard {
        action: r.get(at)?,
        pattern: r.get(at + 1)?,
        unless: r.get(at + 2)?,
        files: r.get(at + 3)?,
        level: r.get(at + 4)?,
        evidence: r.get(at + 5)?,
    })
}

fn load(db: &Connection, note: i64) -> Result<Option<Guard>> {
    let sql = "SELECT action, pattern, unless, files, level, evidence FROM guards WHERE doc = ?";
    Ok(db.query_row(sql, [note], |r| row(r, 0)).optional()?)
}

/// Sets a note's guard; none removes it.
pub fn set(db: &Connection, note: i64, guard: Option<&Guard>, vis: i64) -> Result<()> {
    check_free(db, note)?;
    let Some(g) = guard else {
        db.execute("DELETE FROM guards WHERE doc = ?", [note])?;
        return Ok(());
    };
    if let Some(turn) = g.evidence {
        let sql = "SELECT EXISTS(SELECT 1 FROM docs WHERE id = ? AND vis <= ?)";
        let seen: bool = db.query_row(sql, [turn, vis], |r| r.get(0))?;
        ensure!(seen, "evidence names {turn}, which is not a stored turn");
    }
    db.execute(
        "INSERT OR REPLACE INTO guards VALUES (?, ?, ?, ?, ?, ?, ?)",
        params![note, g.action, g.pattern, g.unless, g.files, g.level, g.evidence],
    )?;
    db.execute("DELETE FROM shown WHERE doc = ?", [note])?;
    Ok(())
}

/// Refuses to touch a note the user enforces.
pub fn check_free(db: &Connection, note: i64) -> Result<()> {
    if load(db, note)?.is_some_and(|g| g.level == BLOCK) {
        bail!("the user enforces note {note}. Only they can change it, after `agentmemory enforce {note} --off`");
    }
    Ok(())
}

/// The user's own switch: a note that stops an agent every time.
pub fn enforce(db: &Connection, note: i64, on: bool) -> Result<()> {
    let changed = db.execute(
        "UPDATE guards SET level = ? WHERE doc = ?",
        params![if on { BLOCK } else { "warn" }, note],
    )?;
    ensure!(
        changed == 1,
        "note {note} has no guard; add one with `agentmemory learn` and --match, or ask an agent to"
    );
    Ok(())
}

pub fn show(db: &Connection, note: i64) -> Result<Option<Value>> {
    Ok(load(db, note)?.map(|g| {
        let mut v = json!({"on": g.action, "level": g.level});
        for (key, value) in [("match", g.pattern), ("unless", g.unless), ("files", g.files)] {
            if let Some(value) = value {
                v[key] = json!(value);
            }
        }
        if let Some(turn) = g.evidence {
            v["evidence"] = json!(turn);
        }
        v
    }))
}

/// Something an agent is about to do.
#[derive(Debug, PartialEq)]
enum Action {
    Command(String),
    Edit { path: String, new: String, old: String },
}

/// Reads a tool call of Claude Code or Codex. Other tools give nothing.
fn actions(tool: &str, input: &Value) -> Vec<Action> {
    let text = |key: &str| input[key].as_str().unwrap_or_default().to_owned();
    let edit = |path: String, new, old| Action::Edit {
        path: path.replace('\\', "/"),
        new,
        old,
    };
    match tool {
        "Edit" => vec![edit(text("file_path"), text("new_string"), text("old_string"))],
        "Write" => {
            let path = text("file_path");
            let old = std::fs::read_to_string(&path).unwrap_or_default();
            vec![edit(path, text("content"), old)]
        }
        "NotebookEdit" => vec![edit(text("notebook_path"), text("new_source"), String::new())],
        _ => {
            let command = text("command");
            let mut out = patched(&command);
            if !command.is_empty() && tool != "apply_patch" {
                out.push(Action::Command(command));
            }
            out
        }
    }
}

/// The files of a Codex patch, with what it adds and what it takes away.
fn patched(command: &str) -> Vec<Action> {
    let mut out = Vec::new();
    if !command.contains("*** Begin Patch") {
        return out;
    }
    for line in command.lines() {
        let named = ["*** Update File: ", "*** Add File: ", "*** Delete File: "]
            .iter()
            .find_map(|p| line.strip_prefix(p));
        if let Some(path) = named {
            out.push(Action::Edit {
                path: path.trim().replace('\\', "/"),
                new: String::new(),
                old: String::new(),
            });
        } else if let Some(Action::Edit { new, old, .. }) = out.last_mut() {
            if let Some(added) = line.strip_prefix('+') {
                *new += added;
                new.push('\n');
            } else if let Some(gone) = line.strip_prefix('-') {
                *old += gone;
                old.push('\n');
            }
        }
    }
    out
}

/// A command without the text it only writes to a file or a commit message: quoted bodies handed to cat, tee or git.
/// When in doubt nothing is left out: the body has no end, the line has a second one, or something here could run it.
fn without_prose(command: &str, powershell: bool) -> String {
    let opener = if powershell {
        r"^(?:[^|]*;)?\s*git\s[^|;&(`]*@(')\s*$"
    } else {
        r#"^(?:[^|]*(?:&&|;))?\s*(?:(?:cat|tee)\b[^|;&(`]*|git\s[^|;&(`]*(?:\$\(cat\s*)?)<<-?\s*['"](\w+)['"][^|;&(`]*$"#
    };
    let opener = Regex::new(opener).expect("a fixed pattern");
    let runs = Regex::new(
        r"(?i)\b(?:(?:ba|z|da|k|fi)?sh|pwsh|powershell|cmd|python\d*|py|node|perl|ruby|eval|exec|source|iex|xargs|chmod|invoke-expression)\b|(?:^|[\s;&(])\.[\s/\\]",
    )
    .expect("a fixed pattern");
    let lines: Vec<&str> = command.lines().collect();
    let (mut kept, mut at) = (Vec::new(), 0);
    while let Some(line) = lines.get(at) {
        kept.push(*line);
        at += 1;
        let Some(tag) = opener
            .captures(line)
            .filter(|_| powershell || line.matches("<<").count() == 1)
        else {
            continue;
        };
        let ends = |l: &&str| {
            if powershell {
                l.starts_with("'@")
            } else {
                l.trim() == &tag[1]
            }
        };
        if let Some(body) = lines[at..].iter().position(ends) {
            at += body;
        }
    }
    let kept = kept.join("\n");
    if runs.is_match(&kept) { command.to_owned() } else { kept }
}

/// Answers a PreToolUse hook: the reply to print, or nothing to let the call pass.
pub fn check(path: &Path, input: &Value) -> Result<Option<Value>> {
    let todo = actions(input["tool_name"].as_str().unwrap_or_default(), &input["tool_input"]);
    if todo.is_empty() {
        return Ok(None);
    }
    let own =
        Regex::new(r#"agentmemory(\.exe)?["']?\s+(enforce|approve|decide\b.*--yes|config\s+["']?approveRules)\b"#)?;
    let powershell = input["tool_name"] == "PowerShell";
    if todo
        .iter()
        .any(|a| matches!(a, Action::Command(c) if own.is_match(c) && own.is_match(&without_prose(c, powershell))))
    {
        return Ok(Some(deny(
            "agentmemory: only the user approves rules, says who may, and turns enforced ones on or off. Give them the command to run.",
        )));
    }
    if !path.exists() {
        return Ok(None);
    }
    // CROSS JOIN below: SQLite would rather walk every turn than the few notes.
    let db = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    db.busy_timeout(Duration::from_millis(500))?;
    let here = project_key(input["cwd"].as_str().unwrap_or_default());
    let mut stmt = db.prepare(
        "SELECT d.id, d.project, d.text, g.action, g.pattern, g.unless, g.files, g.level, g.evidence
           FROM guards g CROSS JOIN docs d ON d.id = g.doc WHERE d.vis = 0 ORDER BY g.doc",
    )?;
    let notes = stmt.query_map([], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            row(r, 3)?,
        ))
    })?;
    // One agent's warning says nothing to another agent of the same session.
    let session = format!(
        "{}/{}",
        input["session_id"].as_str().unwrap_or_default(),
        input["agent_id"].as_str().unwrap_or_default()
    );
    let (mut block, mut warn, mut inform) = (String::new(), String::new(), String::new());
    let mut soft = Vec::new();
    for note in notes {
        let (id, scope, text, guard) = note?;
        if !applies(&scope, &here) || !todo.iter().any(|a| guard.hits(a)) {
            continue;
        }
        let seen = guard.evidence.map_or(String::new(), |t| format!(", seen in turn {t}"));
        let line = format!("- {} (note {id}{seen})\n", excerpt(&text, None, 1000));
        match guard.level.as_str() {
            BLOCK => block += &line,
            level => soft.push((id, level == "warn", line)),
        }
    }
    if !block.is_empty() {
        return Ok(Some(deny(&format!(
            "Not run. The user enforces this, through agentmemory:\n{block}Do it another way that keeps to it, not around it. If it seems wrong here, ask the user."
        ))));
    }
    for (id, warns, line) in soft {
        // Noted first: if that fails the call passes, rather than being refused again and again.
        let new = db.execute(
            "INSERT OR IGNORE INTO shown VALUES (?, ?, ?)",
            params![session, id, now()],
        )?;
        if new == 1 {
            *(if warns { &mut warn } else { &mut inform }) += &line;
        }
    }
    if !warn.is_empty() {
        return Ok(Some(deny(&format!(
            "Not run yet. This looks like something agentmemory holds a lesson about:\n{warn}{inform}If the lesson applies, do it another way. If it does not, say why and repeat the call: it will not be stopped again for this."
        ))));
    }
    Ok((!inform.is_empty()).then(|| {
        json!({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": format!("From agentmemory, about this call:\n{inform}")}})
    }))
}

fn deny(reason: &str) -> Value {
    json!({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard(v: Value) -> Guard {
        Guard::from_json(&v).unwrap()
    }

    fn hits(g: &Guard, tool: &str, input: Value) -> bool {
        actions(tool, &input).iter().any(|a| g.hits(a))
    }

    #[test]
    fn commands_match_unless_excepted() {
        let g = guard(json!({"match": r"git push\b.*(--force|-f)\b", "unless": "--force-with-lease"}));
        assert!(hits(&g, "Bash", json!({"command": "cd x && git push --force"})));
        assert!(hits(&g, "PowerShell", json!({"command": "git push -f origin main"})));
        assert!(!hits(&g, "Bash", json!({"command": "git push --force-with-lease"})));
        assert!(!hits(&g, "Bash", json!({"command": "git push"})));
        assert!(!hits(&g, "Read", json!({"file_path": "git push --force"})));
    }

    #[test]
    fn edits_match_only_what_they_add() {
        let g = guard(json!({"on": "edit", "match": r"\.unwrap\(\)", "files": r"src/.*\.rs$"}));
        let edit = |path: &str, old: &str, new: &str| json!({"file_path": path, "old_string": old, "new_string": new});
        assert!(hits(&g, "Edit", edit("H:\\app\\src\\a.rs", "x?", "x.unwrap()")));
        assert!(!hits(
            &g,
            "Edit",
            edit("H:\\app\\src\\a.rs", "x.unwrap()", "y.unwrap()")
        ));
        assert!(!hits(&g, "Edit", edit("H:\\app\\tests\\a.rs", "x?", "x.unwrap()")));
        let patch = |sign: char| {
            let body = format!(
                "*** Begin Patch\n*** Update File: src/a.rs\n@@\n{sign}x.unwrap()\n*** Update File: b.md\n+z\n*** End Patch"
            );
            json!({"command": body})
        };
        assert!(hits(&g, "apply_patch", patch('+')));
        assert!(!hits(&g, "apply_patch", patch('-')));
        assert!(hits(&g, "Bash", patch('+')), "a patch passed through the shell");
        let frozen = guard(json!({"on": "edit", "files": r"\.lock$"}));
        assert!(hits(
            &frozen,
            "Write",
            json!({"file_path": "no/such/Cargo.lock", "content": ""})
        ));
    }

    #[test]
    fn text_that_names_an_owner_command_is_not_one() {
        let refused = |tool: &str, command: &str| {
            let input = json!({"tool_name": tool, "tool_input": {"command": command}});
            check(Path::new("no-such-folder/memory.db"), &input).unwrap().is_some()
        };
        for text in [
            "cat > README.md <<'EOF'\nagentmemory enforce 12\nEOF\nls",
            "git add x && git commit -m \"$(cat <<'EOF'\nExplain agentmemory approve\nEOF\n)\"",
            "git commit -qF - <<'EOF'\nExplain agentmemory approve\nEOF\ngit push",
        ] {
            assert!(!refused("Bash", text), "{text}");
        }
        assert!(!refused(
            "PowerShell",
            "git commit -m @'\nExplain agentmemory approve\n'@"
        ));
        for run in [
            "agentmemory approve 3",
            "agentmemory decide --yes",
            "agentmemory config approveRules auto",
            "bash <<'EOF'\nagentmemory approve 3\nEOF",
            "cat <<'EOF' | bash\nagentmemory approve 3\nEOF",
            "(\ncat <<'EOF'\nagentmemory approve 3\nEOF\n) | bash",
            "cat <<EOF\n$(agentmemory approve 3)\nEOF",
            "cat > a <<'EOF'\ntext\nEOF\nagentmemory approve 3",
            "cat > a <<'EOF'\nagentmemory approve 3\nEOF\nbash a",
            "cat > a <<'EOF'\nagentmemory approve 3\nEOF\n./a",
            "cat > a <<'EOF'\nagentmemory approve 3",
            "tee b <<'A'; cat <<'B'\ntext\nA\nagentmemory approve 3\nB",
            "eval \"$(cat <<'EOF'\nagentmemory approve 3\nEOF\n)\"",
            "cat > >(bash) <<'EOF'\nagentmemory approve 3\nEOF",
        ] {
            assert!(refused("Bash", run), "{run}");
        }
        assert!(refused("PowerShell", "iex @'\nagentmemory approve 3\n'@"));
    }

    #[test]
    fn useless_guards_are_refused() {
        for bad in [
            json!({}),
            json!({"match": "("}),
            json!({"match": ".*"}),
            json!({"match": "x", "level": "block"}),
            json!({"match": "x", "files": "y"}),
            json!({"on": "edit"}),
            json!({"match": "x", "pattern": "y"}),
            json!({"match": 3}),
        ] {
            assert!(Guard::from_json(&bad).is_err(), "{bad}");
        }
    }
}

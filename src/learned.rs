//! What agents were taught directly, as opposed to what a chat happened to contain.
//!
//! A learned note is an ordinary searchable row, so search, facts, privacy and removal all apply to it. Unlike a chat
//! turn it can be edited, and every earlier wording is kept until the note is unlearned.

use crate::distill;
use crate::graph::{self, Matcher};
use crate::guard;
use crate::store::{Store, index_text, set_visibility};
use crate::text::{excerpt, now, redact, sha};
use anyhow::{Context, Result, bail, ensure};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use std::collections::HashMap;

pub const SCHEMA: &str = "
CREATE TABLE learned(doc INTEGER PRIMARY KEY REFERENCES docs(id) ON DELETE CASCADE, kind TEXT NOT NULL,
  always INTEGER NOT NULL, edited_at TEXT);
CREATE TABLE revisions(id INTEGER PRIMARY KEY AUTOINCREMENT, doc INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  text TEXT NOT NULL, kind TEXT NOT NULL, always INTEGER NOT NULL, project TEXT NOT NULL, replaced_at TEXT NOT NULL);
CREATE INDEX revisions_doc ON revisions(doc);
CREATE TABLE corrections(doc INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  note INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE, PRIMARY KEY(doc, note)) WITHOUT ROWID;
CREATE INDEX corrections_note ON corrections(note);
";

pub const AGENT: &str = "learned";
/// The project of a note that applies to all of them.
pub const EVERYWHERE: &str = "everywhere";
pub const KINDS: [&str; 6] = ["rule", "preference", "decision", "lesson", "howto", "fact"];
const MAX_CHARS: usize = 8000;

#[derive(Clone)]
pub struct Note {
    pub text: String,
    pub kind: String,
    /// Shown at the start of every session it applies to.
    pub always: bool,
    pub project: String,
}

impl Note {
    pub fn check(&self) -> Result<()> {
        ensure!(!self.text.is_empty(), "text is empty");
        ensure!(
            self.text.len() <= MAX_CHARS,
            "keep one note under {MAX_CHARS} characters; split it by topic"
        );
        ensure!(
            KINDS.contains(&self.kind.as_str()),
            "kind is one of: {}",
            KINDS.join(", ")
        );
        ensure!(
            redact(&self.text) == self.text,
            "the text holds a secret such as a key or token; learn where it is kept instead"
        );
        Ok(())
    }
}

fn load(db: &Connection, id: i64, vis: i64) -> Result<Note> {
    let sql = "SELECT d.text, l.kind, l.always, d.project FROM learned l CROSS JOIN docs d ON d.id = l.doc WHERE d.id = ? AND d.vis <= ?";
    db.query_row(sql, [id, vis], |r| Ok(Note { text: r.get(0)?, kind: r.get(1)?, always: r.get(2)?, project: r.get(3)? })).optional()?.with_context(|| {
        format!("{id} is not a learned note. Chat turns stay word for word: learn a note with corrects: [{id}] instead, or unlearn the turn")
    })
}

/// Stores a note and returns its id, or the id of the same note if it is already known.
pub fn learn(
    store: &mut Store,
    note: &Note,
    corrects: &[i64],
    private: bool,
    vis: i64,
    matcher: &Matcher,
) -> Result<(i64, bool)> {
    note.check()?;
    let tx = store
        .db
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let known: Option<i64> = tx
        .query_row(
            "SELECT id FROM docs WHERE agent = ? AND project = ? AND text = ? AND vis <= ?",
            params![AGENT, note.project, note.text, vis],
            |r| r.get(0),
        )
        .optional()?;
    let id = match known {
        Some(id) => id,
        None => {
            let ts = now();
            let hash = sha(&format!("learned:{ts}\n{}\n{}", note.project, note.text));
            tx.execute(
                "INSERT INTO docs(hash, source, agent, project, ts, path, kind, text) VALUES (?, 'memory', ?, ?, ?, 'learned', 'conversation', ?)",
                params![hash, AGENT, note.project, ts, note.text],
            )?;
            let id = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO learned VALUES (?, ?, ?, NULL)",
                params![id, note.kind, note.always],
            )?;
            index_text(&tx, id, &note.text, false)?;
            matcher.link(&tx, id, &note.project, &note.text, None)?;
            if private {
                tx.execute("INSERT OR IGNORE INTO rules VALUES ('private_turn', ?)", [&hash])?;
            }
            set_visibility(&tx, "id = ?", [id])?;
            id
        }
    };
    for turn in corrects {
        let seen: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM docs WHERE id = ? AND vis <= ? AND id <> ?)",
            [*turn, vis, id],
            |r| r.get(0),
        )?;
        ensure!(seen, "corrects names {turn}, which is not a stored turn");
        tx.execute("INSERT OR IGNORE INTO corrections VALUES (?, ?)", [*turn, id])?;
    }
    tx.commit()?;
    Ok((id, known.is_some()))
}

fn replace(db: &Connection, id: i64, note: &Note, matcher: &Matcher) -> Result<()> {
    // The hash stays: privacy rules hang on it.
    db.execute(
        "UPDATE docs SET text = ?, project = ? WHERE id = ?",
        params![note.text, note.project, id],
    )?;
    db.execute(
        "UPDATE learned SET kind = ?, always = ?, edited_at = ? WHERE doc = ?",
        params![note.kind, note.always, now(), id],
    )?;
    db.execute("DELETE FROM chunks WHERE doc = ?", [id])?;
    index_text(db, id, &note.text, false)?;
    // Facts live on only if the new wording still says them.
    db.execute("DELETE FROM mentions WHERE doc = ?", [id])?;
    graph::recheck_evidence(db, id, &note.text)?;
    matcher.link(db, id, &note.project, &note.text, None)?;
    graph::drop_unproven(db)?;
    set_visibility(db, "id = ?", [id])?;
    Ok(())
}

/// Changes a note; `change` gets the current one. The old wording goes to its history.
pub fn edit(
    store: &mut Store,
    id: i64,
    vis: i64,
    matcher: &Matcher,
    change: impl FnOnce(&mut Note) -> Result<()>,
) -> Result<()> {
    let tx = store
        .db
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let old = load(&tx, id, vis)?;
    guard::check_free(&tx, id)?;
    let mut new = old.clone();
    change(&mut new)?;
    new.check()?;
    tx.execute(
        "INSERT INTO revisions(doc, text, kind, always, project, replaced_at) VALUES (?, ?, ?, ?, ?, ?)",
        params![id, old.text, old.kind, old.always, old.project, now()],
    )?;
    replace(&tx, id, &new, matcher)?;
    tx.commit()?;
    Ok(())
}

/// Brings back the wording before the last edit.
pub fn undo(store: &mut Store, id: i64, vis: i64, matcher: &Matcher) -> Result<()> {
    let tx = store
        .db
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    load(&tx, id, vis)?;
    guard::check_free(&tx, id)?;
    let last = tx
        .query_row(
            "SELECT id, text, kind, always, project FROM revisions WHERE doc = ? ORDER BY id DESC LIMIT 1",
            [id],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    Note {
                        text: r.get(1)?,
                        kind: r.get(2)?,
                        always: r.get(3)?,
                        project: r.get(4)?,
                    },
                ))
            },
        )
        .optional()?;
    let Some((revision, note)) = last else {
        bail!("note {id} was never edited")
    };
    replace(&tx, id, &note, matcher)?;
    tx.execute("DELETE FROM revisions WHERE id = ?", [revision])?;
    tx.commit()?;
    Ok(())
}

pub fn show(store: &Store, id: i64, vis: i64) -> Result<Value> {
    let n = load(&store.db, id, vis)?;
    let mut stmt = store
        .db
        .prepare_cached("SELECT text, replaced_at FROM revisions WHERE doc = ? ORDER BY id DESC LIMIT 5")?;
    let history: Vec<Value> = stmt
        .query_map([id], |r| {
            Ok(json!({"text": excerpt(&r.get::<_, String>(0)?, None, 300), "until": r.get::<_, String>(1)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut v = json!({"id": id, "kind": n.kind, "project": n.project, "every_session": n.always, "text": n.text});
    if let Some(guard) = guard::show(&store.db, id)? {
        v["guard"] = guard;
    }
    if let Some(origin) = distill::origin(&store.db, id)? {
        v["learned_from"] = origin;
    }
    if !history.is_empty() {
        v["earlier_wordings"] = json!(history);
    }
    Ok(v)
}

/// Ids of learned notes, newest first; `projects` empty means all.
pub fn list(store: &Store, projects: &[String], kind: Option<&str>, vis: i64) -> Result<Vec<i64>> {
    let mut stmt = store.db.prepare(
        "SELECT d.id, d.project FROM learned l CROSS JOIN docs d ON d.id = l.doc WHERE d.vis <= ?1 AND (?2 IS NULL OR l.kind = ?2)
          ORDER BY ifnull(l.edited_at, d.ts) DESC, d.id DESC",
    )?;
    let rows: Vec<(i64, String)> = stmt
        .query_map(params![vis, kind], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(rows
        .into_iter()
        .filter(|(_, p)| projects.is_empty() || projects.contains(p))
        .map(|(id, _)| id)
        .collect())
}

/// Notes that say a turn is wrong or out of date.
pub fn corrections(store: &Store, doc: i64, vis: i64) -> Result<Vec<Value>> {
    let mut stmt = store.db.prepare_cached("SELECT d.id, d.text FROM corrections c JOIN docs d ON d.id = c.note WHERE c.doc = ? AND d.vis <= ? ORDER BY d.id")?;
    let rows = stmt.query_map([doc, vis], |r| {
        Ok(json!({"id": r.get::<_, i64>(0)?, "text": excerpt(&r.get::<_, String>(1)?, None, 400)}))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Whether a note kept for `scope` counts in the project `here`, or in a folder below it.
pub fn applies(scope: &str, here: &str) -> bool {
    let (scope, here) = (scope.to_lowercase(), here.to_lowercase());
    scope == EVERYWHERE || here == scope || here.starts_with(&format!("{scope}-"))
}

/// Words that say nothing about a request's subject.
const FILLER: &str = " about add all also and any are back been before but can check code could create did does done \
    each find fix for from get give going had has have here how into its just know let like look make more need new not \
    now off one only our out over please really run see should show some still sure take than that the them then there \
    these they thing this use using want was way were what when where which who why will with without work would yes you your ";
/// How much of a request must point at a note. Set on 1,500 real prompts, of which it interrupts about 1 in 500, while
/// all of 30 requests written to touch a note still bring it up.
const ENOUGH: f64 = 3.5;

/// Notes that share their subject with a request, best first. By words alone: a hook has no time to load a model.
/// Notes shown at every start are left out, and each comes up once a session.
pub fn related(
    store: &Store,
    project: Option<&str>,
    request: &str,
    session: &str,
    max: usize,
) -> Result<Vec<(i64, String)>> {
    let db = &store.db;
    let mut stmt = db.prepare(
        "SELECT d.id, d.project, l.kind || iif(t.by_user = 0, ', an agent''s finding', ''), d.text
           FROM learned l CROSS JOIN docs d ON d.id = l.doc LEFT JOIN distilled t ON t.doc = d.id
          WHERE NOT l.always AND d.vis = 0 AND NOT EXISTS(SELECT 1 FROM shown s WHERE s.session = ? AND s.doc = d.id)",
    )?;
    let key = format!("prompt:{session}");
    let rows = stmt.query_map([&key], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, String>(3)?,
        ))
    })?;
    let mut notes = HashMap::new();
    for row in rows {
        let (id, scope, kind, text) = row?;
        if applies(&scope, project.unwrap_or_default()) {
            notes.insert(id, (kind, text));
        }
    }
    if notes.is_empty() {
        return Ok(vec![]);
    }
    // A pasted log is not the request; what the user asks stands at one of the ends.
    let head = &request[..request.floor_char_boundary(1500)];
    let tail = &request[request
        .ceil_char_boundary(request.len().saturating_sub(500))
        .max(head.len())..];
    let mut words: Vec<String> = [head, tail]
        .iter()
        .flat_map(|t| t.split(|c: char| !c.is_alphanumeric()))
        .map(str::to_lowercase)
        .filter(|w| w.chars().count() > 2 && !FILLER.contains(&format!(" {w} ")))
        .collect();
    words.sort();
    // "test", "tests" and "testing" are one word.
    words.dedup_by(|b, a| b.starts_with(a.as_str()) && (a.len() > 3 || a == b));

    db.execute_batch("CREATE VIRTUAL TABLE IF NOT EXISTS temp.notes USING fts5(text, tokenize='porter unicode61'); DELETE FROM temp.notes;")?;
    for (id, (_, text)) in &notes {
        db.prepare_cached("INSERT INTO temp.notes(rowid, text) VALUES (?, ?)")?
            .execute(params![id, text])?;
    }
    // A rare word tells more. Few passages say little about what is rare, hence the floor.
    let all: i64 = db.query_row("SELECT ifnull(max(id), 0) FROM chunks", [], |r| r.get(0))?;
    let all = all.max(2000) as f64;
    let mut score: HashMap<i64, (usize, f64)> = HashMap::new();
    for word in &words {
        let quoted = format!("\"{word}\"");
        let hits: Vec<i64> = db
            .prepare_cached("SELECT rowid FROM temp.notes WHERE notes MATCH ?")?
            .query_map([&quoted], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        if hits.is_empty() {
            continue;
        }
        let spread: i64 = db
            .prepare_cached("SELECT count(*) FROM (SELECT 1 FROM fts WHERE fts MATCH ? LIMIT 40000)")?
            .query_row([quoted], |r| r.get(0))?;
        for id in hits {
            let s = score.entry(id).or_default();
            s.0 += 1;
            s.1 += (all / (spread + 1) as f64).ln().max(0.0);
        }
    }
    // A long prompt shares a few words with everything.
    let long = (words.len().max(4) as f64).sqrt();
    let mut best: Vec<_> = score
        .into_iter()
        .filter(|(_, (shared, weight))| *shared >= 2 && weight / long >= ENOUGH)
        .collect();
    best.sort_by(|(a, x), (b, y)| y.1.total_cmp(&x.1).then(a.cmp(b)));
    best.truncate(max);
    for (id, _) in &best {
        db.execute("INSERT OR IGNORE INTO shown VALUES (?, ?, ?)", params![key, id, now()])?;
    }
    Ok(best
        .into_iter()
        .filter_map(|(id, _)| {
            notes
                .remove(&id)
                .map(|(kind, text)| (id, format!("[{kind}] {}", excerpt(&text, None, 600))))
        })
        .collect())
}

/// The standing notes for a folder, as text for the start of a session. Never includes private ones.
pub fn briefing(store: &Store, project: Option<&str>, max: usize) -> Result<String> {
    let mut stmt = store.db.prepare(
        "SELECT d.id, l.kind, d.project, d.text FROM learned l CROSS JOIN docs d ON d.id = l.doc WHERE l.always AND d.vis = 0
          ORDER BY l.kind <> 'rule', ifnull(l.edited_at, d.ts) DESC",
    )?;
    let mut rows = stmt.query([])?;
    let (mut out, mut left) = (String::new(), 0);
    while let Some(r) = rows.next()? {
        if !applies(&r.get::<_, String>(2)?, project.unwrap_or_default()) {
            continue;
        }
        let line = format!(
            "- [{}] {} (id {})\n",
            r.get::<_, String>(1)?,
            excerpt(&r.get::<_, String>(3)?, None, 600),
            r.get::<_, i64>(0)?
        );
        if out.len() + line.len() > max {
            left += 1;
        } else {
            out += &line;
        }
    }
    if out.is_empty() {
        return Ok(out);
    }
    if left > 0 {
        out += &format!("{left} more: memory_learned lists them.\n");
    }
    Ok(format!(
        "What the user's agents were taught, and the user can change at any time:\n{out}"
    ))
}

//! The temporal knowledge graph, in the same database as the turns.
//!
//! Two layers of very different trust:
//! - `mentions` link a turn to the files, tickets and known names it contains. A rule writes them, nobody judges.
//! - `facts` say that one thing relates to another during a period. An agent writes them, and each one must quote
//!   a stored turn word for word. A fact lives only as long as a turn that proves it.

use crate::store::{Store, marks};
use crate::text::{self, excerpt, name_words, norm};
use anyhow::{Context, Result, bail, ensure};
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};

pub const SCHEMA: &str = "
CREATE TABLE entities(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, name TEXT NOT NULL,
  scope TEXT NOT NULL DEFAULT '', found INTEGER NOT NULL DEFAULT 0);  -- found: named by a rule, not by an agent
CREATE TABLE aliases(norm TEXT NOT NULL, entity INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  name TEXT NOT NULL, PRIMARY KEY(norm, entity)) WITHOUT ROWID;
CREATE INDEX aliases_entity ON aliases(entity);
CREATE TABLE mentions(entity INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  doc INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE, PRIMARY KEY(entity, doc)) WITHOUT ROWID;
CREATE INDEX mentions_doc ON mentions(doc);
CREATE TABLE facts(id INTEGER PRIMARY KEY AUTOINCREMENT,
  subject INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE, predicate TEXT NOT NULL,
  object INTEGER REFERENCES entities(id) ON DELETE CASCADE, value TEXT,
  valid_from TEXT NOT NULL,
  ended_at TEXT,      -- the end somebody stated
  valid_to TEXT,      -- the end in force: ended_at, or when a later fact took this one's place
  beside INTEGER NOT NULL DEFAULT 0,  -- true next to others, although the relation normally holds one
  recorded_at TEXT NOT NULL, retracted_at TEXT, CHECK((object IS NULL) <> (value IS NULL)));
CREATE INDEX facts_subject ON facts(subject, predicate);
CREATE INDEX facts_object ON facts(object);
CREATE TABLE evidence(fact INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  doc INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE, quote TEXT NOT NULL, PRIMARY KEY(fact, doc)) WITHOUT ROWID;
CREATE INDEX evidence_doc ON evidence(doc);
CREATE TABLE reviewed(session TEXT PRIMARY KEY, doc INTEGER NOT NULL) WITHOUT ROWID;
";

pub const KINDS: [&str; 15] = [
    "person",
    "organization",
    "project",
    "service",
    "technology",
    "decision",
    "concept",
    "document",
    "dataset",
    "device",
    "place",
    "event",
    "file",
    "ticket",
    "pr",
];

struct Relation {
    name: &'static str,
    /// The same link read from the other end. Always stored under `name`, so one link has one form.
    inverse: &'static str,
    /// A subject has one of these at a time: a newer one ends the older one.
    single: bool,
}

const fn rel(name: &'static str, inverse: &'static str, single: bool) -> Relation {
    Relation { name, inverse, single }
}

const RELATIONS: [Relation; 23] = [
    rel("owns", "owned_by", false),
    rel("works_on", "worked_on_by", false),
    rel("works_for", "employs", false),
    rel("reports_to", "manages", true),
    rel("member_of", "has_member", false),
    rel("depends_on", "required_by", false),
    rel("part_of", "contains", false),
    rel("uses", "used_by", false),
    rel("hosted_on", "hosts", true),
    rel("located_in", "location_of", true),
    rel("decided", "decided_by", false),
    rel("rejected", "rejected_by", false),
    rel("prefers", "preferred_by", false),
    rel("replaces", "replaced_by", false),
    rel("created", "created_by", false),
    rel("implements", "implemented_by", false),
    rel("documents", "documented_in", false),
    rel("blocks", "blocked_by", false),
    rel("causes", "caused_by", false),
    rel("fixes", "fixed_by", false),
    rel("status", "", true),
    rel("version", "", true),
    rel("due_on", "", true),
];

pub fn vocabulary() -> String {
    RELATIONS
        .iter()
        .map(|r| {
            let one = if r.single { "*" } else { "" };
            if r.inverse.is_empty() {
                format!("{}{one}", r.name)
            } else {
                format!("{}{one}/{}", r.name, r.inverse)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The stored relation for a name, and whether subject and object swap.
fn relation(name: &str) -> Result<(&'static Relation, bool)> {
    let want = name_words(name).join("_");
    RELATIONS
        .iter()
        .find_map(|r| {
            let inverse = !r.inverse.is_empty() && r.inverse == want;
            (r.name == want || inverse).then_some((r, inverse))
        })
        .with_context(|| {
            format!(
                "no relation {name:?}. Use one of: {} (* holds one at a time)",
                vocabulary()
            )
        })
}

// ---- mentions ----

/// Finds the names that agents gave to things, in new turns.
#[derive(Default)]
pub struct Matcher {
    names: HashMap<String, Vec<i64>>,
    longest: usize,
    pub ticket_prefixes: Vec<String>,
}

impl Matcher {
    pub fn load(db: &Connection, ticket_prefixes: &[String]) -> Result<Matcher> {
        let mut m = Matcher {
            ticket_prefixes: ticket_prefixes.to_vec(),
            ..Matcher::default()
        };
        let mut stmt =
            db.prepare("SELECT a.norm, a.entity FROM aliases a JOIN entities e ON e.id = a.entity WHERE e.found = 0")?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            m.add(r.get(0)?, r.get(1)?);
        }
        Ok(m)
    }

    fn add(&mut self, norm: String, entity: i64) {
        // Two letters match too much by accident.
        if norm.chars().count() >= 3 {
            self.longest = self.longest.max(norm.split(' ').count());
            self.names.entry(norm).or_default().push(entity);
        }
    }

    /// Known things named in `text`; the longest name wins where two overlap.
    pub fn find(&self, text: &str) -> Vec<i64> {
        let mut out = Vec::new();
        if self.names.is_empty() {
            return out;
        }
        let words = name_words(text);
        let mut at = 0;
        while at < words.len() {
            let hit = (1..=self.longest.min(words.len() - at))
                .rev()
                .find_map(|n| self.names.get(&words[at..at + n].join(" ")).map(|ids| (n, ids)));
            at += hit.map_or(1, |(n, ids)| {
                out.extend(ids);
                n
            });
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn link(&self, db: &Connection, doc: i64, project: &str, text: &str, cwd: Option<&str>) -> Result<()> {
        let mut found = self.find(text);
        for id in text::identifiers(text, cwd, &self.ticket_prefixes, 24) {
            found.push(found_entity(db, id.kind, &id.name, project)?);
        }
        let mut insert = db.prepare_cached("INSERT OR IGNORE INTO mentions VALUES (?, ?)")?;
        for entity in found {
            insert.execute([entity, doc])?;
        }
        Ok(())
    }
}

/// Files, tickets and pull requests belong to their project: every project has a `src/main.rs`.
fn is_scoped(kind: &str) -> bool {
    matches!(kind, "file" | "ticket" | "pr")
}

fn found_entity(db: &Connection, kind: &str, name: &str, project: &str) -> Result<i64> {
    let norm = norm(name);
    let known = db
        .prepare_cached("SELECT e.id FROM aliases a JOIN entities e ON e.id = a.entity WHERE a.norm = ? AND e.kind = ? AND e.scope = ?")?
        .query_row([&norm, kind, project], |r| r.get(0))
        .optional()?;
    match known {
        Some(id) => Ok(id),
        None => insert_entity(db, kind, name, project, true),
    }
}

fn insert_entity(db: &Connection, kind: &str, name: &str, scope: &str, found: bool) -> Result<i64> {
    db.prepare_cached("INSERT INTO entities(kind, name, scope, found) VALUES (?, ?, ?, ?)")?
        .execute(params![kind, name, scope, found])?;
    let id = db.last_insert_rowid();
    db.prepare_cached("INSERT INTO aliases VALUES (?, ?, ?)")?
        .execute(params![norm(name), id, name])?;
    Ok(id)
}

/// Links a newly named thing to the turns that already mention it.
fn backfill(db: &Connection, entity: i64, name: &str) -> Result<()> {
    let mut matcher = Matcher::default();
    matcher.add(norm(name), entity);
    if matcher.names.is_empty() {
        return Ok(());
    }
    // The keyword index stems words, so each candidate is checked for the exact name.
    let mut stmt = db.prepare_cached(
        "SELECT DISTINCT c.doc, d.text FROM fts JOIN chunks c ON c.id = fts.rowid JOIN docs d ON d.id = c.doc
          WHERE fts MATCH ? AND d.kind = 'conversation'",
    )?;
    let mut rows = stmt.query([format!("\"{}\"", norm(name))])?;
    let mut insert = db.prepare_cached("INSERT OR IGNORE INTO mentions VALUES (?, ?)")?;
    while let Some(r) = rows.next()? {
        if !matcher.find(r.get_ref(1)?.as_str()?).is_empty() {
            insert.execute([entity, r.get(0)?])?;
        }
    }
    Ok(())
}

// ---- upkeep, called by the store inside its own transactions ----

/// Deletes facts that no turn proves any more, and rebuilds the periods they had cut short.
pub fn drop_unproven(db: &Connection) -> Result<()> {
    let gone: Vec<(i64, i64, String)> = {
        let mut stmt = db.prepare(
            "SELECT id, subject, predicate FROM facts f WHERE NOT EXISTS(SELECT 1 FROM evidence e WHERE e.fact = f.id)",
        )?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    for (id, ..) in &gone {
        db.execute("DELETE FROM facts WHERE id = ?", [id])?;
    }
    for (_, subject, predicate) in &gone {
        set_periods(db, *subject, predicate)?;
    }
    // A name that nothing refers to would outlive the message it came from.
    db.execute(
        "DELETE FROM entities WHERE NOT EXISTS(SELECT 1 FROM mentions WHERE entity = entities.id)
            AND NOT EXISTS(SELECT 1 FROM facts WHERE subject = entities.id OR object = entities.id)",
        [],
    )?;
    Ok(())
}

/// Drops this turn as proof of whatever its new text no longer says.
pub fn recheck_evidence(db: &Connection, doc: i64, text: &str) -> Result<()> {
    let proofs: Vec<(i64, String)> = {
        let mut stmt = db.prepare_cached("SELECT fact, quote FROM evidence WHERE doc = ?")?;
        stmt.query_map([doc], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    for (fact, quote) in proofs {
        if holds_quote(text, &quote) {
            db.execute(
                "INSERT OR IGNORE INTO mentions SELECT value, ?1 FROM (SELECT subject AS value FROM facts WHERE id = ?2 UNION SELECT object FROM facts WHERE id = ?2) WHERE value IS NOT NULL",
                [doc, fact],
            )?;
        } else {
            db.execute("DELETE FROM evidence WHERE fact = ? AND doc = ?", [fact, doc])?;
        }
    }
    Ok(())
}

/// Forgets a thing and every fact about it. The turns that mention it stay.
pub fn forget_entity(store: &mut Store, name: &Value, confirm: bool, vis: i64) -> Result<Value> {
    let tx = store
        .db
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let e = find_one(&tx, name, None, &[], vis)?;
    let facts = facts_where(
        &tx,
        "(f.subject = ?2 OR f.object = ?2) AND f.retracted_at IS NULL",
        [vis, e.id],
    )?;
    if !confirm {
        return Ok(json!({"entity": e.label(), "would_remove_facts": facts}));
    }
    let touched: Vec<(i64, String)> = {
        let mut stmt =
            tx.prepare("SELECT DISTINCT subject, predicate FROM facts WHERE object = ? AND subject <> object")?;
        stmt.query_map([e.id], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    tx.execute("DELETE FROM entities WHERE id = ?", [e.id])?;
    for (subject, predicate) in touched {
        set_periods(&tx, subject, &predicate)?;
    }
    tx.commit()?;
    Ok(json!({"removed": e.label(), "facts_removed": facts.len()}))
}

pub fn move_evidence(db: &Connection, from: i64, to: i64, text: &str) -> Result<()> {
    let quotes: Vec<(i64, String)> = {
        let mut stmt = db.prepare_cached("SELECT fact, quote FROM evidence WHERE doc = ?")?;
        stmt.query_map([from], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    for (fact, quote) in quotes {
        if holds_quote(text, &quote) {
            db.execute(
                "UPDATE OR IGNORE evidence SET doc = ? WHERE fact = ? AND doc = ?",
                [to, fact, from],
            )?;
        }
    }
    Ok(())
}

/// Sets when each fact of one relation stopped being true.
fn set_periods(db: &Connection, subject: i64, predicate: &str) -> Result<()> {
    let single = RELATIONS.iter().any(|r| r.name == predicate && r.single);
    let facts: Vec<(i64, String, Option<String>, bool)> = {
        let mut stmt = db.prepare_cached(
            "SELECT id, valid_from, ended_at, beside FROM facts WHERE subject = ? AND predicate = ? AND retracted_at IS NULL ORDER BY valid_from, id",
        )?;
        stmt.query_map(params![subject, predicate], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })?
        .collect::<rusqlite::Result<_>>()?
    };
    for (i, (id, _, ended, beside)) in facts.iter().enumerate() {
        let next = facts[i + 1..]
            .iter()
            .find(|f| !f.3)
            .map(|f| f.1.clone())
            .filter(|_| single && !beside);
        let end = match (ended.clone(), next) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        db.execute("UPDATE facts SET valid_to = ? WHERE id = ?", params![end, id])?;
    }
    Ok(())
}

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn holds_quote(text: &str, quote: &str) -> bool {
    squash(text).contains(&squash(quote))
}

// ---- names ----

struct Entity {
    id: i64,
    kind: String,
    name: String,
    scope: String,
}

impl Entity {
    fn label(&self) -> Value {
        let mut v = json!({"name": self.name, "kind": self.kind, "id": self.id});
        if !self.scope.is_empty() {
            v["project"] = json!(self.scope);
        }
        v
    }
}

fn entity(db: &Connection, id: i64) -> Result<Entity> {
    db.prepare_cached("SELECT id, kind, name, scope FROM entities WHERE id = ?")?
        .query_row([id], |r| {
            Ok(Entity {
                id: r.get(0)?,
                kind: r.get(1)?,
                name: r.get(2)?,
                scope: r.get(3)?,
            })
        })
        .optional()?
        .with_context(|| format!("no entity with id {id}"))
}

/// Whether a reader may learn that this thing exists: some turn they can open names it.
const SEEN: &str = "(EXISTS(SELECT 1 FROM mentions m JOIN docs d ON d.id = m.doc WHERE m.entity = e.id AND d.vis <= ?1)
  OR EXISTS(SELECT 1 FROM facts f JOIN evidence v ON v.fact = f.id JOIN docs d ON d.id = v.doc
             WHERE (f.subject = e.id OR f.object = e.id) AND d.vis <= ?1))";

fn named(db: &Connection, name: &str, kind: Option<&str>, scopes: &[String], vis: i64) -> Result<Vec<Entity>> {
    let spelled = text::file_name(name, None).unwrap_or_default();
    let sql = format!(
        "SELECT DISTINCT e.id, e.kind, e.name, e.scope FROM aliases a JOIN entities e ON e.id = a.entity
          WHERE @ AND (?4 IS NULL OR e.kind = ?4) AND {SEEN} ORDER BY e.found, e.id"
    );
    let run = |test: &str| -> Result<Vec<Entity>> {
        let mut stmt = db.prepare_cached(&sql.replace('@', test))?;
        let rows = stmt.query_map(params![vis, norm(name), norm(&spelled), kind], |r| {
            Ok(Entity {
                id: r.get(0)?,
                kind: r.get(1)?,
                name: r.get(2)?,
                scope: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    };
    let mut found = run("a.norm IN (?2, ?3)")?;
    if found.is_empty() && spelled.contains('.') {
        // A bare file name stands for its path. `?2` keeps its place in the argument list.
        found = run("e.kind = 'file' AND ?2 = ?2 AND a.norm LIKE '% ' || ?3")?;
    }
    if !scopes.is_empty() {
        found.retain(|e| e.scope.is_empty() || scopes.contains(&e.scope));
    }
    Ok(found)
}

fn similar(a: &str, b: &str) -> bool {
    let (x, y): (HashSet<&str>, HashSet<&str>) = (a.split(' ').collect(), b.split(' ').collect());
    if x.is_subset(&y) || y.is_subset(&x) {
        return true;
    }
    let grams = |s: &str| -> HashSet<String> {
        let padded: Vec<char> = format!(" {} ", s.replace(' ', "")).chars().collect();
        padded.windows(2).map(|w| w.iter().collect()).collect()
    };
    let (x, y) = (grams(a), grams(b));
    2 * x.intersection(&y).count() * 10 >= (x.len() + y.len()) * 7
}

/// Things with nearly this name. Offered instead of silently adding a second "billing service".
fn near(db: &Connection, name: &str, vis: i64) -> Result<Vec<Entity>> {
    let want = norm(name);
    let mut stmt = db.prepare_cached(&format!(
        "SELECT DISTINCT e.id, a.norm FROM aliases a JOIN entities e ON e.id = a.entity WHERE e.found = 0 AND {SEEN}"
    ))?;
    let rows: Vec<(i64, String)> = stmt
        .query_map([vis], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let mut ids: Vec<i64> = rows
        .into_iter()
        .filter(|(_, n)| similar(n, &want))
        .map(|(id, _)| id)
        .collect();
    ids.dedup();
    ids.into_iter().take(8).map(|id| entity(db, id)).collect()
}

fn choices(found: &[Entity]) -> String {
    found
        .iter()
        .map(|e| {
            format!(
                "{} ({}, id {}{})",
                e.name,
                e.kind,
                e.id,
                if e.scope.is_empty() {
                    String::new()
                } else {
                    format!(", {}", e.scope)
                }
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Finds exactly one existing thing from a name, or from its id as `#12`-free number.
fn find_one(db: &Connection, v: &Value, kind: Option<&str>, scopes: &[String], vis: i64) -> Result<Entity> {
    if let Some(id) = v.as_i64() {
        let sql = format!("SELECT {SEEN} FROM entities e WHERE e.id = ?2");
        let seen: bool = db.query_row(&sql, [vis, id], |r| r.get(0)).optional()?.unwrap_or(false);
        ensure!(seen, "no entity with id {id}");
        return entity(db, id);
    }
    let name = v.as_str().context("name an entity by its name or its numeric id")?;
    let mut found = named(db, name, kind, scopes, vis)?;
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => {
            let near = near(db, name, vis)?;
            if near.is_empty() {
                bail!("the graph has nothing named {name:?}; memory_search may still find turns about it")
            }
            bail!("the graph has nothing named {name:?}. Close names: {}", choices(&near))
        }
        _ => bail!(
            "{name:?} names several things; pass one id: {}",
            choices(
                &found
                    .iter()
                    .take(12)
                    .map(|e| Entity {
                        id: e.id,
                        kind: e.kind.clone(),
                        name: e.name.clone(),
                        scope: e.scope.clone()
                    })
                    .collect::<Vec<_>>()
            )
        ),
    }
}

// ---- writing facts ----

fn field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v[key].as_str().map(str::trim).filter(|s| !s.is_empty())
}

/// The thing a new fact is about, made if needed. A close match stops the write until the caller decides.
fn resolve_or_create(db: &Connection, f: &Value, side: &str, project: &str, vis: i64) -> Result<Entity> {
    if f[side].is_i64() {
        return find_one(db, &f[side], None, &[], vis);
    }
    let name = field(f, side).with_context(|| format!("{side} is missing"))?;
    ensure!(
        name.len() <= 120 && !norm(name).is_empty(),
        "{side} must be a short name, not a sentence"
    );
    let kind_key = format!("{side}_kind");
    let kind = field(f, &kind_key);
    if let Some(k) = kind {
        ensure!(
            KINDS.contains(&k),
            "{kind_key} {k:?} is not one of: {}",
            KINDS.join(", ")
        );
    }
    let mut found = named(db, name, kind, &[project.to_owned()], vis)?;
    if found.len() == 1 {
        return Ok(found.remove(0));
    }
    if found.len() > 1 {
        bail!(
            "{side} {name:?} names several things; pass one id as {side}: {}",
            choices(&found)
        );
    }
    let kind =
        kind.with_context(|| format!("{name:?} is new, so {kind_key} is needed: one of {}", KINDS.join(", ")))?;
    if f["new_names"] != true {
        let near = near(db, name, vis)?;
        if !near.is_empty() {
            bail!(
                "{name:?} is new but close to: {}. If it is one of them, pass that id as {side}; if it really is something else, pass new_names: true",
                choices(&near)
            );
        }
    }
    let scope = if is_scoped(kind) { project } else { "" };
    let id = insert_entity(db, kind, name, scope, false)?;
    backfill(db, id, name)?;
    entity(db, id)
}

/// Whether the quote names this thing under any of its spellings.
fn quote_names(db: &Connection, quote: &str, id: i64) -> Result<bool> {
    let words = format!(" {} ", name_words(quote).join(" "));
    let mut stmt = db.prepare_cached("SELECT norm FROM aliases WHERE entity = ?")?;
    let names: Vec<String> = stmt.query_map([id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    Ok(names.iter().any(|n| words.contains(&format!(" {n} "))))
}

/// Records one fact. Everything is checked before anything is kept.
pub fn remember(store: &mut Store, f: &Value, vis: i64) -> Result<Value> {
    let doc_id = f["evidence"]
        .as_i64()
        .context("evidence is missing: the id of the turn that says this")?;
    let doc = store.doc(doc_id, vis)?.with_context(|| {
        format!("no turn with id {doc_id}. For something said in this chat, call memory_refresh, then find the turn with memory_search")
    })?;
    let quote = field(f, "quote").context("quote is missing: the words of that turn that say this")?;
    ensure!(quote.len() <= 600, "keep the quote under 600 characters");
    ensure!(
        holds_quote(&doc.text, quote),
        "turn {doc_id} does not contain that quote. Copy its exact words; memory_zoom shows the full text"
    );
    let (relation, inverse) = relation(field(f, "relation").context("relation is missing")?)?;
    let when = |key: &str| field(f, key).map(|s| text::parse_time(s, false)).transpose();
    let from = match (when("from")?, &doc.ts) {
        (Some(t), _) => t,
        (None, Some(ts)) => ts.clone(),
        (None, None) => bail!("that turn has no date, so from is needed"),
    };
    let ended = when("to")?;
    ensure!(ended.as_ref().is_none_or(|e| *e > from), "to must be later than from");

    let tx = store
        .db
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let mut subject = resolve_or_create(&tx, f, "subject", &doc.project, vis)?;
    let (mut object, mut value) = (None, None);
    if relation.inverse.is_empty() {
        value = Some(
            field(f, "object")
                .with_context(|| format!("{} needs a short value as object", relation.name))?
                .to_owned(),
        );
    } else {
        let mut other = resolve_or_create(&tx, f, "object", &doc.project, vis)?;
        ensure!(other.id != subject.id, "subject and object are the same thing");
        if inverse {
            std::mem::swap(&mut subject, &mut other);
        }
        object = Some(other);
    }
    // "He moved it there" proves nothing to a later reader.
    let named = quote_names(&tx, quote, subject.id)?
        || match (&object, &value) {
            (Some(o), _) => quote_names(&tx, quote, o.id)?,
            (_, Some(v)) => norm(quote).contains(&norm(v)),
            _ => false,
        };
    ensure!(
        named,
        "the quote names neither side of the fact; quote words that do, or pick another turn"
    );

    let object_id = object.as_ref().map(|o| o.id);
    let beside = f["beside"] == true;
    let same: Option<(i64, String)> = tx
        .query_row(
            "SELECT id, valid_from FROM facts WHERE subject = ?1 AND predicate = ?2 AND object IS ?3 AND lower(ifnull(value, '')) = lower(ifnull(?4, ''))
                AND retracted_at IS NULL AND (valid_to IS NULL OR valid_to > ?5)
                -- Stated earlier than known so far: the same period, unless the relation holds one thing at a time and
                -- something else was true in between.
                AND (valid_from <= ?5 OR NOT ?6 OR NOT EXISTS(SELECT 1 FROM facts g WHERE g.subject = ?1 AND g.predicate = ?2 AND g.retracted_at IS NULL
                      AND g.id <> facts.id AND g.valid_from > ?5 AND g.valid_from < facts.valid_from))
              ORDER BY valid_from LIMIT 1",
            params![subject.id, relation.name, object_id, value, from, relation.single],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let (fact, known) = match same {
        Some((id, known_from)) => {
            if from < known_from {
                tx.execute("UPDATE facts SET valid_from = ? WHERE id = ?", params![from, id])?;
            }
            if let Some(e) = &ended {
                tx.execute("UPDATE facts SET ended_at = ? WHERE id = ?", params![e, id])?;
            }
            (id, true)
        }
        None => {
            tx.execute(
                "INSERT INTO facts(subject, predicate, object, value, valid_from, ended_at, beside, recorded_at) VALUES (?,?,?,?,?,?,?,?)",
                params![subject.id, relation.name, object_id, value, from, ended, beside, text::now()],
            )?;
            (tx.last_insert_rowid(), false)
        }
    };
    tx.execute(
        "INSERT INTO evidence VALUES (?, ?, ?) ON CONFLICT DO UPDATE SET quote = excluded.quote",
        params![fact, doc_id, quote],
    )?;
    let mut mention = tx.prepare("INSERT OR IGNORE INTO mentions VALUES (?, ?)")?;
    for id in std::iter::once(subject.id).chain(object_id) {
        mention.execute([id, doc_id])?;
    }
    drop(mention);
    for old in f["ends"].as_array().into_iter().flatten() {
        let old = old.as_i64().context("ends takes fact ids")?;
        ensure!(old != fact, "a fact cannot end itself");
        end_fact(&tx, old, &from, vis)?;
    }
    set_periods(&tx, subject.id, relation.name)?;

    let mut out = fact_json(&tx, fact, vis)?;
    out["status"] = json!(if known {
        "already known; this turn was added as evidence"
    } else {
        "recorded"
    });
    let others = facts_where(
        &tx,
        "f.subject = ?2 AND f.predicate = ?3 AND f.id <> ?4 AND f.valid_from <= ?5 AND f.retracted_at IS NULL",
        params![vis, subject.id, relation.name, fact, from],
    )?;
    let (replaced, still): (Vec<Value>, Vec<Value>) = others.into_iter().partition(|o| o["to"].as_str() == Some(&from));
    if !replaced.is_empty() {
        out["ended_by_this"] = json!(replaced);
    }
    let still: Vec<Value> = still.into_iter().filter(|o| o["to"].is_null()).collect();
    if !still.is_empty() {
        out["also_current"] = json!(still);
        out["hint"] = json!("If this fact took the place of one in also_current, end that one with memory_correct.");
    }
    tx.commit()?;
    Ok(out)
}

fn visible_fact(db: &Connection, id: i64, vis: i64) -> Result<(i64, String, String)> {
    db.query_row(
        "SELECT subject, predicate, valid_from FROM facts WHERE id = ?1 AND EXISTS(SELECT 1 FROM evidence v JOIN docs d ON d.id = v.doc WHERE v.fact = ?1 AND d.vis <= ?2)",
        [id, vis],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )
    .optional()?
    .with_context(|| format!("no fact with id {id}"))
}

fn end_fact(db: &Connection, id: i64, at: &str, vis: i64) -> Result<()> {
    let (subject, predicate, from) = visible_fact(db, id, vis)?;
    ensure!(
        at > from.as_str(),
        "fact {id} began {from}, so it cannot end {at}. If it was never true, retract it"
    );
    db.execute("UPDATE facts SET ended_at = ? WHERE id = ?", params![at, id])?;
    set_periods(db, subject, &predicate)
}

/// Repairs the graph: `end`, `retract`, `alias`, `rename` or `merge`.
pub fn correct(store: &mut Store, a: &Value, vis: i64) -> Result<Value> {
    let tx = store
        .db
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let fact = || a["fact"].as_i64().context("fact is missing: the id of a fact");
    let thing =
        |key: &str| -> Result<Entity> { find_one(&tx, &a[key], None, &[], vis).with_context(|| key.to_owned()) };
    let out = match field(a, "action").context("action is missing")? {
        "end" => {
            let id = fact()?;
            end_fact(
                &tx,
                id,
                &text::parse_time(
                    field(a, "at").context("at is missing: when it stopped being true")?,
                    false,
                )?,
                vis,
            )?;
            fact_json(&tx, id, vis)?
        }
        "redate" => {
            let id = fact()?;
            let (subject, predicate, from) = visible_fact(&tx, id, vis)?;
            let from = field(a, "from").map_or(Ok(from), |s| text::parse_time(s, false))?;
            let to: Option<String> = match field(a, "to") {
                Some("open") => None,
                Some(s) => Some(text::parse_time(s, false)?),
                None => tx.query_row("SELECT ended_at FROM facts WHERE id = ?", [id], |r| r.get(0))?,
            };
            ensure!(to.as_ref().is_none_or(|t| *t > from), "to must be later than from");
            tx.execute(
                "UPDATE facts SET valid_from = ?, ended_at = ? WHERE id = ?",
                params![from, to, id],
            )?;
            set_periods(&tx, subject, &predicate)?;
            fact_json(&tx, id, vis)?
        }
        "retract" => {
            let id = fact()?;
            let (subject, predicate, _) = visible_fact(&tx, id, vis)?;
            tx.execute(
                "UPDATE facts SET retracted_at = ? WHERE id = ?",
                params![text::now(), id],
            )?;
            set_periods(&tx, subject, &predicate)?;
            json!({"retracted": id, "note": "It was never true, so it left every answer. What it had replaced is current again."})
        }
        action @ ("alias" | "rename") => {
            let e = thing("entity")?;
            let name = field(a, "name").context("name is missing")?;
            let taken = named(&tx, name, None, std::slice::from_ref(&e.scope), vis)?;
            if let Some(other) = taken.iter().find(|t| t.id != e.id && t.kind == e.kind) {
                bail!(
                    "{name:?} already names {}; merge the two if they are one thing",
                    choices(std::slice::from_ref(other))
                );
            }
            tx.execute(
                "INSERT OR IGNORE INTO aliases VALUES (?, ?, ?)",
                params![norm(name), e.id, name],
            )?;
            if action == "rename" {
                tx.execute("UPDATE entities SET name = ? WHERE id = ?", params![name, e.id])?;
            }
            backfill(&tx, e.id, name)?;
            entity(&tx, e.id)?.label()
        }
        "merge" => {
            let (keep, gone) = (thing("entity")?, thing("into_it")?);
            ensure!(keep.id != gone.id, "both names are already one thing");
            merge(&tx, keep.id, gone.id)?;
            entity(&tx, keep.id)?.label()
        }
        other => bail!("action {other:?} is not one of end, redate, retract, alias, rename, merge"),
    };
    tx.commit()?;
    Ok(out)
}

fn merge(db: &Connection, keep: i64, gone: i64) -> Result<()> {
    for sql in [
        "INSERT OR IGNORE INTO aliases SELECT norm, ?1, name FROM aliases WHERE entity = ?2",
        "INSERT OR IGNORE INTO mentions SELECT ?1, doc FROM mentions WHERE entity = ?2",
        // A link between the two became a link from a thing to itself.
        "DELETE FROM facts WHERE (subject = ?1 AND object = ?2) OR (subject = ?2 AND object = ?1)",
        "UPDATE facts SET subject = ?1 WHERE subject = ?2",
        "UPDATE facts SET object = ?1 WHERE object = ?2",
        "UPDATE entities SET found = 0 WHERE id = ?1 AND (SELECT found FROM entities WHERE id = ?2) = 0",
    ] {
        db.execute(sql, [keep, gone])?;
    }
    // What both said on their own is now said twice: keep the earlier one, with all the evidence.
    let twins: Vec<(i64, i64)> = {
        let mut stmt = db.prepare(
            "SELECT min(a.id), b.id FROM facts a JOIN facts b ON a.id < b.id AND a.subject = b.subject AND a.predicate = b.predicate
                AND a.object IS b.object AND a.value IS b.value AND a.valid_to IS b.valid_to AND a.retracted_at IS NULL AND b.retracted_at IS NULL
              WHERE a.subject = ?1 OR a.object = ?1 GROUP BY b.id",
        )?;
        stmt.query_map([keep], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    for (first, twin) in twins {
        db.execute(
            "INSERT OR IGNORE INTO evidence SELECT ?1, doc, quote FROM evidence WHERE fact = ?2",
            [first, twin],
        )?;
        db.execute(
            "UPDATE facts SET valid_from = min(valid_from, (SELECT valid_from FROM facts WHERE id = ?2)) WHERE id = ?1",
            [first, twin],
        )?;
        db.execute("DELETE FROM facts WHERE id = ?", [twin])?;
    }
    db.execute("DELETE FROM entities WHERE id = ?", [gone])?;
    let relations: Vec<(i64, String)> = {
        let mut stmt = db.prepare("SELECT DISTINCT subject, predicate FROM facts WHERE subject = ?1 OR object = ?1")?;
        stmt.query_map([keep], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    for (subject, predicate) in relations {
        set_periods(db, subject, &predicate)?;
    }
    Ok(())
}

// ---- reading ----

/// Facts a reader may see: at least one turn they can open proves it. `?1` is always the visibility.
fn facts_where<P: rusqlite::Params>(db: &Connection, cond: &str, args: P) -> Result<Vec<Value>> {
    let mut stmt = db.prepare_cached(&format!(
        "SELECT f.id, s.name, f.predicate, ifnull(o.name, f.value), f.valid_from, f.valid_to,
                (SELECT json_group_array(json_object('id', d.id, 'ts', d.ts, 'quote', v.quote)) FROM evidence v JOIN docs d ON d.id = v.doc WHERE v.fact = f.id AND d.vis <= ?1)
           FROM facts f JOIN entities s ON s.id = f.subject LEFT JOIN entities o ON o.id = f.object
          WHERE ({cond}) AND EXISTS(SELECT 1 FROM evidence v JOIN docs d ON d.id = v.doc WHERE v.fact = f.id AND d.vis <= ?1)
          ORDER BY f.valid_from, f.id"
    ))?;
    let rows = stmt.query_map(args, |r| {
        let proof: String = r.get(6)?;
        let mut v = json!({
            "fact": r.get::<_, i64>(0)?,
            "says": format!("{} {} {}", r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?),
            "from": r.get::<_, String>(4)?,
        });
        if let Some(to) = r.get::<_, Option<String>>(5)? {
            v["to"] = json!(to);
        }
        v["evidence"] = serde_json::from_str(&proof).unwrap_or_default();
        Ok(v)
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn fact_json(db: &Connection, id: i64, vis: i64) -> Result<Value> {
    facts_where(db, "f.id = ?2", [vis, id])?
        .pop()
        .with_context(|| format!("no fact with id {id}"))
}

/// The moment a question is about: a date, or now.
fn moment(at: Option<&str>) -> Result<String> {
    at.map_or_else(|| Ok(text::now()), |s| text::parse_time(s, false))
}

/// Everything known about one thing.
pub fn about(
    store: &Store,
    name: &Value,
    kind: Option<&str>,
    scopes: &[String],
    at: Option<&str>,
    vis: i64,
) -> Result<Value> {
    let db = &store.db;
    let e = find_one(db, name, kind, scopes, vis)?;
    let at_time = moment(at)?;
    let all = facts_where(
        db,
        "(f.subject = ?2 OR f.object = ?2) AND f.retracted_at IS NULL",
        [vis, e.id],
    )?;
    let (mut current, mut earlier, mut later) = (vec![], vec![], vec![]);
    for f in all {
        if f["from"].as_str().is_some_and(|t| t > at_time.as_str()) {
            later.push(f);
        } else if f["to"].as_str().is_some_and(|t| t <= at_time.as_str()) {
            earlier.push(f);
        } else {
            current.push(f);
        }
    }
    let mut out = e.label();
    let aliases: Vec<String> = {
        let mut stmt = db.prepare_cached("SELECT name FROM aliases WHERE entity = ? AND name <> ?")?;
        stmt.query_map(params![e.id, e.name], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    if !aliases.is_empty() {
        out["also_called"] = json!(aliases);
    }
    out["as_of"] = json!(at_time);
    out["true_then"] = json!(current);
    for (key, list) in [("no_longer_true", earlier), ("true_later", later)] {
        if !list.is_empty() {
            out[key] = json!(list);
        }
    }
    let (n, first, last): (i64, Option<String>, Option<String>) = db.query_row(
        "SELECT count(*), min(d.ts), max(d.ts) FROM mentions m JOIN docs d ON d.id = m.doc WHERE m.entity = ? AND d.vis <= ?",
        [e.id, vis],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    let recent: Vec<Value> = {
        let mut stmt = db.prepare_cached(
            "SELECT d.id, d.ts, d.role, d.project, d.text FROM mentions m JOIN docs d ON d.id = m.doc WHERE m.entity = ? AND d.vis <= ? ORDER BY d.ts DESC LIMIT 8",
        )?;
        let rows = stmt.query_map([e.id, vis], |r| {
            let text: String = r.get(4)?;
            let at = text.to_lowercase().find(&e.name.to_lowercase()).map(|i| text.floor_char_boundary(i.saturating_sub(80)));
            Ok(json!({"id": r.get::<_, i64>(0)?, "ts": r.get::<_, Option<String>>(1)?, "role": r.get::<_, Option<String>>(2)?,
                "project": r.get::<_, String>(3)?, "text": excerpt(&text[at.unwrap_or(0)..], None, 240)}))
        })?;
        rows.collect::<rusqlite::Result<_>>()?
    };
    out["mentions"] = json!({"turns": n, "first": first, "last": last, "recent": recent});
    // Shared chats, weighed against how common each name is, so main.rs does not top every list.
    let mut stmt = db.prepare_cached(
        "WITH mine AS (SELECT DISTINCT d.session AS s FROM mentions m JOIN docs d ON d.id = m.doc WHERE m.entity = ?1 AND d.vis <= ?2 AND d.session IS NOT NULL ORDER BY d.ts DESC LIMIT 200),
              near AS (SELECT m.entity AS e, count(DISTINCT d.session) AS n FROM mine JOIN docs d ON d.session = mine.s JOIN mentions m ON m.doc = d.id WHERE d.vis <= ?2 AND m.entity <> ?1 GROUP BY m.entity)
         SELECT e.name, e.kind, n FROM near JOIN entities e ON e.id = near.e WHERE n > 1
          ORDER BY 1.0 * n * n / (SELECT count(*) FROM mentions WHERE entity = e.id) DESC, n DESC LIMIT 10",
    )?;
    let near = stmt.query_map([e.id, vis], |r| {
        Ok(json!({"name": r.get::<_, String>(0)?, "kind": r.get::<_, String>(1)?, "chats": r.get::<_, i64>(2)?}))
    })?;
    let near: Vec<Value> = near.collect::<rusqlite::Result<_>>()?;
    if !near.is_empty() {
        out["often_in_the_same_chats"] = json!(near);
    }
    Ok(out)
}

/// One step through a fact: which fact, and what it leads to.
#[derive(Clone, Copy)]
struct Step {
    fact: i64,
    to: i64,
}

/// Facts that touch `id` at a moment; `None` ignores time.
fn steps(db: &Connection, id: i64, at: Option<&str>, vis: i64) -> Result<Vec<(Step, String, bool)>> {
    let mut stmt = db.prepare_cached(
        "SELECT f.id, f.subject, f.object, f.predicate FROM facts f WHERE (f.subject = ?1 OR f.object = ?1) AND f.object IS NOT NULL AND f.retracted_at IS NULL
            AND (?2 IS NULL OR (f.valid_from <= ?2 AND (f.valid_to IS NULL OR f.valid_to > ?2)))
            AND EXISTS(SELECT 1 FROM evidence v JOIN docs d ON d.id = v.doc WHERE v.fact = f.id AND d.vis <= ?3) ORDER BY f.valid_from DESC",
    )?;
    let rows = stmt.query_map(params![id, at, vis], |r| {
        let (subject, object): (i64, i64) = (r.get(1)?, r.get(2)?);
        let forward = subject == id;
        Ok((
            Step {
                fact: r.get(0)?,
                to: if forward { object } else { subject },
            },
            r.get(3)?,
            forward,
        ))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn time_of(at: Option<&str>) -> Result<Option<String>> {
    if at == Some("ever") {
        Ok(None)
    } else {
        moment(at).map(Some)
    }
}

fn chain_json(db: &Connection, path: &[Step], vis: i64) -> Result<Vec<Value>> {
    path.iter().map(|s| fact_json(db, s.fact, vis)).collect()
}

/// How two things are connected: the shortest chains of facts, at most three of them.
pub fn path(store: &Store, from: &Value, to: &Value, at: Option<&str>, max: usize, vis: i64) -> Result<Value> {
    let db = &store.db;
    let (from, to) = (find_one(db, from, None, &[], vis)?, find_one(db, to, None, &[], vis)?);
    ensure!(from.id != to.id, "both names are the same thing");
    let time = time_of(at)?;
    let mut depth: HashMap<i64, usize> = HashMap::from([(from.id, 0)]);
    let mut queue: VecDeque<(i64, Vec<Step>)> = VecDeque::from([(from.id, vec![])]);
    let mut found: Vec<Vec<Step>> = Vec::new();
    while let Some((node, chain)) = queue.pop_front() {
        if chain.len() >= found.first().map_or(max, Vec::len) || found.len() == 3 {
            break;
        }
        for (step, ..) in steps(db, node, time.as_deref(), vis)? {
            let mut next = chain.clone();
            next.push(step);
            if step.to == to.id {
                if found.len() < 3 {
                    found.push(next);
                }
            } else if *depth.entry(step.to).or_insert(next.len()) == next.len() && queue.len() < 20_000 {
                queue.push_back((step.to, next));
            }
        }
    }
    let mut out = json!({"from": from.label(), "to": to.label(), "as_of": time.as_deref().unwrap_or("ever")});
    if found.is_empty() {
        out["paths"] = json!([]);
        out["note"] = json!(
            "No chain of recorded facts joins them within that many steps. The graph holds only what was recorded, so this does not show they are unrelated."
        );
    } else {
        out["paths"] = found
            .iter()
            .map(|p| chain_json(db, p, vis))
            .collect::<Result<Vec<_>>>()?
            .into();
    }
    Ok(out)
}

/// Follows named relations from one thing: Ahmed, then `owns`, then `required_by`.
pub fn follow(store: &Store, from: &Value, relations: &[String], at: Option<&str>, vis: i64) -> Result<Value> {
    let db = &store.db;
    let start = find_one(db, from, None, &[], vis)?;
    let time = time_of(at)?;
    let mut front: Vec<(i64, Vec<Step>)> = vec![(start.id, vec![])];
    let mut stopped = None;
    for (i, name) in relations.iter().enumerate() {
        let (want, inverse) = relation(name)?;
        ensure!(
            !want.inverse.is_empty(),
            "{} holds a value, not a link; memory_entity shows it",
            want.name
        );
        let mut next: Vec<(i64, Vec<Step>)> = Vec::new();
        let mut seen = HashSet::new();
        for (node, chain) in &front {
            for (step, predicate, forward) in steps(db, *node, time.as_deref(), vis)? {
                if predicate == want.name && forward != inverse && seen.insert(step.to) && next.len() < 200 {
                    let mut chain = chain.clone();
                    chain.push(step);
                    next.push((step.to, chain));
                }
            }
        }
        if next.is_empty() {
            let reached = front
                .iter()
                .take(10)
                .map(|(id, _)| Ok(entity(db, *id)?.name))
                .collect::<Result<Vec<_>>>()?;
            stopped = Some(format!(
                "No recorded {name} link from {} (step {}). That is a gap in the graph, not proof of a no.",
                reached.join(", "),
                i + 1
            ));
            front.clear();
            break;
        }
        front = next;
    }
    let results = front
        .iter()
        .take(50)
        .map(|(id, chain)| {
            let mut v = entity(db, *id)?.label();
            v["because"] = json!(chain_json(db, chain, vis)?);
            Ok(v)
        })
        .collect::<Result<Vec<Value>>>()?;
    let mut out = json!({"from": start.label(), "steps": relations, "as_of": time.as_deref().unwrap_or("ever"), "found": front.len(), "results": results});
    if let Some(note) = stopped {
        out["note"] = json!(note);
    }
    Ok(out)
}

/// Current facts about the things a question names, to stand beside its search hits.
pub fn facts_for(store: &Store, question: &str, vis: i64, limit: usize) -> Result<Vec<Value>> {
    let ids = Matcher::load(&store.db, &[])?.find(question);
    if ids.is_empty() {
        return Ok(vec![]);
    }
    let list = marks(ids.len());
    let args = std::iter::once(vis)
        .chain(ids.iter().copied())
        .chain(ids.iter().copied());
    // Unnumbered marks continue after ?1.
    let mut facts = facts_where(
        &store.db,
        &format!("(f.subject IN ({list}) OR f.object IN ({list})) AND f.retracted_at IS NULL AND f.valid_to IS NULL"),
        params_from_iter(args),
    )?;
    facts.reverse();
    facts.truncate(limit);
    Ok(facts)
}

/// Joins facts that say the same over one unbroken period, as versions before 0.2 could store them. Returns how many went.
pub fn join_repeats(store: &mut Store) -> Result<usize> {
    let many: Vec<&str> = RELATIONS.iter().filter(|r| !r.single).map(|r| r.name).collect();
    let tx = store
        .db
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let sql = format!(
        "SELECT a.id, b.id FROM facts a JOIN facts b ON b.subject = a.subject AND b.predicate = a.predicate AND b.object IS a.object
            AND lower(ifnull(b.value, '')) = lower(ifnull(a.value, '')) AND (a.valid_from, a.id) < (b.valid_from, b.id)
          WHERE a.predicate IN ({}) AND a.retracted_at IS NULL AND b.retracted_at IS NULL AND a.valid_to IS NULL AND b.valid_to IS NULL
            AND NOT EXISTS(SELECT 1 FROM facts c WHERE c.subject = a.subject AND c.predicate = a.predicate AND c.object IS a.object
              AND lower(ifnull(c.value, '')) = lower(ifnull(a.value, '')) AND c.retracted_at IS NULL AND c.valid_to IS NULL AND (c.valid_from, c.id) < (a.valid_from, a.id))",
        marks(many.len())
    );
    let pairs: Vec<(i64, i64)> = tx
        .prepare(&sql)?
        .query_map(params_from_iter(many), |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (keep, gone) in &pairs {
        tx.execute("UPDATE OR IGNORE evidence SET fact = ? WHERE fact = ?", [keep, gone])?;
        tx.execute("DELETE FROM facts WHERE id = ?", [gone])?;
    }
    tx.commit()?;
    Ok(pairs.len())
}

// ---- reviewing chats for facts ----

/// The names the graph uses most in a project, so new facts reuse them.
pub fn names_in(store: &Store, project: &str, vis: i64) -> Result<Vec<String>> {
    let mut stmt = store.db.prepare(&format!(
        "SELECT e.name || ' (' || e.kind || ')' FROM entities e JOIN mentions m ON m.entity = e.id JOIN docs d ON d.id = m.doc
          WHERE e.found = 0 AND d.project = ?2 AND {SEEN} GROUP BY e.id ORDER BY count(*) DESC LIMIT 60"
    ))?;
    let names = stmt.query_map(params![vis, project], |r| r.get(0))?;
    Ok(names.collect::<rusqlite::Result<_>>()?)
}

/// The next chat whose turns nobody has read for facts, with the names the graph already uses.
pub fn next_review(store: &Store, projects: &[String], done: Option<(&str, i64)>, vis: i64) -> Result<Value> {
    let db = &store.db;
    if let Some((session, through)) = done {
        db.execute(
            "INSERT INTO reviewed VALUES (?, ?) ON CONFLICT DO UPDATE SET doc = max(doc, excluded.doc)",
            params![session, through],
        )?;
    }
    let scope = if projects.is_empty() {
        String::new()
    } else {
        format!("AND d.project IN ({})", marks(projects.len()))
    };
    let sql = format!(
        "SELECT d.session, count(*) FROM docs d LEFT JOIN reviewed r ON r.session = d.session
          WHERE d.kind = 'conversation' AND d.role IN ('user', 'assistant') AND d.session IS NOT NULL AND d.vis <= ? AND d.id > ifnull(r.doc, 0) {scope}
          GROUP BY d.session HAVING count(*) >= 4 AND sum(d.role = 'user') >= 1 ORDER BY max(d.ts) DESC"
    );
    let args: Vec<rusqlite::types::Value> = std::iter::once(vis.into())
        .chain(projects.iter().cloned().map(Into::into))
        .collect();
    let mut stmt = db.prepare(&sql)?;
    let waiting: Vec<(String, i64)> = stmt
        .query_map(params_from_iter(args), |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let Some((session, _)) = waiting.first() else {
        return Ok(json!({"chats_waiting": 0, "note": "Every chat has been read for facts."}));
    };
    let mut stmt = db.prepare(
        "SELECT d.id, d.ts, d.role, d.text, d.project FROM docs d LEFT JOIN reviewed r ON r.session = d.session
          WHERE d.session = ? AND d.kind = 'conversation' AND d.role IN ('user', 'assistant') AND d.vis <= ? AND d.id > ifnull(r.doc, 0) ORDER BY d.id",
    )?;
    let mut rows = stmt.query(params![session, vis])?;
    let (mut turns, mut used, mut through, mut project) = (Vec::new(), 0, 0, String::new());
    while let Some(r) = rows.next()? {
        let (role, text): (String, String) = (r.get(2)?, r.get(3)?);
        // People state decisions; replies mostly repeat them at length.
        let shown = excerpt(&text, None, if role == "user" { 1500 } else { 500 });
        used += shown.len();
        if used > 30_000 && !turns.is_empty() {
            break;
        }
        through = r.get(0)?;
        project = r.get(4)?;
        turns.push(json!({"id": through, "ts": r.get::<_, Option<String>>(1)?, "role": role, "text": shown}));
    }
    let names = names_in(store, &project, vis)?;
    Ok(json!({
        "chats_waiting": waiting.len(), "project": project, "known_names": names, "turns": turns,
        "done": {"chat": session, "through": through},
        "next": "Record what will still matter in a month with memory_remember, then call memory_review with this done value. Most turns hold no such fact; skipping a chat is normal.",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::readers::{Marker, Parsed, Reader, Row, Source};
    use crate::store::{OPEN, PRIVATE};

    struct World {
        store: Store,
        n: usize,
    }

    impl World {
        fn new() -> World {
            World {
                store: Store::open(std::path::Path::new(":memory:")).unwrap(),
                n: 0,
            }
        }

        fn say(&mut self, session: &str, day: &str, text: &str) -> i64 {
            self.n += 1;
            let row = Row {
                source: "transcript",
                agent: "claude",
                project: "H--app".into(),
                cwd: None,
                session: Some(session.into()),
                role: Some("user"),
                ts: Some(format!("{day}T10:00:00.000Z")),
                text: text.into(),
                hash: format!("h{}", self.n),
                kind: "conversation",
                tool: None,
                imported: false,
            };
            let source = Source {
                reader: Reader::Claude,
                path: format!("/{session}.jsonl").into(),
                mark: self.n.to_string(),
                copy_of: None,
            };
            let matcher = Matcher::load(&self.store.db, &[]).unwrap();
            self.store
                .write_file(
                    &source,
                    Parsed {
                        rows: vec![row],
                        markers: vec![],
                        discarded: vec![],
                    },
                    &matcher,
                )
                .unwrap();
            self.store
                .db
                .query_row("SELECT max(id) FROM docs", [], |r| r.get(0))
                .unwrap()
        }

        fn fact(&mut self, doc: i64, s: (&str, &str), relation: &str, o: (&str, &str), quote: &str) -> Result<Value> {
            remember(
                &mut self.store,
                &json!({"subject": s.0, "subject_kind": s.1, "relation": relation, "object": o.0, "object_kind": o.1, "evidence": doc, "quote": quote}),
                OPEN,
            )
        }

        fn about(&self, name: &str, at: Option<&str>) -> Value {
            about(&self.store, &json!(name), None, &[], at, OPEN).unwrap()
        }
    }

    fn says(list: &Value) -> Vec<&str> {
        list.as_array()
            .into_iter()
            .flatten()
            .filter_map(|f| f["says"].as_str())
            .collect()
    }

    const BILLING: (&str, &str) = ("Billing", "service");

    #[test]
    fn a_move_keeps_old_and_new_answers_apart() {
        let mut w = World::new();
        let a = w.say("s1", "2026-01-10", "Billing runs on AWS for now.");
        let b = w.say("s2", "2026-06-01", "We moved Billing to GCP today.");
        // Recorded newest first: the order of discovery must not matter.
        w.fact(
            b,
            BILLING,
            "hosted_on",
            ("GCP", "technology"),
            "We moved Billing to GCP",
        )
        .unwrap();
        w.fact(a, BILLING, "hosted_on", ("AWS", "technology"), "Billing runs on AWS")
            .unwrap();
        let now = w.about("billing", None);
        assert_eq!(says(&now["true_then"]), ["Billing hosted_on GCP"]);
        assert_eq!(says(&now["no_longer_true"]), ["Billing hosted_on AWS"]);
        assert_eq!(now["no_longer_true"][0]["to"], "2026-06-01T10:00:00.000Z");
        assert_eq!(
            says(&w.about("Billing", Some("2026-03"))["true_then"]),
            ["Billing hosted_on AWS"]
        );
        // Without the turn that said GCP there is no GCP fact, and AWS never ended.
        w.store.remove(&[b]).unwrap();
        assert_eq!(says(&w.about("Billing", None)["true_then"]), ["Billing hosted_on AWS"]);
        assert!(find_one(&w.store.db, &json!("GCP"), None, &[], OPEN).is_err());
    }

    #[test]
    fn a_fact_needs_a_real_quote_that_names_it() {
        let mut w = World::new();
        let d = w.say("s1", "2026-01-10", "Ahmed owns Billing.\nHe has since May, I think.");
        let mut fail = |quote: &str| {
            w.fact(d, ("Ahmed", "person"), "owns", BILLING, quote)
                .unwrap_err()
                .to_string()
        };
        assert!(fail("Ahmed owns the Billing service").contains("does not contain"));
        assert!(fail("He has since May").contains("neither side"));
        assert!(
            w.fact(d, ("Ahmed", "person"), "likes", BILLING, "Ahmed owns Billing")
                .unwrap_err()
                .to_string()
                .contains("no relation")
        );
        let left: i64 = w
            .store
            .db
            .query_row("SELECT count(*) FROM entities", [], |r| r.get(0))
            .unwrap();
        assert_eq!(left, 0, "a refused fact leaves nothing behind");
        w.fact(d, ("Ahmed", "person"), "owns", BILLING, "Ahmed owns Billing. He has")
            .unwrap();
    }

    #[test]
    fn close_names_are_offered_not_duplicated() {
        let mut w = World::new();
        let d = w.say(
            "s1",
            "2026-01-10",
            "Ahmed owns the billing service, and Sara works on Billing-Service too",
        );
        w.fact(
            d,
            ("Ahmed", "person"),
            "owns",
            ("billing service", "service"),
            "Ahmed owns the billing service",
        )
        .unwrap();
        w.fact(
            d,
            ("Sara", "person"),
            "works_on",
            ("Billing-Service", "service"),
            "Sara works on Billing-Service",
        )
        .unwrap();
        let e = w
            .fact(
                d,
                ("Sara", "person"),
                "works_on",
                ("billing", "service"),
                "Sara works on Billing",
            )
            .unwrap_err();
        assert!(e.to_string().contains("close to: billing service"), "{e}");
        let services: i64 = w
            .store
            .db
            .query_row("SELECT count(*) FROM entities WHERE kind = 'service'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(services, 1);
    }

    #[test]
    fn multi_step_questions_come_with_their_reasons() {
        let mut w = World::new();
        let a = w.say("s1", "2026-01-10", "Ahmed owns Ledger");
        let b = w.say(
            "s2",
            "2026-02-10",
            "Checkout depends on Ledger, and Payroll depends on Ledger",
        );
        w.fact(
            a,
            ("Ledger", "service"),
            "owned_by",
            ("Ahmed", "person"),
            "Ahmed owns Ledger",
        )
        .unwrap();
        w.fact(
            b,
            ("Checkout", "project"),
            "depends_on",
            ("Ledger", "service"),
            "Checkout depends on Ledger",
        )
        .unwrap();
        w.fact(
            b,
            ("Payroll", "project"),
            "depends_on",
            ("Ledger", "service"),
            "Payroll depends on Ledger",
        )
        .unwrap();
        let steps = ["owns".to_owned(), "required_by".to_owned()];
        let got = follow(&w.store, &json!("Ahmed"), &steps, None, OPEN).unwrap();
        assert_eq!(got["found"], 2);
        assert_eq!(says(&got["results"][0]["because"])[0], "Ahmed owns Ledger");
        let p = path(&w.store, &json!("Ahmed"), &json!("Payroll"), None, 4, OPEN).unwrap();
        assert_eq!(says(&p["paths"][0]), ["Ahmed owns Ledger", "Payroll depends_on Ledger"]);
        assert_eq!(
            follow(&w.store, &json!("Ahmed"), &steps, Some("2026-01-20"), OPEN).unwrap()["found"],
            0
        );
    }

    #[test]
    fn private_turns_do_not_leak_through_the_graph() {
        let mut w = World::new();
        let d = w.say("s1", "2026-01-10", "Omar works for Acme");
        w.fact(
            d,
            ("Omar", "person"),
            "works_for",
            ("Acme", "organization"),
            "Omar works for Acme",
        )
        .unwrap();
        let source = Source {
            reader: Reader::Claude,
            path: "/s1.jsonl".into(),
            mark: "x".into(),
            copy_of: None,
        };
        let marker = Marker {
            session: "s1".into(),
            ts: "2026-01-10T10:00:05.000Z".into(),
            action: "start".into(),
        };
        w.store
            .write_file(
                &source,
                Parsed {
                    rows: vec![],
                    markers: vec![marker],
                    discarded: vec![],
                },
                &Matcher::default(),
            )
            .unwrap();
        assert!(
            about(&w.store, &json!("Omar"), None, &[], None, OPEN)
                .unwrap_err()
                .to_string()
                .contains("nothing named")
        );
        assert!(facts_for(&w.store, "where does omar work", OPEN, 8).unwrap().is_empty());
        assert_eq!(
            says(&about(&w.store, &json!("Omar"), None, &[], None, PRIVATE).unwrap()["true_then"]).len(),
            1
        );
    }

    #[test]
    fn retract_and_merge_repair_the_timeline() {
        let mut w = World::new();
        let a = w.say("s1", "2026-01-10", "Billing runs on AWS. Billing runs on Azure.");
        w.fact(a, BILLING, "hosted_on", ("AWS", "technology"), "Billing runs on AWS")
            .unwrap();
        let b = w.say(
            "s2",
            "2026-02-10",
            "Billing runs on Azure now. Amazon Cloud hosts Ledger",
        );
        let azure = w
            .fact(
                b,
                BILLING,
                "hosted_on",
                ("Azure", "technology"),
                "Billing runs on Azure",
            )
            .unwrap();
        assert_eq!(says(&azure["ended_by_this"]), ["Billing hosted_on AWS"]);
        correct(&mut w.store, &json!({"action": "retract", "fact": azure["fact"]}), OPEN).unwrap();
        assert_eq!(says(&w.about("Billing", None)["true_then"]), ["Billing hosted_on AWS"]);
        w.fact(
            b,
            ("Amazon Cloud", "technology"),
            "hosts",
            ("Ledger", "service"),
            "Amazon Cloud hosts Ledger",
        )
        .unwrap();
        correct(
            &mut w.store,
            &json!({"action": "merge", "entity": "AWS", "into_it": "Amazon Cloud"}),
            OPEN,
        )
        .unwrap();
        assert_eq!(
            says(&w.about("amazon cloud", None)["true_then"]),
            ["Billing hosted_on AWS", "Ledger hosted_on AWS"]
        );
    }

    #[test]
    fn names_link_old_and_new_turns() {
        let mut w = World::new();
        w.say("s0", "2026-01-01", "Is Ledger slow? See src/main.rs");
        let d = w.say("s1", "2026-01-10", "Ahmed owns Ledger");
        w.fact(
            d,
            ("Ahmed", "person"),
            "owns",
            ("Ledger", "service"),
            "Ahmed owns Ledger",
        )
        .unwrap();
        w.say("s2", "2026-01-12", "ledger is fine again; ledgers in general are not");
        assert_eq!(w.about("Ledger", None)["mentions"]["turns"], 3);
        assert_eq!(w.about("main.rs", None)["kind"], "file");
    }
}

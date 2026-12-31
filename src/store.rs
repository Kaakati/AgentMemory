//! The one database: turns, keyword index, vectors, privacy rules and the graph's tables.

use crate::distill;
use crate::encoder::DIM;
use crate::graph;
use crate::guard;
use crate::learned;
use crate::readers::{IMPORTED_TOOL, Marker, Parsed, Row, Source};
use crate::text::{self, passages};
use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params, params_from_iter, types::Value as Sql};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// `docs.vis`: who may see a row. A reader passes the highest level it is allowed.
pub const OPEN: i64 = 0;
pub const PRIVATE: i64 = 1;
pub const HIDDEN: i64 = 2;
/// With fewer messages than this to look in, a keyword search lists them first.
const FEW: i64 = 20_000;

const SCHEMA_VERSION: i64 = 1;
const SCHEMA: &str = "
CREATE TABLE docs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL UNIQUE, source TEXT NOT NULL, agent TEXT NOT NULL,
  project TEXT NOT NULL, session TEXT, role TEXT, ts TEXT, path TEXT NOT NULL, kind TEXT NOT NULL, tool TEXT,
  text TEXT NOT NULL, vis INTEGER NOT NULL DEFAULT 0);
CREATE INDEX docs_project ON docs(project, ts);
CREATE INDEX docs_ts ON docs(ts);
CREATE INDEX docs_session ON docs(session, ts);
CREATE INDEX docs_path ON docs(path);
CREATE INDEX docs_vis ON docs(vis) WHERE vis > 0;
CREATE TABLE chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  text TEXT NOT NULL, tool INTEGER NOT NULL DEFAULT 0, embedded INTEGER NOT NULL DEFAULT 0);
CREATE INDEX chunks_doc ON chunks(doc);
CREATE INDEX chunks_waiting ON chunks(tool, id) WHERE embedded = 0;
CREATE VIRTUAL TABLE fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61');
INSERT INTO fts(fts, rank) VALUES('secure-delete', 1);
CREATE TRIGGER chunks_added AFTER INSERT ON chunks BEGIN
  INSERT INTO fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER chunks_gone AFTER DELETE ON chunks BEGIN
  INSERT INTO fts(fts, rowid, text) VALUES ('delete', old.id, old.text); END;
-- One bit per dimension finds candidates in memory; the full int8 vector then settles their order.
CREATE TABLE bits(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, chunk INTEGER NOT NULL UNIQUE REFERENCES chunks(id) ON DELETE CASCADE,
  doc INTEGER NOT NULL, lane INTEGER NOT NULL, b BLOB NOT NULL);
CREATE TABLE vecs(chunk INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE, v BLOB NOT NULL);
CREATE TABLE files(path TEXT PRIMARY KEY, mark TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE roots(project TEXT PRIMARY KEY, folder TEXT NOT NULL) WITHOUT ROWID;
-- hidden (turn hash), private_turn (hash), private_session, private_project, forgotten (session), removed (hash)
CREATE TABLE rules(kind TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(kind, value)) WITHOUT ROWID;
CREATE TABLE marks(session TEXT NOT NULL, ts TEXT NOT NULL, action TEXT NOT NULL, PRIMARY KEY(session, ts, action)) WITHOUT ROWID;
CREATE TABLE spans(session TEXT NOT NULL, from_ts TEXT NOT NULL, to_ts TEXT NOT NULL);
CREATE INDEX spans_session ON spans(session);
";

pub struct Store {
    pub db: Connection,
    bits: RefCell<BitCache>,
}

#[derive(Default)]
struct BitCache {
    last_seq: i64,
    rows: Vec<BitRow>,
}

struct BitRow {
    chunk: i64,
    doc: i64,
    tool: bool,
    bits: [u64; DIM / 64],
}

#[derive(Clone, Debug, Default)]
pub struct Filters {
    pub projects: Vec<String>,
    pub agent: Option<String>,
    /// `memory` or `transcript`; `tool` switches to the tool-output lane.
    pub source: Option<String>,
    /// Only what the user typed, not what agents wrote.
    pub typed: bool,
    pub since: Option<String>,
    pub until: Option<String>,
    /// The highest `docs.vis` the reader may see.
    pub vis: i64,
}

impl Filters {
    pub fn tool_lane(&self) -> bool {
        self.source.as_deref() == Some("tool")
    }

    fn narrows(&self) -> bool {
        !self.projects.is_empty()
            || self.agent.is_some()
            || self.typed
            || self.since.is_some()
            || self.until.is_some()
            || self.source.as_deref().is_some_and(|s| s != "tool")
    }

    /// Conditions on `docs d`, always including visibility and the lane.
    fn sql(&self) -> (String, Vec<Sql>) {
        let mut sql = format!(
            "d.vis <= {} AND d.kind = '{}'",
            self.vis,
            if self.tool_lane() { "tool" } else { "conversation" }
        );
        let mut args: Vec<Sql> = Vec::new();
        if !self.projects.is_empty() {
            sql += &format!(" AND d.project IN ({})", marks(self.projects.len()));
            args.extend(self.projects.iter().cloned().map(Sql::from));
        }
        if self.typed {
            sql += " AND d.role = 'user'";
        }
        for (column, value) in [
            ("d.agent =", &self.agent),
            ("d.source =", &self.source),
            ("d.ts >=", &self.since),
            ("d.ts <", &self.until),
        ] {
            if let Some(v) = value {
                sql += &format!(" AND {column} ?");
                args.push(v.clone().into());
            }
        }
        (sql, args)
    }
}

pub fn marks(n: usize) -> String {
    vec!["?"; n].join(",")
}

#[derive(Clone, Debug)]
pub struct Doc {
    pub id: i64,
    pub hash: String,
    pub source: String,
    pub agent: String,
    pub project: String,
    pub session: Option<String>,
    pub role: Option<String>,
    pub ts: Option<String>,
    pub path: String,
    pub kind: String,
    pub text: String,
}

const DOC: &str = "d.id, d.hash, d.source, d.agent, d.project, d.session, d.role, d.ts, d.path, d.kind, d.text";

fn doc(r: &rusqlite::Row) -> rusqlite::Result<Doc> {
    Ok(Doc {
        id: r.get(0)?,
        hash: r.get(1)?,
        source: r.get(2)?,
        agent: r.get(3)?,
        project: r.get(4)?,
        session: r.get(5)?,
        role: r.get(6)?,
        ts: r.get(7)?,
        path: r.get(8)?,
        kind: r.get(9)?,
        text: r.get(10)?,
    })
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Written {
    pub added: usize,
    pub replaced: usize,
    pub discarded: usize,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        let mut db = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        db.busy_timeout(std::time::Duration::from_secs(20))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.pragma_update(None, "synchronous", "NORMAL")?;
        db.pragma_update(None, "foreign_keys", true)?;
        // Removed text must not linger in free pages.
        db.pragma_update(None, "secure_delete", true)?;
        db.set_prepared_statement_cache_capacity(128);
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let version: i64 = tx.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        match version {
            0 => {
                tx.execute_batch(SCHEMA)?;
                tx.execute_batch(graph::SCHEMA)?;
                tx.execute_batch(learned::SCHEMA)?;
                tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
            }
            SCHEMA_VERSION => {}
            newer => bail!(
                "{} has schema {newer}; this agentmemory reads {SCHEMA_VERSION}. Update agentmemory.",
                path.display()
            ),
        }
        tx.execute_batch(guard::SCHEMA)?;
        tx.execute_batch(distill::SCHEMA)?;
        tx.commit()?;
        Ok(Store {
            db,
            bits: RefCell::default(),
        })
    }

    // ---- indexing ----

    pub fn file_marks(&self) -> Result<HashMap<String, String>> {
        let mut stmt = self.db.prepare("SELECT path, mark FROM files")?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Stores one file's rows in one transaction, so a crash leaves it either read or unread.
    pub fn write_file(&mut self, source: &Source, parsed: Parsed, matcher: &graph::Matcher) -> Result<Written> {
        let path = source.key();
        let tx = self
            .db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut done = Written::default();
        let mut sessions: HashSet<String> = HashSet::new();
        let mut added = Vec::new();
        {
            let mut barred = tx.prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM rules WHERE kind = 'removed' AND value = ?1)
                     OR EXISTS(SELECT 1 FROM rules WHERE kind = 'forgotten' AND value = ?2)",
            )?;
            let mut insert = tx.prepare_cached(
                "INSERT INTO docs(hash, source, agent, project, session, role, ts, path, kind, tool, text)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(hash) DO NOTHING",
            )?;
            // Reading a chat again can correct who said a message, and when.
            let mut correct = tx.prepare_cached(
                "UPDATE docs SET role = ?3, ts = ?4 WHERE hash = ?1 AND session = ?2 AND (role IS NOT ?3 OR ts IS NOT ?4) RETURNING id",
            )?;
            let mut root = tx.prepare_cached("INSERT INTO roots VALUES (?, ?) ON CONFLICT DO NOTHING")?;
            let copy_of = match &source.copy_of {
                Some(original) if is_known(&tx, original)? => Some(original.as_str()),
                _ => None,
            };
            let mut unwanted = parsed.discarded.clone();
            if source.copy_of.is_some() {
                unwanted.extend(copied(&tx, &parsed.rows, copy_of)?);
            }
            done.discarded = discard(&tx, &unwanted, copy_of)?;
            if done.discarded > 0 {
                graph::drop_unproven(&tx)?;
            }
            for r in parsed.rows.iter().filter(|r| !r.imported || copy_of.is_none()) {
                if barred.query_row(params![r.hash, r.session], |q| q.get(0))? {
                    continue;
                }
                let new = insert.execute(params![
                    r.hash, r.source, r.agent, r.project, r.session, r.role, r.ts, path, r.kind, r.tool, r.text
                ])?;
                if new == 0 {
                    if let Some(id) = correct
                        .query_row(params![r.hash, r.session, r.role, r.ts], |q| q.get::<_, i64>(0))
                        .optional()?
                    {
                        sessions.extend(r.session.clone());
                        if r.role != Some("user") {
                            tx.execute("UPDATE distilled SET by_user = 0 WHERE turn = ?", [id])?;
                        }
                    }
                    continue;
                }
                let id = tx.last_insert_rowid();
                done.added += 1;
                added.push((id, r));
                sessions.extend(r.session.clone());
                if matches!(r.kind, "conversation" | "tool") {
                    index_text(&tx, id, &r.text, r.kind == "tool")?;
                }
                if let Some(cwd) = &r.cwd
                    && text::project_key(cwd) == r.project
                {
                    root.execute(params![r.project, cwd])?;
                }
                if r.kind == "conversation" {
                    let head = &r.text[..r.text.floor_char_boundary(50_000)];
                    matcher.link(&tx, id, &r.project, head, r.cwd.as_deref())?;
                }
            }
        }
        for m in &parsed.markers {
            let Marker { session, ts, action } = m;
            tx.execute(
                "INSERT OR IGNORE INTO marks VALUES (?, ?, ?)",
                params![session, ts, action],
            )?;
            sessions.insert(session.clone());
        }
        if source.mirrors() {
            done.replaced = replace_notes(&tx, &path, &parsed)?;
        }
        for s in &sessions {
            set_spans(&tx, s)?;
            set_visibility(&tx, "session = ?", [s])?;
        }
        if source.mirrors() {
            set_visibility(&tx, "path = ?", [&path])?;
        }
        tx.execute(
            "INSERT INTO files VALUES (?, ?) ON CONFLICT DO UPDATE SET mark = excluded.mark",
            params![path, source.mark],
        )?;
        tx.commit()?;
        Ok(done)
    }

    /// Clears what deleted messages left in the keyword index.
    pub fn tidy_index(&self) -> Result<()> {
        self.db.execute("INSERT INTO fts(fts) VALUES('optimize')", [])?;
        Ok(())
    }

    /// Drops notes whose file is gone. A folder that cannot be seen right now keeps its notes.
    pub fn drop_missing_notes(&mut self, seen: &HashSet<String>) -> Result<usize> {
        let paths: Vec<String> = {
            let mut stmt = self
                .db
                .prepare("SELECT DISTINCT path FROM docs WHERE source = 'memory' AND agent <> 'learned'")?;
            stmt.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?
        };
        let mut dropped = 0;
        for path in paths.iter().filter(|p| !seen.contains(*p)) {
            let folder_visible = Path::new(path).parent().is_some_and(Path::is_dir);
            if folder_visible {
                let tx = self.db.transaction()?;
                dropped += tx.execute("DELETE FROM docs WHERE path = ? AND source = 'memory'", [path])?;
                tx.execute("DELETE FROM files WHERE path = ?", [path])?;
                graph::drop_unproven(&tx)?;
                tx.commit()?;
            }
        }
        Ok(dropped)
    }

    pub fn waiting(&self) -> Result<i64> {
        Ok(self
            .db
            .query_row("SELECT count(*) FROM chunks WHERE embedded = 0", [], |r| r.get(0))?)
    }

    /// Passages without a vector, conversation before tool output. Half come from each end of the queue: the front
    /// holds the newest chats of the first index, the back holds what was said since.
    pub fn waiting_chunks(&self, limit: usize) -> Result<Vec<(i64, String)>> {
        let mut out = std::collections::BTreeMap::new();
        for tool in [0, 1] {
            for order in ["DESC", "ASC"] {
                let sql =
                    format!("SELECT id, text FROM chunks WHERE embedded = 0 AND tool = ? ORDER BY id {order} LIMIT ?");
                let mut stmt = self.db.prepare_cached(&sql)?;
                let rows = stmt.query_map([tool, limit as i64 / 2], |r| Ok((r.get(0)?, r.get(1)?)))?;
                for row in rows {
                    let (id, text): (i64, String) = row?;
                    out.insert(id, text);
                }
            }
            if !out.is_empty() {
                break;
            }
        }
        Ok(out.into_iter().collect())
    }

    pub fn waiting_of(&self, doc: i64) -> Result<Vec<(i64, String)>> {
        let mut stmt = self
            .db
            .prepare_cached("SELECT id, text FROM chunks WHERE doc = ? AND embedded = 0")?;
        Ok(stmt
            .query_map([doc], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn save_vectors(&mut self, vectors: &[(i64, Vec<f32>)]) -> Result<()> {
        let tx = self
            .db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        {
            // The passage may have been removed while it was being embedded.
            let mut flag = tx.prepare_cached("UPDATE chunks SET embedded = 1 WHERE id = ? AND embedded = 0")?;
            let mut bit = tx.prepare_cached(
                "INSERT INTO bits(chunk, doc, lane, b) SELECT id, doc, tool, ?2 FROM chunks WHERE id = ?1",
            )?;
            let mut vec = tx.prepare_cached("INSERT INTO vecs VALUES (?, ?)")?;
            for (chunk, v) in vectors {
                if flag.execute([chunk])? == 1 {
                    bit.execute(params![
                        chunk,
                        to_bits(v).iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()
                    ])?;
                    vec.execute(params![chunk, quantize(v)])?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    // ---- retrieval ----

    fn refresh_bits(&self) -> Result<()> {
        let mut cache = self.bits.borrow_mut();
        let mut stmt = self
            .db
            .prepare_cached("SELECT seq, chunk, doc, lane, b FROM bits WHERE seq > ? ORDER BY seq")?;
        let mut rows = stmt.query([cache.last_seq])?;
        while let Some(r) = rows.next()? {
            let blob = r.get_ref(4)?.as_blob()?;
            let mut bits = [0; DIM / 64];
            for (word, bytes) in bits.iter_mut().zip(blob.as_chunks::<8>().0) {
                *word = u64::from_le_bytes(*bytes);
            }
            cache.last_seq = r.get(0)?;
            cache.rows.push(BitRow {
                chunk: r.get(1)?,
                doc: r.get(2)?,
                tool: r.get(3)?,
                bits,
            });
        }
        Ok(())
    }

    /// Passages nearest in meaning, best first, as (chunk, doc).
    pub fn dense(&self, query: &[f32], k: usize, f: &Filters) -> Result<Vec<(i64, i64)>> {
        self.refresh_bits()?;
        let ids = |sql: &str, args: Vec<Sql>| -> Result<HashSet<i64>> {
            let mut stmt = self.db.prepare(sql)?;
            Ok(stmt
                .query_map(params_from_iter(args), |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?)
        };
        // A narrow filter lists the rows it allows; otherwise only the few private rows need excluding.
        let allowed = if f.narrows() {
            let (cond, args) = f.sql();
            Some(ids(&format!("SELECT d.id FROM docs d WHERE {cond}"), args)?)
        } else {
            None
        };
        let barred = ids("SELECT id FROM docs WHERE vis > 0 AND vis > ?", vec![f.vis.into()])?;
        let q = to_bits(query);
        let cache = self.bits.borrow();
        let mut near: Vec<(u32, usize)> = cache
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                r.tool == f.tool_lane()
                    && !barred.contains(&r.doc)
                    && allowed.as_ref().is_none_or(|a| a.contains(&r.doc))
            })
            .map(|(i, r)| (r.bits.iter().zip(&q).map(|(a, b)| (a ^ b).count_ones()).sum(), i))
            .collect();
        let pool = (k * 8).max(400);
        if near.len() > pool {
            near.select_nth_unstable(pool);
            near.truncate(pool);
        }
        let mut get = self.db.prepare_cached("SELECT v FROM vecs WHERE chunk = ?")?;
        let mut scored = Vec::with_capacity(near.len());
        for (_, i) in near {
            let row = &cache.rows[i];
            // Cached rows of deleted passages have no vector any more.
            let score = get
                .query_row([row.chunk], |r| Ok(cosine(query, r.get_ref(0)?.as_blob()?)))
                .optional()?;
            scored.extend(score.map(|s| (s, row.chunk, row.doc)));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(scored.into_iter().take(k).map(|(_, c, d)| (c, d)).collect())
    }

    /// Passages that share words with the query, best first, as (chunk, doc).
    pub fn sparse(&self, query: &str, k: usize, f: &Filters) -> Result<Vec<(i64, i64)>> {
        let Some(matching) = fts_query(query) else {
            return Ok(vec![]);
        };
        let (cond, args) = f.sql();
        let few = f.narrows() && {
            let sql = format!("SELECT count(*) FROM (SELECT 1 FROM docs d WHERE {cond} LIMIT {FEW})");
            let mut stmt = self.db.prepare_cached(&sql)?;
            stmt.query_row(params_from_iter(args.iter()), |r| r.get::<_, i64>(0))? < FEW
        };
        // Both give the same answer. The index sorts by rank itself, so the second stops at the last row it needs, but
        // with few messages allowed it would look up nearly every match before finding enough.
        let sql = if few {
            format!(
                "SELECT fts.rowid, (SELECT doc FROM chunks WHERE id = fts.rowid) FROM fts WHERE fts MATCH ? AND +fts.rowid IN
                  (SELECT c.id FROM docs d JOIN chunks c ON c.doc = d.id WHERE {cond}) ORDER BY fts.rank LIMIT {k}"
            )
        } else {
            format!(
                "SELECT c.id, c.doc FROM fts CROSS JOIN chunks c ON c.id = fts.rowid CROSS JOIN docs d ON d.id = c.doc
                  WHERE fts MATCH ? AND {cond} ORDER BY fts.rank LIMIT {k}"
            )
        };
        let mut stmt = self.db.prepare_cached(&sql)?;
        let args = std::iter::once(Sql::from(matching)).chain(args);
        Ok(stmt
            .query_map(params_from_iter(args), |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn chunk_text(&self, chunk: i64) -> Result<String> {
        Ok(self
            .db
            .prepare_cached("SELECT text FROM chunks WHERE id = ?")?
            .query_row([chunk], |r| r.get(0))?)
    }

    pub fn doc(&self, id: i64, vis: i64) -> Result<Option<Doc>> {
        let sql = format!("SELECT {DOC} FROM docs d WHERE d.id = ? AND d.vis <= ?");
        Ok(self.db.prepare_cached(&sql)?.query_row([id, vis], doc).optional()?)
    }

    pub fn doc_passages(&self, id: i64) -> Result<Vec<(String, Option<Vec<u8>>)>> {
        let mut stmt = self.db.prepare_cached(
            "SELECT c.text, v.v FROM chunks c LEFT JOIN vecs v ON v.chunk = c.id WHERE c.doc = ? ORDER BY c.id",
        )?;
        Ok(stmt
            .query_map([id], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// A chat in time order. `typed` keeps only what the person wrote.
    pub fn session(&self, session: &str, vis: i64, typed: bool, tools: bool) -> Result<Vec<(i64, String)>> {
        let sql = format!(
            "SELECT id, ts FROM docs WHERE session = ? AND ts IS NOT NULL AND vis <= ? AND kind IN ('conversation'{}){} ORDER BY ts, id",
            if tools { ", 'tool'" } else { "" },
            if typed { " AND role = 'user'" } else { "" },
        );
        let mut stmt = self.db.prepare_cached(&sql)?;
        Ok(stmt
            .query_map(params![session, vis], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// Latest chat of a project before now, leaving out the one that is just starting.
    pub fn last_session(&self, projects: &[String], vis: i64, except: Option<&str>) -> Result<Option<String>> {
        let sql = format!(
            "SELECT session FROM docs WHERE project IN ({}) AND kind = 'conversation' AND role = 'user' AND session IS NOT NULL
                AND vis <= {vis} AND session IS NOT ? ORDER BY ts DESC LIMIT 1",
            marks(projects.len())
        );
        let args = projects.iter().map(String::as_str).map(Some).chain([except]);
        Ok(self
            .db
            .query_row(&sql, params_from_iter(args), |r| r.get(0))
            .optional()?)
    }

    /// Turns whose text holds `needle`, oldest first, with how many there are in all.
    pub fn discussions(&self, projects: &[String], needle: &str, vis: i64, limit: usize) -> Result<(i64, Vec<Doc>)> {
        let like = format!(
            "%{}%",
            needle.replace('\\', r"\\").replace('%', r"\%").replace('_', r"\_")
        );
        let scope = if projects.is_empty() {
            String::new()
        } else {
            format!("AND d.project IN ({})", marks(projects.len()))
        };
        let cond = format!(
            "FROM docs d WHERE d.text LIKE ? ESCAPE '\\' AND d.kind = 'conversation' AND d.vis <= {vis} {scope}"
        );
        let args = || std::iter::once(like.as_str()).chain(projects.iter().map(String::as_str));
        let total = self
            .db
            .query_row(&format!("SELECT count(*) {cond}"), params_from_iter(args()), |r| {
                r.get(0)
            })?;
        let mut stmt = self.db.prepare(&format!(
            "SELECT {DOC} {cond} ORDER BY d.ts IS NULL, d.ts DESC LIMIT {limit}"
        ))?;
        let mut rows: Vec<Doc> = stmt
            .query_map(params_from_iter(args()), doc)?
            .collect::<rusqlite::Result<_>>()?;
        rows.reverse();
        Ok((total, rows))
    }

    /// A project's key as it is already stored. Windows folders can be opened as `H:\Code` and as `h:\code`.
    pub fn spelled(&self, key: &str) -> Result<String> {
        let sql = "SELECT project FROM docs WHERE project = ? COLLATE NOCASE LIMIT 1";
        let known = self.db.query_row(sql, [key], |r| r.get(0)).optional()?;
        Ok(known.unwrap_or_else(|| key.to_owned()))
    }

    /// Project keys for a name: exact, with worktrees and dot folders inside it, or the folder's last part.
    pub fn projects(&self, name: &str, vis: i64) -> Result<Vec<String>> {
        let mut stmt = self
            .db
            .prepare("SELECT DISTINCT project FROM docs WHERE vis <= ? ORDER BY project")?;
        let known: Vec<String> = stmt.query_map([vis], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        let want = text::project_key(name).to_lowercase();
        let inside = |key: &str, parent: &str| key == parent || key.starts_with(&format!("{parent}--"));
        let pick = |test: &dyn Fn(&str) -> bool| -> Vec<String> {
            known.iter().filter(|k| test(&k.to_lowercase())).cloned().collect()
        };
        let mut found = pick(&|k| inside(k, &want));
        if found.is_empty() {
            let suffix = format!("-{want}");
            let named: Vec<String> = pick(&|k| k.ends_with(&suffix))
                .iter()
                .map(|k| k.to_lowercase())
                .collect();
            found = pick(&|k| named.iter().any(|n| inside(k, n)));
        }
        if found.is_empty() {
            let near: Vec<_> = known
                .iter()
                .filter(|k| k.to_lowercase().contains(&want))
                .take(10)
                .cloned()
                .collect();
            bail!(
                "no project {name:?}; {}",
                if near.is_empty() {
                    "memory_stats lists them".into()
                } else {
                    format!("did you mean {}?", near.join(", "))
                }
            );
        }
        Ok(found)
    }

    pub fn root(&self, project: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row(
                "SELECT folder FROM roots WHERE project = ? COLLATE NOCASE",
                [project],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn meta(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row("SELECT value FROM meta WHERE key = ?", [key], |r| r.get(0))
            .optional()?)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.db.execute(
            "INSERT INTO meta VALUES (?, ?) ON CONFLICT DO UPDATE SET value = excluded.value",
            [key, value],
        )?;
        Ok(())
    }

    // ---- privacy and removal ----

    /// Adds or drops a rule and applies it to every stored row at once.
    pub fn set_rule(&mut self, kind: &str, value: &str, on: bool) -> Result<usize> {
        let tx = self
            .db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let sql = if on {
            "INSERT OR IGNORE INTO rules VALUES (?, ?)"
        } else {
            "DELETE FROM rules WHERE kind = ? AND value = ?"
        };
        tx.execute(sql, [kind, value])?;
        let changed = match kind {
            "hidden" | "private_turn" => set_visibility(&tx, "hash = ?", [value])?,
            "private_session" => set_visibility(&tx, "session = ?", [value])?,
            _ => set_visibility(&tx, "?1 = ?1", [value])?,
        };
        tx.commit()?;
        Ok(changed)
    }

    pub fn is_private_project(&self, project: &str) -> Result<bool> {
        let sql = format!("SELECT {}", PRIVATE_PROJECT.replace("docs.project", "?1"));
        Ok(self.db.query_row(&sql, [project], |r| r.get(0))?)
    }

    /// Deletes turns for good. Their hashes stay, so the next sweep does not bring them back.
    pub fn remove(&mut self, ids: &[i64]) -> Result<usize> {
        self.delete("id", ids.iter().map(|&i| i.into()).collect())
    }

    /// Deletes a whole chat, and everything it goes on to say.
    pub fn forget(&mut self, session: &str) -> Result<usize> {
        self.db
            .execute("INSERT OR IGNORE INTO rules VALUES ('forgotten', ?)", [session])?;
        self.db.execute("DELETE FROM marks WHERE session = ?", [session])?;
        self.db.execute("DELETE FROM spans WHERE session = ?", [session])?;
        self.delete("session", vec![session.to_owned().into()])
    }

    fn delete(&mut self, column: &str, values: Vec<Sql>) -> Result<usize> {
        let tx = self
            .db
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let cond = format!("{column} IN ({})", marks(values.len()));
        tx.execute(
            &format!("INSERT OR IGNORE INTO rules SELECT 'removed', hash FROM docs WHERE {cond}"),
            params_from_iter(&values),
        )?;
        let gone = tx.execute(&format!("DELETE FROM docs WHERE {cond}"), params_from_iter(&values))?;
        graph::drop_unproven(&tx)?;
        tx.commit()?;
        // The write-ahead log holds old pages until it is emptied.
        self.db.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
        Ok(gone)
    }
}

/// Whether a chat was read before, or is there to be read.
fn is_known(db: &Connection, path: &str) -> Result<bool> {
    let read = db.query_row("SELECT EXISTS(SELECT 1 FROM files WHERE path = ?)", [path], |r| {
        r.get(0)
    })?;
    Ok(read || Path::new(path).is_file())
}

/// Where other tables name the message they rest on.
const RESTS_ON: [(&str, &str); 5] = [
    ("evidence", "doc"),
    ("distilled", "turn"),
    ("proposals", "turn"),
    ("corrections", "doc"),
    ("guards", "evidence"),
];

/// The stored messages that an imported chat can do without: tool output, and with the `original` at hand also what
/// both hold. Importing a chat again can replace its file, so this looks at more than the file now shows.
fn copied(db: &Connection, rows: &[Row], original: Option<&str>) -> Result<HashSet<String>> {
    let Some(session) = rows.iter().find_map(|r| r.session.as_ref()) else {
        return Ok(HashSet::new());
    };
    let mut stmt = db.prepare_cached(
        "SELECT hash FROM docs WHERE session = ?1 AND (substr(text, 1, length(?3)) = ?3 OR text IN (SELECT text FROM docs WHERE path = ?2))",
    )?;
    let mut found: HashSet<String> = stmt
        .query_map(params![session, original, IMPORTED_TOOL], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for r in rows {
        if !r.imported {
            found.remove(&r.hash);
        } else if original.is_some() {
            found.insert(r.hash.clone());
        }
    }
    Ok(found)
}

/// Deletes messages that should not have been stored. What rests on a copy moves to the same message in the `original`.
fn discard<'a>(db: &Connection, hashes: impl IntoIterator<Item = &'a String>, original: Option<&str>) -> Result<usize> {
    let mut find = db.prepare_cached("SELECT id FROM docs WHERE hash = ?")?;
    let mut ids = Vec::new();
    for hash in hashes {
        ids.extend(find.query_row([hash], |r| r.get::<_, i64>(0)).optional()?);
    }
    if ids.is_empty() {
        return Ok(0);
    }
    let mut twin = db.prepare_cached(
        "SELECT o.id, o.text FROM docs c JOIN docs o ON o.path = ?2 WHERE c.id = ?1
            AND (o.text = c.text OR o.text = trim(replace(c.text, '[external unsupported block: image]', ''), char(10) || ' ')) LIMIT 1",
    )?;
    let used = RESTS_ON.map(|(table, column)| format!("EXISTS(SELECT 1 FROM {table} WHERE {column} = ?1)"));
    let mut used = db.prepare_cached(&format!("SELECT {}", used.join(" OR ")))?;
    // Wiping every word from the keyword index takes 16 times as long, and would lock out other sessions for minutes.
    // That is for text somebody wants gone. This text is only in the way.
    db.execute("INSERT INTO fts(fts, rank) VALUES('secure-delete', 0)", [])?;
    for &id in &ids {
        if let Some(original) = original
            && used.query_row([id], |r| r.get(0))?
            && let Some((twin, text)) = twin
                .query_row(params![id, original], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
                })
                .optional()?
        {
            for (table, column) in RESTS_ON {
                db.execute(
                    &format!("UPDATE OR IGNORE {table} SET {column} = ?2 WHERE {column} = ?1"),
                    [id, twin],
                )?;
            }
            if text::by_an_agent(&text) {
                db.execute("UPDATE distilled SET by_user = 0 WHERE turn = ?", [twin])?;
            }
        }
        db.execute("DELETE FROM docs WHERE id = ?", [id])?;
    }
    db.execute("INSERT INTO fts(fts, rank) VALUES('secure-delete', 1)", [])?;
    Ok(ids.len())
}

const PRIVATE_PROJECT: &str = "EXISTS(SELECT 1 FROM rules r WHERE r.kind = 'private_project'
   AND (lower(docs.project) = lower(r.value) OR lower(substr(docs.project, 1, length(r.value) + 1)) = lower(r.value) || '-'))";

/// Cuts a text into passages for the keyword index and the embedding queue.
pub fn index_text(db: &Connection, doc: i64, text: &str, tool: bool) -> Result<()> {
    let mut insert = db.prepare_cached("INSERT INTO chunks(doc, text, tool) VALUES (?, ?, ?)")?;
    for piece in passages(text) {
        insert.execute(params![doc, piece, tool])?;
    }
    Ok(())
}

pub fn set_visibility<P: rusqlite::Params>(db: &Connection, scope: &str, args: P) -> Result<usize> {
    let vis = format!(
        "CASE WHEN EXISTS(SELECT 1 FROM rules r WHERE r.kind = 'hidden' AND r.value = docs.hash) THEN {HIDDEN}
              WHEN EXISTS(SELECT 1 FROM rules r WHERE (r.kind = 'private_turn' AND r.value = docs.hash) OR (r.kind = 'private_session' AND r.value = docs.session))
                OR {PRIVATE_PROJECT}
                OR EXISTS(SELECT 1 FROM spans s WHERE s.session = docs.session AND ifnull(docs.ts, '') >= s.from_ts AND ifnull(docs.ts, '') <= s.to_ts) THEN {PRIVATE}
              ELSE {OPEN} END"
    );
    Ok(db.execute(
        &format!("UPDATE docs SET vis = {vis} WHERE {scope} AND vis <> {vis}"),
        args,
    )?)
}

/// Turns a chat's start, end and chat marks into the time ranges they cover.
fn set_spans(db: &Connection, session: &str) -> Result<()> {
    const END: &str = "~";
    let marks: Vec<(String, String)> = {
        let mut stmt = db.prepare_cached("SELECT ts, action FROM marks WHERE session = ? ORDER BY ts")?;
        stmt.query_map([session], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    if marks.is_empty() {
        return Ok(());
    }
    let mut spans: Vec<(String, String)> = Vec::new();
    let mut open: Option<String> = None;
    for (ts, action) in marks {
        match action.as_str() {
            "chat" => spans.push((String::new(), END.into())),
            "start" if open.is_none() => {
                // The message that made the agent start private mode is private too.
                let from: Option<String> = db.query_row(
                    "SELECT max(ts) FROM docs WHERE session = ? AND role = 'user' AND kind = 'conversation' AND ts <= ?",
                    [session, &ts],
                    |r| r.get(0),
                )?;
                open = Some(from.unwrap_or_default());
            }
            "end" => spans.extend(open.take().map(|from| (from, ts))),
            _ => {}
        }
    }
    spans.extend(open.map(|from| (from, END.into())));
    db.execute("DELETE FROM spans WHERE session = ?", [session])?;
    for (from, to) in spans {
        db.execute("INSERT INTO spans VALUES (?, ?, ?)", [session, &from, &to])?;
    }
    Ok(())
}

/// Removes a note's earlier versions. A fact whose quote survived the edit moves to the new version.
fn replace_notes(db: &Connection, path: &str, parsed: &Parsed) -> Result<usize> {
    let keep: Option<(i64, &str)> = match parsed.rows.first() {
        Some(r) => db
            .query_row("SELECT id FROM docs WHERE hash = ?", [&r.hash], |q| q.get(0))
            .optional()?
            .map(|id| (id, r.text.as_str())),
        None => None,
    };
    let old: Vec<i64> = {
        let mut stmt = db.prepare_cached("SELECT id FROM docs WHERE path = ? AND source = 'memory' AND id IS NOT ?")?;
        stmt.query_map(params![path, keep.map(|k| k.0)], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    for id in &old {
        if let Some((new, text)) = keep {
            graph::move_evidence(db, *id, new, text)?;
        }
        db.execute("DELETE FROM docs WHERE id = ?", [id])?;
    }
    if !old.is_empty() {
        graph::drop_unproven(db)?;
    }
    Ok(old.len())
}

fn fts_query(query: &str) -> Option<String> {
    const COMMON: [&str; 48] = [
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "had", "has", "have",
        "how", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "so", "that", "the", "their", "then",
        "there", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who", "why", "with", "you",
        "your",
    ];
    let words = text::name_words(query);
    let telling: Vec<_> = words.iter().filter(|w| !COMMON.contains(&w.as_str())).collect();
    let used = if telling.is_empty() {
        words.iter().collect()
    } else {
        telling
    };
    (!used.is_empty()).then(|| used.iter().map(|w| format!("\"{w}\"")).collect::<Vec<_>>().join(" OR "))
}

fn to_bits(v: &[f32]) -> [u64; DIM / 64] {
    let mut out = [0; DIM / 64];
    for (i, x) in v.iter().enumerate().filter(|(_, x)| **x > 0.0) {
        debug_assert!(x.is_finite());
        out[i / 64] |= 1 << (i % 64);
    }
    out
}

fn quantize(v: &[f32]) -> Vec<u8> {
    let peak = v.iter().fold(f32::MIN_POSITIVE, |m, x| m.max(x.abs()));
    v.iter().map(|x| (x / peak * 127.0).round() as i8 as u8).collect()
}

/// Cosine of a unit query against a stored vector.
pub fn cosine(query: &[f32], stored: &[u8]) -> f32 {
    let (mut dot, mut sq) = (0.0, 0.0);
    for (q, s) in query.iter().zip(stored) {
        let s = f32::from(*s as i8);
        dot += q * s;
        sq += s * s;
    }
    if sq > 0.0 { dot / sq.sqrt() } else { 0.0 }
}

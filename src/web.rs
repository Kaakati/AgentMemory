//! The web interface: a small Actix server for this machine's own browser.
//!
//! The memory holds every chat, so the server answers only on the loopback address, only to a browser that was given
//! this run's key, and never to a request that another website could have caused.

use crate::config::Config;
use crate::encoder::LocalEncoder;
use crate::store::OPEN;
use crate::tools::Session;
use crate::{distill, guard, learned};
use actix_web::cookie::{Cookie, SameSite};
use actix_web::dev::{Service, ServiceRequest, ServiceResponse};
use actix_web::http::{Method, StatusCode, header};
use actix_web::{App, HttpResponse, HttpServer, web};
use anyhow::{Context, Result, ensure};
use rusqlite::params;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const PORT: u16 = 7717;
const PAGE: i64 = 50;

/// Built from `ui/` with `npm run build`, and part of the repository so that installing needs no Node.
const INDEX: &str = include_str!("../ui/dist/index.html");
const SCRIPT: &str = include_str!("../ui/dist/app.js");
const STYLE: &str = include_str!("../ui/dist/app.css");
const ICON: &str = include_str!("../ui/dist/icon.svg");

/// What the page may do through the same functions that serve agents.
const TOOLS: [&str; 10] = [
    "memory_search",
    "memory_zoom",
    "memory_entity",
    "memory_path",
    "memory_about",
    "memory_learn",
    "memory_edit",
    "memory_unlearn",
    "memory_correct",
    "memory_config",
];

struct Shared {
    key: String,
    port: u16,
    /// Two, so that a search that loads its models does not hold up the pages.
    quick: Arc<Mutex<Session>>,
    slow: Arc<Mutex<Session>>,
}

type State = web::Data<Shared>;

fn failed(why: &str) -> HttpResponse {
    HttpResponse::BadRequest().json(json!({"error": why}))
}

/// Runs work on a session away from the threads that answer requests.
async fn with(
    session: &Arc<Mutex<Session>>,
    work: impl FnOnce(&mut Session) -> Result<Value> + Send + 'static,
) -> HttpResponse {
    let session = session.clone();
    let done = web::block(move || {
        // A panic in an earlier request must not end the interface; every write is a transaction of its own.
        let mut s = session.lock().unwrap_or_else(|e| e.into_inner());
        work(&mut s)
    })
    .await;
    let error = match done {
        Ok(Ok(v)) => return HttpResponse::Ok().json(v),
        Ok(Err(e)) => format!("{e:#}"),
        Err(_) => "this request was interrupted".into(),
    };
    failed(&error)
}

fn cookie_name(port: u16) -> String {
    // Cookies are shared between ports, so two runs need two names.
    format!("agentmemory_{port}")
}

/// Equal, without telling by its timing how much was right.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

/// Why a request is turned away, if it is.
fn refuse(req: &ServiceRequest, shared: &Shared) -> Option<(StatusCode, &'static str)> {
    let head = |name: &str| req.headers().get(name).and_then(|v| v.to_str().ok());
    let homes = [
        format!("127.0.0.1:{}", shared.port),
        format!("localhost:{}", shared.port),
    ];
    // A foreign name that was made to point here still shows in the Host header.
    if !head("host").is_some_and(|h| homes.iter().any(|a| a == h)) {
        return Some((StatusCode::FORBIDDEN, "not an address of this server"));
    }
    if !req.path().starts_with("/api/") {
        return None;
    }
    let foreign = head("origin").is_some_and(|o| !homes.iter().any(|a| o == format!("http://{a}")))
        || head("sec-fetch-site").is_some_and(|s| s != "same-origin");
    // Only a script of this page can set a header of its own.
    if foreign || (req.method() != Method::GET && head("x-agentmemory") != Some("1")) {
        return Some((StatusCode::FORBIDDEN, "only this server's own page may ask"));
    }
    let known = req
        .cookie(&cookie_name(shared.port))
        .is_some_and(|c| same(c.value(), &shared.key));
    (!known).then_some((StatusCode::UNAUTHORIZED, "open the interface with `agentmemory ui`"))
}

fn guarded<B: actix_web::body::MessageBody + 'static>(
    res: ServiceResponse<B>,
) -> ServiceResponse<actix_web::body::BoxBody> {
    let mut res = res.map_into_boxed_body();
    let headers = res.headers_mut();
    for (name, value) in [
        (
            header::CONTENT_SECURITY_POLICY,
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        ),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (header::CACHE_CONTROL, "no-store"),
    ] {
        headers.insert(name, header::HeaderValue::from_static(value));
    }
    res
}

async fn index(shared: State, query: web::Query<HashMap<String, String>>) -> HttpResponse {
    match query.get("key") {
        Some(key) if same(key, &shared.key) => {
            // Out of the address bar and the history at once.
            let cookie = Cookie::build(cookie_name(shared.port), shared.key.clone())
                .http_only(true)
                .same_site(SameSite::Strict)
                .path("/")
                .finish();
            HttpResponse::SeeOther()
                .insert_header((header::LOCATION, "/"))
                .cookie(cookie)
                .finish()
        }
        _ => HttpResponse::Ok().content_type("text/html; charset=utf-8").body(INDEX),
    }
}

fn asset(kind: &'static str, body: &'static str) -> actix_web::Route {
    web::get().to(move || async move { HttpResponse::Ok().content_type(kind).body(body) })
}

async fn call(shared: State, body: web::Json<Value>) -> HttpResponse {
    let tool = body["tool"].as_str().unwrap_or_default().to_owned();
    if !TOOLS.contains(&tool.as_str()) {
        return failed(&format!("the interface has no tool {tool:?}"));
    }
    let args = body["args"].clone();
    let quick = ["memory_zoom", "memory_entity", "memory_path", "memory_about"].contains(&tool.as_str());
    let config = tool == "memory_config";
    let reply = with(if quick { &shared.quick } else { &shared.slow }, move |s| {
        s.call(&tool, &args)
    })
    .await;
    if config && let Ok(cfg) = Config::load() {
        let _ = with(&shared.quick, move |s| {
            if cfg.home == s.cfg.home {
                s.cfg = cfg;
            }
            Ok(Value::Null)
        })
        .await;
    }
    reply
}

async fn hide_chat(shared: State, session: web::Path<String>, body: web::Json<Value>) -> HttpResponse {
    with(&shared.quick, move |s| {
        let known: bool = s.store.db.query_row(
            "SELECT EXISTS(SELECT 1 FROM docs WHERE session = ?)",
            [session.as_str()],
            |r| r.get(0),
        )?;
        ensure!(known, "no chat with this id");
        let changed = s.store.set_rule("private_session", &session, body["on"] == true)?;
        Ok(json!({"turns": changed}))
    })
    .await
}

fn earlier(s: &Session, id: i64) -> Result<Value> {
    let mut stmt = s
        .store
        .db
        .prepare("SELECT v.text, v.replaced_at FROM revisions v JOIN docs d ON d.id = v.doc WHERE v.doc = ? AND d.vis <> 1 ORDER BY v.id DESC")?;
    let list: Vec<Value> = stmt
        .query_map([id], |r| {
            Ok(json!({"text": r.get::<_, String>(0)?, "until": r.get::<_, String>(1)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(json!(list))
}

async fn status(shared: State) -> HttpResponse {
    with(&shared.quick, |s| {
        let mut out = s.call("memory_stats", &json!({}))?;
        out["version"] = json!(env!("CARGO_PKG_VERSION"));
        Ok(out)
    })
    .await
}

fn chats(s: &Session, q: &HashMap<String, String>) -> Result<Value> {
    let text = |key: &str| q.get(key).map(String::as_str).filter(|v| !v.is_empty());
    let skip: i64 = text("skip").and_then(|n| n.parse().ok()).unwrap_or(0);
    let mut stmt = s.store.db.prepare(
        "SELECT c.*, substr(d.text, 1, 400) FROM (
           SELECT session, agent, max(project) p, count(*), sum(role = 'user') asked, min(ts), max(ts) last, min(CASE WHEN role = 'user' THEN id END) first
             FROM docs WHERE kind = 'conversation' AND vis = 0 AND session IS NOT NULL AND (?1 IS NULL OR project = ?1) AND (?2 IS NULL OR agent = ?2)
            GROUP BY session HAVING asked > 0 ORDER BY last DESC LIMIT ?3 OFFSET ?4) c JOIN docs d ON d.id = c.first ORDER BY c.last DESC",
    )?;
    let mut list: Vec<Value> = stmt
        .query_map(params![text("project"), text("agent"), PAGE + 1, skip], |r| {
            Ok(json!({"session": r.get::<_, String>(0)?, "agent": r.get::<_, String>(1)?, "project": r.get::<_, String>(2)?,
                "turns": r.get::<_, i64>(3)?, "asked": r.get::<_, i64>(4)?, "from": r.get::<_, Option<String>>(5)?,
                "to": r.get::<_, Option<String>>(6)?, "first": r.get::<_, String>(8)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let more = list.len() as i64 > PAGE;
    list.truncate(PAGE as usize);
    Ok(json!({"list": list, "more": more}))
}

/// Chats taken out of every answer. Only their opening words are shown, to tell which one to bring back.
fn hidden_chats(s: &Session) -> Result<Value> {
    let mut stmt = s.store.db.prepare(
        "SELECT r.value, d.agent, d.project, d.ts, substr(d.text, 1, 400) FROM rules r
           JOIN docs d ON d.id = (SELECT min(id) FROM docs WHERE session = r.value AND kind = 'conversation' AND role = 'user')
          WHERE r.kind = 'private_session' ORDER BY d.ts DESC",
    )?;
    let list: Vec<Value> = stmt
        .query_map([], |r| {
            Ok(json!({"session": r.get::<_, String>(0)?, "agent": r.get::<_, String>(1)?, "project": r.get::<_, String>(2)?,
                "to": r.get::<_, Option<String>>(3)?, "first": r.get::<_, String>(4)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(json!({"list": list, "more": false}))
}

/// A page of one chat, from the turn `from` on, or around the turn `at`.
fn chat(s: &Session, session: &str, q: &HashMap<String, String>) -> Result<Value> {
    let number = |key: &str| q.get(key).and_then(|n| n.parse::<i64>().ok());
    let db = &s.store.db;
    const TURNS: &str = "session = ?1 AND kind = 'conversation' AND vis = 0";
    let total: i64 = db.query_row(&format!("SELECT count(*) FROM docs WHERE {TURNS}"), [session], |r| {
        r.get(0)
    })?;
    ensure!(total > 0, "no chat with this id, or it is private");
    let skip = match number("at") {
        Some(id) => {
            let before: i64 = db.query_row(
                &format!("SELECT count(*) FROM docs WHERE {TURNS} AND id < ?2"),
                params![session, id],
                |r| r.get(0),
            )?;
            (before - 10).max(0)
        }
        None => number("skip").unwrap_or(0).max(0),
    };
    let mut stmt = db.prepare(&format!(
        "SELECT id, ts, ifnull(role, agent), text, agent, project FROM docs WHERE {TURNS} ORDER BY id LIMIT ?2 OFFSET ?3"
    ))?;
    let (mut agent, mut project) = (String::new(), String::new());
    let mut rows = stmt.query(params![session, PAGE, skip])?;
    let mut turns = Vec::new();
    while let Some(r) = rows.next()? {
        (agent, project) = (r.get(4)?, r.get(5)?);
        let text: String = r.get(3)?;
        // A pasted log can be megabytes; the page asks for the rest with memory_zoom.
        let shown = &text[..text.floor_char_boundary(20_000)];
        turns.push(
            json!({"id": r.get::<_, i64>(0)?, "ts": r.get::<_, Option<String>>(1)?, "role": r.get::<_, String>(2)?,
            "text": shown, "cut": shown.len() < text.len()}),
        );
    }
    Ok(json!({"session": session, "agent": agent, "project": project, "total": total, "skip": skip, "turns": turns}))
}

fn notes(s: &Session) -> Result<Value> {
    let mut stmt = s.store.db.prepare(
        "SELECT d.id, l.kind, d.project, l.always, d.text, d.ts, l.edited_at, d.vis, (SELECT count(*) FROM revisions r WHERE r.doc = d.id)
           FROM learned l CROSS JOIN docs d ON d.id = l.doc WHERE d.vis <> 1 ORDER BY ifnull(l.edited_at, d.ts) DESC, d.id DESC",
    )?;
    let mut list: Vec<Value> = stmt
        .query_map([], |r| {
            Ok(json!({"id": r.get::<_, i64>(0)?, "kind": r.get::<_, String>(1)?, "project": r.get::<_, String>(2)?,
                "every_session": r.get::<_, bool>(3)?, "text": r.get::<_, String>(4)?, "ts": r.get::<_, Option<String>>(5)?,
                "edited": r.get::<_, Option<String>>(6)?, "hidden": r.get::<_, i64>(7)? != OPEN, "edits": r.get::<_, i64>(8)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    for n in &mut list {
        let id = n["id"].as_i64().unwrap_or_default();
        n["guard"] = json!(guard::show(&s.store.db, id)?);
        n["learned_from"] = json!(distill::origin(&s.store.db, id)?);
    }
    Ok(json!(list))
}

fn proposals(s: &Session) -> Result<Value> {
    let list: Vec<Value> = distill::proposals(&s.store.db)?
        .into_iter()
        .map(|p| json!({"id": p.id, "kind": p.note.kind, "project": p.note.project, "text": p.note.text, "quote": p.quote, "turn": p.turn}))
        .collect();
    Ok(json!(list))
}

fn things(s: &Session) -> Result<Value> {
    let mut stmt = s.store.db.prepare(
        "SELECT e.id, e.name, e.kind, count(f.id) n FROM entities e JOIN facts f ON (f.subject = e.id OR f.object = e.id) AND f.retracted_at IS NULL
            AND EXISTS(SELECT 1 FROM evidence v JOIN docs d ON d.id = v.doc WHERE v.fact = f.id AND d.vis = 0)
          GROUP BY e.id ORDER BY n DESC, e.name",
    )?;
    let list: Vec<Value> = stmt
        .query_map([], |r| {
            Ok(json!({"id": r.get::<_, i64>(0)?, "name": r.get::<_, String>(1)?, "kind": r.get::<_, String>(2)?, "facts": r.get::<_, i64>(3)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(json!(list))
}

/// Every fact about one thing, past ones too, with both ends so the page can draw them.
fn thing(s: &Session, id: i64) -> Result<Value> {
    let db = &s.store.db;
    let (name, kind) = db
        .query_row("SELECT name, kind FROM entities WHERE id = ?", [id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })
        .context("no such name in the graph")?;
    let mut stmt = db.prepare(
        "SELECT f.id, s.id, s.name, s.kind, f.predicate, o.id, o.name, o.kind, f.value, f.valid_from, f.valid_to
           FROM facts f JOIN entities s ON s.id = f.subject LEFT JOIN entities o ON o.id = f.object
          WHERE (f.subject = ?1 OR f.object = ?1) AND f.retracted_at IS NULL ORDER BY f.valid_to IS NOT NULL, f.valid_from DESC",
    )?;
    let facts: Vec<Value> = stmt
        .query_map([id], |r| {
            let end = |at: usize| -> rusqlite::Result<Value> {
                Ok(json!({"id": r.get::<_, Option<i64>>(at)?, "name": r.get::<_, Option<String>>(at + 1)?, "kind": r.get::<_, Option<String>>(at + 2)?}))
            };
            Ok(json!({"id": r.get::<_, i64>(0)?, "subject": end(1)?, "relation": r.get::<_, String>(4)?, "object": end(5)?,
                "value": r.get::<_, Option<String>>(8)?, "from": r.get::<_, String>(9)?, "to": r.get::<_, Option<String>>(10)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut proof = db.prepare(
        "SELECT v.doc, v.quote, d.ts, d.session FROM evidence v JOIN docs d ON d.id = v.doc WHERE v.fact = ? AND d.vis = 0 ORDER BY d.ts LIMIT 5",
    )?;
    let mut shown = Vec::new();
    for mut f in facts {
        let quotes: Vec<Value> = proof
            .query_map([f["id"].as_i64()], |r| {
                Ok(json!({"turn": r.get::<_, i64>(0)?, "quote": r.get::<_, String>(1)?, "ts": r.get::<_, Option<String>>(2)?,
                    "session": r.get::<_, Option<String>>(3)?}))
            })?
            .collect::<rusqlite::Result<_>>()?;
        // A fact that only private turns prove does not exist here.
        if !quotes.is_empty() {
            f["evidence"] = json!(quotes);
            shown.push(f);
        }
    }
    Ok(json!({"id": id, "name": name, "kind": kind, "facts": shown}))
}

/// Which chat a turn belongs to, so that a hit can open it.
fn turn(s: &Session, id: i64) -> Result<Value> {
    let doc = s
        .store
        .doc(id, OPEN)?
        .with_context(|| format!("no turn with id {id}"))?;
    Ok(json!({"id": id, "session": doc.session, "project": doc.project, "ts": doc.ts, "text": doc.text}))
}

fn routes(cfg: &mut web::ServiceConfig) {
    type Query = web::Query<HashMap<String, String>>;
    cfg.route("/", web::get().to(index))
        .route("/app.js", asset("text/javascript; charset=utf-8", SCRIPT))
        .route("/app.css", asset("text/css; charset=utf-8", STYLE))
        .route("/icon.svg", asset("image/svg+xml", ICON))
        .route("/api/call", web::post().to(call))
        .route("/api/status", web::get().to(status))
        .route("/api/chats", web::get().to(|d: State, q: Query| async move { with(&d.quick, move |s| chats(s, &q)).await }))
        .route("/api/chats/{id}", web::get().to(|d: State, p: web::Path<String>, q: Query| async move {
            with(&d.quick, move |s| chat(s, &p, &q)).await
        }))
        .route("/api/hidden-chats", web::get().to(|d: State| async move { with(&d.quick, |s| hidden_chats(s)).await }))
        .route("/api/chats/{id}/hide", web::post().to(hide_chat))
        .route("/api/notes/{id}/earlier", web::get().to(|d: State, p: web::Path<i64>| async move { with(&d.quick, move |s| earlier(s, *p)).await }))
        .route("/api/turns/{id}", web::get().to(|d: State, p: web::Path<i64>| async move { with(&d.quick, move |s| turn(s, *p)).await }))
        .route("/api/projects", web::get().to(|d: State| async move {
            with(&d.quick, |s| {
                let mut stmt = s.store.db.prepare(
                    "SELECT project, count(*) FROM docs WHERE vis = 0 AND kind = 'conversation' AND role = 'user' GROUP BY project ORDER BY 2 DESC",
                )?;
                let list: Vec<String> = stmt.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
                Ok(json!(list))
            }).await
        }))
        .route("/api/notes", web::get().to(|d: State| async move { with(&d.quick, |s| notes(s)).await }))
        .route("/api/notes/{id}/enforce", web::post().to(|d: State, p: web::Path<i64>, b: web::Json<Value>| async move {
            with(&d.quick, move |s| {
                guard::enforce(&s.store.db, *p, b["on"] == true)?;
                learned::show(&s.store, *p, OPEN)
            }).await
        }))
        .route("/api/proposals", web::get().to(|d: State| async move { with(&d.quick, |s| proposals(s)).await }))
        .route("/api/proposals/{id}", web::post().to(|d: State, p: web::Path<i64>, b: web::Json<Value>| async move {
            with(&d.slow, move |s| Ok(json!({"note": distill::settle(s, *p, b["approve"] == true)?}))).await
        }))
        .route("/api/things", web::get().to(|d: State| async move { with(&d.quick, |s| things(s)).await }))
        .route("/api/things/{id}", web::get().to(|d: State, p: web::Path<i64>| async move { with(&d.quick, move |s| thing(s, *p)).await }))
        .default_service(web::to(|| async { HttpResponse::NotFound().json(json!({"error": "nothing here"})) }));
}

fn app(
    shared: State,
) -> App<
    impl actix_web::dev::ServiceFactory<
        ServiceRequest,
        Config = (),
        Response = ServiceResponse<actix_web::body::BoxBody>,
        Error = actix_web::Error,
        InitError = (),
    >,
> {
    let at_door = shared.clone();
    App::new()
        .app_data(shared)
        .app_data(web::JsonConfig::default().limit(1 << 20))
        .configure(routes)
        .wrap_fn(move |req, next| {
            let turned = refuse(&req, &at_door);
            let answer = match turned {
                Some((code, why)) => {
                    let res = HttpResponse::build(code).json(json!({"error": why}));
                    Err(req.into_response(res))
                }
                None => Ok(next.call(req)),
            };
            async move {
                Ok(match answer {
                    Ok(next) => guarded(next.await?),
                    Err(res) => guarded(res),
                })
            }
        })
}

/// Serves until the user stops it. `port` 0 takes any free one.
pub fn serve(cfg: Config, port: Option<u16>, open: bool) -> Result<()> {
    let session = |cfg: &Config| -> Result<Arc<Mutex<Session>>> {
        let encoder = Box::new(LocalEncoder::new(&cfg.home, cfg.gpu));
        Ok(Arc::new(Mutex::new(Session::open(cfg.clone(), encoder, None)?)))
    };
    let (quick, slow) = (session(&cfg)?, session(&cfg)?);
    let wanted = port.unwrap_or(PORT);
    let listener = match std::net::TcpListener::bind(("127.0.0.1", wanted)) {
        Ok(l) => l,
        // The usual port may belong to an earlier window; one the user named has to work.
        Err(_) if port.is_none() => std::net::TcpListener::bind(("127.0.0.1", 0))?,
        Err(e) => return Err(e).with_context(|| format!("port {wanted} is taken")),
    };
    let port = listener.local_addr()?.port();
    let mut key = [0u8; 32];
    getrandom::fill(&mut key).map_err(|e| anyhow::anyhow!("no random numbers from the system: {e}"))?;
    let key: String = key.iter().map(|b| format!("{b:02x}")).collect();
    let url = format!("http://127.0.0.1:{port}/?key={key}");
    let shared = web::Data::new(Shared { key, port, quick, slow });
    println!(
        "AgentMemory is open at\n\n  {url}\n\nOnly this computer can reach it, and the link works until you press Ctrl+C here."
    );
    actix_web::rt::System::new().block_on(async move {
        let server = HttpServer::new(move || app(shared.clone()))
            .workers(2)
            .shutdown_timeout(2)
            .listen(listener)?
            .run();
        if open && let Err(e) = open_browser(&url) {
            println!("The browser did not open ({e}); use the link.");
        }
        server.await
    })?;
    Ok(())
}

fn open_browser(url: &str) -> std::io::Result<()> {
    use std::process::Command;
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("rundll32");
        c.arg("url.dll,FileProtocolHandler");
        c
    } else if cfg!(target_os = "macos") {
        Command::new("open")
    } else {
        Command::new("xdg-open")
    };
    cmd.arg(url).spawn().map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::Encoder;
    use actix_web::test::{TestRequest, call_service, init_service, read_body_json};

    /// No model: these tests are about who gets an answer.
    struct Blank;

    impl Encoder for Blank {
        fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
            Ok(vec![1.0; crate::encoder::DIM])
        }
        fn embed_docs(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![1.0; crate::encoder::DIM]; docs.len()])
        }
        fn rerank(&self, _: &str, docs: &[&str]) -> Result<Vec<f32>> {
            Ok(vec![0.0; docs.len()])
        }
    }

    fn shared(name: &str) -> (std::path::PathBuf, State) {
        let dir = std::env::temp_dir().join(format!("agentmemory-web-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let raw = json!({"agents": [], "claudeHome": dir.join("claude")});
        let cfg = Config::from_value(dir.clone(), &dir, raw.as_object().unwrap()).unwrap();
        let open = || Arc::new(Mutex::new(Session::open(cfg.clone(), Box::new(Blank), None).unwrap()));
        let state = Shared {
            key: "k".repeat(64),
            port: 7717,
            quick: open(),
            slow: open(),
        };
        (dir, web::Data::new(state))
    }

    fn page(method: &str, path: &str) -> TestRequest {
        TestRequest::with_uri(path)
            .method(method.parse().unwrap())
            .insert_header(("host", "127.0.0.1:7717"))
            .insert_header(("x-agentmemory", "1"))
            .cookie(Cookie::new(cookie_name(7717), "k".repeat(64)))
    }

    #[test]
    fn strangers_get_nothing() {
        actix_web::rt::System::new().block_on(async {
            let (dir, state) = shared("door");
            let app = init_service(app(state)).await;
            let status = |r: TestRequest| call_service(&app, r.to_request());
            assert_eq!(status(page("GET", "/api/notes")).await.status(), 200);

            let host = ("host", "127.0.0.1:7717");
            let bare = || TestRequest::with_uri("/api/notes").insert_header(host);
            assert_eq!(status(bare()).await.status(), 401, "no key");
            assert_eq!(
                status(bare().cookie(Cookie::new(cookie_name(7717), "x".repeat(64))))
                    .await
                    .status(),
                401,
                "wrong key"
            );
            for (name, value) in [
                ("host", "evil.example:7717"),
                ("host", "127.0.0.1:80"),
                ("origin", "https://evil.example"),
                ("origin", "null"),
                ("sec-fetch-site", "cross-site"),
                ("sec-fetch-site", "same-site"),
            ] {
                let r = page("GET", "/api/notes").insert_header((name, value));
                assert_eq!(status(r).await.status(), 403, "{name}: {value}");
            }
            // A form on another site can post, but cannot set this header.
            let form = TestRequest::post()
                .uri("/api/call")
                .insert_header(host)
                .cookie(Cookie::new(cookie_name(7717), "k".repeat(64)));
            assert_eq!(status(form).await.status(), 403);

            let wrong = status(TestRequest::with_uri("/?key=x").insert_header(host)).await;
            assert!(wrong.response().cookies().next().is_none());
            let key = format!("/?key={}", "k".repeat(64));
            let right = status(TestRequest::with_uri(&key).insert_header(host)).await;
            assert_eq!(right.status(), 303);
            let cookie = right.response().cookies().next().unwrap().into_owned();
            assert!(cookie.http_only() == Some(true) && cookie.same_site() == Some(SameSite::Strict));
            let csp = right
                .headers()
                .get("content-security-policy")
                .unwrap()
                .to_str()
                .unwrap();
            assert!(csp.contains("default-src 'self'") && csp.contains("frame-ancestors 'none'"));
            let _ = std::fs::remove_dir_all(dir);
        });
    }

    #[test]
    fn notes_are_taught_enforced_and_put_away() {
        actix_web::rt::System::new().block_on(async {
            let (dir, state) = shared("notes");
            let app = init_service(app(state)).await;
            let ask = async |r: TestRequest| -> (u16, Value) {
                let res = call_service(&app, r.to_request()).await;
                (res.status().as_u16(), read_body_json(res).await)
            };
            let tool =
                |tool: &str, args: Value| page("POST", "/api/call").set_json(json!({"tool": tool, "args": args}));
            let (code, note) = ask(tool(
                "memory_learn",
                json!({"text": "Use tabs", "kind": "rule", "guard": {"match": "spaces"}}),
            ))
            .await;
            assert_eq!(code, 200, "{note}");
            let id = note["id"].as_i64().unwrap();
            assert_eq!(
                ask(page("POST", &format!("/api/notes/{id}/enforce")).set_json(json!({"on": true})))
                    .await
                    .0,
                200
            );
            let (code, why) = ask(tool("memory_unlearn", json!({"ids": [id], "how": "hide"}))).await;
            assert!(code == 400 && why["error"].as_str().unwrap().contains("enforces"));
            ask(page("POST", &format!("/api/notes/{id}/enforce")).set_json(json!({"on": false}))).await;
            ask(tool("memory_unlearn", json!({"ids": [id], "how": "hide"}))).await;
            let (_, notes) = ask(page("GET", "/api/notes")).await;
            assert_eq!(
                (notes[0]["text"].as_str(), notes[0]["hidden"].as_bool()),
                (Some("Use tabs"), Some(true))
            );
            assert_eq!(
                ask(tool("memory_private", json!({"action": "start"}))).await.0,
                400,
                "not one of the page's tools"
            );
            for path in [
                "/api/status",
                "/api/chats",
                "/api/projects",
                "/api/proposals",
                "/api/things",
            ] {
                assert_eq!(ask(page("GET", path)).await.0, 200, "{path}");
            }
            assert_eq!(ask(page("GET", "/api/chats/none")).await.0, 400);
            assert_eq!(
                ask(page("POST", "/api/chats/none/hide").set_json(json!({"on": true})))
                    .await
                    .0,
                400
            );
            assert_eq!(ask(page("GET", "/api/hidden-chats")).await.1["list"], json!([]));
            ask(tool("memory_unlearn", json!({"ids": [id], "how": "restore"}))).await;
            ask(tool("memory_edit", json!({"id": id, "text": "Use tabs, always"}))).await;
            assert_eq!(
                ask(page("GET", &format!("/api/notes/{id}/earlier"))).await.1[0]["text"],
                "Use tabs"
            );
            let _ = std::fs::remove_dir_all(dir);
        });
    }
}

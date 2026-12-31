//! One sweep: read what changed, store it, then embed what waits.

use crate::config::Config;
use crate::encoder::Encoder;
use crate::graph::Matcher;
use crate::readers::{self, Parsed, Source};
use crate::store::Store;
use anyhow::Result;
use rayon::prelude::*;
use std::fs::{File, TryLockError};
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

#[derive(Default, Debug)]
pub struct Swept {
    pub files: usize,
    pub added: usize,
    pub embedded: usize,
    pub waiting: i64,
    pub failed: Vec<String>,
}

/// Holds the right to sweep. The system releases it if the process dies.
pub struct SweepLock(#[allow(dead_code)] File);

/// `None` when another sweep still runs after `wait`.
pub fn lock(cfg: &Config, wait: Duration) -> Result<Option<SweepLock>> {
    lock_file(cfg, "sweep.lock", wait)
}

pub fn lock_file(cfg: &Config, name: &str, wait: Duration) -> Result<Option<SweepLock>> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(cfg.home.join(name))?;
    let start = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Some(SweepLock(file))),
            Err(TryLockError::WouldBlock) if start.elapsed() < wait => std::thread::sleep(Duration::from_millis(200)),
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(e)) => return Err(e.into()),
        }
    }
}

const EMBED_BATCH: usize = 256;

/// Text is searchable by keyword as soon as it is stored. Embedding follows, newest chats first, for as long as
/// `budget` lasts, and the next sweep goes on from there.
pub fn sweep(
    store: &mut Store,
    cfg: &Config,
    encoder: &dyn Encoder,
    budget: Option<Duration>,
    _lock: &SweepLock,
) -> Result<Swept> {
    let start = Instant::now();
    let mut out = Swept::default();
    let mut discarded = 0;
    let all = readers::sources(cfg);
    let known = store.file_marks()?;
    let seen = all.iter().filter(|s| s.mirrors()).map(Source::key).collect();
    let changed: Vec<Source> = all
        .into_iter()
        .filter(|s| known.get(&s.key()) != Some(&s.mark))
        .collect();
    if changed.len() > 50 {
        eprintln!("[agentmemory] reading {} new or changed files", changed.len());
    }

    let matcher = Matcher::load(&store.db, &cfg.ticket_prefixes)?;
    let threads = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(1));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    // Parsing is parallel, writing is not. The small channel keeps a slow writer from filling memory.
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel::<(Source, Result<Parsed>)>(threads);
        let changed = &changed;
        scope.spawn(move || {
            pool.install(|| {
                changed.par_iter().with_max_len(1).for_each_with(tx, |tx, source| {
                    // A closed channel means the writer failed and reports it.
                    let _ = tx.send((source.clone(), readers::read(source, cfg)));
                });
            });
        });
        let mut said = Instant::now();
        for (source, parsed) in rx {
            match parsed {
                Ok(parsed) => {
                    let done = store.write_file(&source, parsed, &matcher)?;
                    out.added += done.added;
                    discarded += done.discarded;
                    out.files += 1;
                }
                // Its mark is not saved, so the next sweep tries again.
                Err(e) => out.failed.push(format!("{e:#}")),
            }
            if said.elapsed() > Duration::from_secs(5) {
                eprintln!(
                    "[agentmemory] {}/{} files, {} new turns",
                    out.files,
                    changed.len(),
                    out.added
                );
                said = Instant::now();
            }
        }
        Ok(())
    })?;
    if discarded > 0 {
        store.tidy_index()?;
    }
    store.drop_missing_notes(&seen)?;
    embed_waiting(store, encoder, budget.map(|b| start + b), &mut out)?;
    out.waiting = store.waiting()?;
    store.set_meta("last_sweep", &crate::text::now())?;
    Ok(out)
}

fn embed_waiting(store: &mut Store, encoder: &dyn Encoder, until: Option<Instant>, out: &mut Swept) -> Result<()> {
    let total = store.waiting()? as usize;
    if total == 0 || until.is_some_and(|t| Instant::now() >= t) {
        return Ok(());
    }
    encoder.begin_job(total);
    let start = Instant::now();
    let mut said = start;
    let result = (|| -> Result<()> {
        while until.is_none_or(|t| Instant::now() < t) {
            let batch = store.waiting_chunks(EMBED_BATCH)?;
            if batch.is_empty() {
                break;
            }
            let texts: Vec<&str> = batch.iter().map(|(_, t)| t.as_str()).collect();
            let vectors = encoder.embed_docs(&texts)?;
            let rows: Vec<_> = batch.iter().map(|(id, _)| *id).zip(vectors).collect();
            store.save_vectors(&rows)?;
            out.embedded += rows.len();
            if said.elapsed() > Duration::from_secs(5) {
                let rate = out.embedded as f64 / start.elapsed().as_secs_f64();
                eprintln!("[agentmemory] embedded {}/{total} passages, {rate:.0}/s", out.embedded);
                said = Instant::now();
            }
        }
        Ok(())
    })();
    encoder.end_job();
    result
}

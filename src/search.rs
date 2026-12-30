//! Hybrid search: meaning and keywords, fused by rank, then put in order by a cross-encoder.

use crate::encoder::Encoder;
use crate::store::{Doc, Filters, Store, cosine};
use anyhow::Result;
use std::collections::HashMap;

/// Reciprocal rank fusion's usual constant: how slowly a lower rank loses weight.
const RRF: f32 = 60.0;
const POOL: usize = 60;
const RERANKED: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    Relevance,
    Recent,
    Oldest,
}

pub struct Hit {
    pub doc: Doc,
    pub passage: String,
}

/// `warning` is set when half of the search did not run, so nobody reads a thin answer as a complete one.
pub struct Found {
    pub hits: Vec<Hit>,
    pub warning: Option<String>,
}

/// The first passage of each message, in order.
fn per_doc(chunks: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    let mut seen = std::collections::HashSet::new();
    chunks
        .into_iter()
        .filter(|(_, doc)| seen.insert(*doc))
        .take(POOL)
        .collect()
}

pub fn search(
    store: &Store,
    encoder: &dyn Encoder,
    query: &str,
    n: usize,
    filters: &Filters,
    sort: Sort,
    rerank: bool,
) -> Result<Found> {
    let sparse = per_doc(store.sparse(query, POOL * 4, filters)?);
    let mut warning = None;
    let dense = match encoder
        .embed_query(query)
        .and_then(|q| store.dense(&q, POOL * 4, filters))
    {
        Ok(found) => per_doc(found),
        Err(e) => {
            warning = Some(format!(
                "search by meaning failed, so these hits match by keyword only: {e:#}"
            ));
            vec![]
        }
    };
    let mut scores: HashMap<i64, (f32, i64)> = HashMap::new();
    for list in [&dense, &sparse] {
        for (rank, (chunk, doc)) in list.iter().enumerate() {
            scores.entry(*doc).or_insert((0.0, *chunk)).0 += 1.0 / (RRF + rank as f32 + 1.0);
        }
    }
    let mut ranked: Vec<_> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then(b.0.cmp(&a.0)));
    ranked.truncate(n.max(RERANKED));

    let mut hits = Vec::with_capacity(ranked.len());
    for (id, (_, chunk)) in ranked {
        if let Some(doc) = store.doc(id, filters.vis)? {
            hits.push(Hit {
                doc,
                passage: store.chunk_text(chunk)?,
            });
        }
    }
    match sort {
        Sort::Relevance if rerank => {
            if let Err(e) = order(encoder, query, &mut hits) {
                warning.get_or_insert(format!(
                    "the precise ranking failed, so this order is approximate: {e:#}"
                ));
            }
        }
        _ => by_date(&mut hits, sort),
    }
    hits.truncate(n);
    Ok(Found { hits, warning })
}

/// Puts hits in order of time if that is the order asked for. An undated row sorts last either way.
pub fn by_date(hits: &mut [Hit], sort: Sort) {
    match sort {
        Sort::Relevance => {}
        Sort::Recent => hits.sort_by(|a, b| b.doc.ts.cmp(&a.doc.ts)),
        Sort::Oldest => hits.sort_by(|a, b| {
            a.doc
                .ts
                .is_none()
                .cmp(&b.doc.ts.is_none())
                .then_with(|| a.doc.ts.cmp(&b.doc.ts))
        }),
    }
}

/// Several searches for one question as one list, best first. The first list answers the question itself, so it counts
/// double; a message that several angles found moves up.
pub fn fuse(lists: Vec<Vec<Hit>>, n: usize) -> Vec<Hit> {
    let mut scores: HashMap<i64, (f32, Hit)> = HashMap::new();
    for (i, list) in lists.into_iter().enumerate() {
        let weight = if i == 0 { 2.0 } else { 1.0 };
        for (rank, hit) in list.into_iter().enumerate() {
            scores.entry(hit.doc.id).or_insert((0.0, hit)).0 += weight / (RRF + rank as f32 + 1.0);
        }
    }
    let mut ranked: Vec<_> = scores.into_values().collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.doc.id.cmp(&a.1.doc.id)));
    ranked.into_iter().take(n).map(|(_, hit)| hit).collect()
}

fn order(encoder: &dyn Encoder, query: &str, hits: &mut Vec<Hit>) -> Result<()> {
    let texts: Vec<&str> = hits.iter().map(|h| h.passage.as_str()).collect();
    let scores = encoder.rerank(query, &texts)?;
    let mut scored: Vec<_> = scores.into_iter().zip(std::mem::take(hits)).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    hits.extend(scored.into_iter().map(|(_, h)| h));
    Ok(())
}

/// Puts turns gathered by several searches in order for one question.
pub fn rerank_docs(store: &Store, encoder: &dyn Encoder, query: &str, ids: &[i64], vis: i64) -> Result<Vec<Hit>> {
    let q = encoder.embed_query(query)?;
    let mut hits = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for &id in ids.iter().filter(|id| seen.insert(**id)) {
        let Some(doc) = store.doc(id, vis)? else {
            continue;
        };
        let nearest = store.doc_passages(id)?.into_iter().max_by(|a, b| {
            let score = |v: &Option<Vec<u8>>| v.as_ref().map_or(-1.0, |v| cosine(&q, v));
            score(&a.1).total_cmp(&score(&b.1))
        });
        hits.push(Hit {
            passage: nearest.map_or_else(|| doc.text.clone(), |p| p.0),
            doc,
        });
    }
    order(encoder, query, &mut hits)?;
    Ok(hits)
}

/// One question's hits after another's, taking turns, so every angle gets its share.
pub fn interleave(lists: Vec<Vec<Hit>>, n: usize) -> Vec<Hit> {
    let mut seen = std::collections::HashSet::new();
    let mut lists: Vec<_> = lists.into_iter().map(Vec::into_iter).collect();
    let mut out = Vec::new();
    loop {
        let mut any = false;
        for list in &mut lists {
            if let Some(hit) = list.next() {
                any = true;
                if seen.insert(hit.doc.id) {
                    out.push(hit);
                }
                if out.len() == n {
                    return out;
                }
            }
        }
        if !any {
            return out;
        }
    }
}

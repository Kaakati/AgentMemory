//! Local embedding and reranking, run in-process.
//!
//! The weights are the same pinned ONNX files memhole uses: embeddinggemma-300m for meaning and
//! jina-reranker-v1-tiny for the final order. Large embedding jobs go to a GPU when one works.

use crate::config::Gpu;
use crate::lean::{self, Words};
use anyhow::{Context, Result, anyhow, bail};
use rten::{Model, ModelOptions, NodeId, RunOptions, ThreadPool, ValueOrView};
use rten_tensor::NdTensor;
use rten_tensor::prelude::*;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tokenizers::{EncodeOptions, Tokenizer};

pub const DIM: usize = 768;
const QUERY_PREFIX: &str = "task: search result | query: ";
const DOC_PREFIX: &str = "title: none | text: ";
const EMBED_MAX_TOKENS: usize = 2048;
const RERANK_MAX_TOKENS: usize = 1024;
const RERANK_MAX_CHARS: usize = 3500;
const BATCH: usize = 16;
/// Rows run side by side at most. Each needs up to 60 MB while it runs, and more than four gain little, because long
/// rows wait for memory rather than for a core.
const SIDE_BY_SIDE: usize = 4;
/// Models take hundreds of megabytes, and an agent session can stay open for days after its last search.
const IDLE: Duration = Duration::from_secs(120);
/// Below this many passages the CPU finishes before a GPU has loaded the model.
const GPU_FROM: usize = 64;

pub struct Remote {
    pub file: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
}

const EMBED_FILES: [Remote; 3] = [
    Remote {
        file: "model_quantized.onnx",
        url: "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/5090578d9565bb06545b4552f76e6bc2c93e4a66/onnx/model_quantized.onnx",
        sha256: "172efde319fe1542dc41f31be6154910b05b78f7a861c265c4600eec906bd6d8",
    },
    Remote {
        file: "model_quantized.onnx_data",
        url: "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/5090578d9565bb06545b4552f76e6bc2c93e4a66/onnx/model_quantized.onnx_data",
        sha256: "705626e28e4c23c82ade34566b4197d97f534c12275fa406dfb71e9937d388c0",
    },
    Remote {
        file: "tokenizer.json",
        url: "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/5090578d9565bb06545b4552f76e6bc2c93e4a66/tokenizer.json",
        sha256: "4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47",
    },
];

/// The same model in weights a GPU can run: it has no kernels for the CPU file's 8-bit operators. Full precision
/// stays at 0.995 cosine of the CPU's vectors, against 0.97 for the smaller 4-bit file.
#[cfg(feature = "gpu")]
const GPU_FILES: [Remote; 2] = [
    Remote {
        file: "model.onnx",
        url: "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/5090578d9565bb06545b4552f76e6bc2c93e4a66/onnx/model.onnx",
        sha256: "ea91fd315a7c152d427d231746f0f811a1ac93beaba656abfdf2b24e091265e4",
    },
    Remote {
        file: "model.onnx_data",
        url: "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/5090578d9565bb06545b4552f76e6bc2c93e4a66/onnx/model.onnx_data",
        sha256: "ef835ae565d8695236652475903078e8ed794c7c35faf1164d78ec3238e8a88d",
    },
];

const RERANK_FILES: [Remote; 2] = [
    Remote {
        file: "model_quantized.onnx",
        url: "https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/resolve/aca45de6945b5dc6399abcd2a9c55ded5dc9111f/onnx/model_quantized.onnx",
        sha256: "5fa8508528828b4ad9bc97c97b6e020984e3b745fbcb53f0a907e68704f8a18a",
    },
    Remote {
        file: "tokenizer.json",
        url: "https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/resolve/aca45de6945b5dc6399abcd2a9c55ded5dc9111f/tokenizer.json",
        sha256: "0046da43cc8c424b317f56b092b0512aaaa65c4f925d2f16af9d9eeb4d0ef902",
    },
];

/// What search and ingest need from a model. Tests supply a deterministic stand-in.
pub trait Encoder: Send + Sync {
    fn embed_query(&self, query: &str) -> Result<Vec<f32>>;
    /// The same vectors as one call for each query, sooner.
    fn embed_queries(&self, queries: &[&str]) -> Result<Vec<Vec<f32>>> {
        queries.iter().map(|q| self.embed_query(q)).collect()
    }
    fn embed_docs(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>>;
    /// One relevance score per document, higher is better.
    fn rerank(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>>;
    /// Announces how many passages are coming, so the encoder can pick its device.
    fn begin_job(&self, _passages: usize) {}
    /// Gives back what the job held, such as graphics memory.
    fn end_job(&self) {}
}

struct Net {
    model: Model,
    words: Option<Words>,
}

impl Net {
    fn load(dir: &Path, embed: bool) -> Result<Net> {
        let path = if embed {
            lean::model(dir)?
        } else {
            dir.join("model_quantized.onnx")
        };
        // The small ranking model runs dozens of times a search, so its weights are laid out for that once, at loading.
        let mut options = ModelOptions::with_all_ops();
        options.prepack_weights(!embed);
        // SAFETY: mapped files must not change while they are in use. These are written under another name, checked,
        // renamed into place, and never written again.
        let model = unsafe { options.load_mmap(&path) }.map_err(|e| anyhow!("loading {}: {e}", dir.display()))?;
        let words = embed.then(|| Words::open(dir)).transpose()?;
        Ok(Net { model, words })
    }

    fn node(&self, name: &str) -> Result<NodeId> {
        self.model.node_id(name).map_err(|e| anyhow!("{name}: {e}"))
    }

    /// Runs every row by itself, so that no row changes another's numbers, with several at a time.
    fn run_each(&self, rows: &[Vec<i32>], output: &str) -> Result<Vec<Vec<f32>>> {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let workers = rows.len().min(SIDE_BY_SIDE).min(cores.div_ceil(2));
        if workers < 2 {
            return rows
                .iter()
                .map(|row| Ok(self.run(std::slice::from_ref(row), 0, output, None)?.remove(0)))
                .collect();
        }
        // The longest go first, so that none is left running alone at the end.
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(rows[i].len()));
        let next = AtomicUsize::new(0);
        let work = || -> Result<Vec<(usize, Vec<f32>)>> {
            let one = RunOptions::default().with_thread_pool(Some(Arc::new(ThreadPool::with_num_threads(1))));
            let mut done = Vec::new();
            while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                let row = std::slice::from_ref(&rows[i]);
                done.push((i, self.run(row, 0, output, Some(one.clone()))?.remove(0)));
            }
            Ok(done)
        };
        let mut out = vec![Vec::new(); rows.len()];
        std::thread::scope(|scope| {
            let running: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
            for worker in running {
                for (i, row) in worker.join().map_err(|_| anyhow!("a model run crashed"))?? {
                    out[i] = row;
                }
            }
            Ok(out)
        })
    }

    /// Runs right-padded token rows and returns the named output as one flat vector per row.
    fn run(&self, rows: &[Vec<i32>], pad: i32, output: &str, options: Option<RunOptions>) -> Result<Vec<Vec<f32>>> {
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let shape = [rows.len(), width];
        let ids = NdTensor::from_fn(shape, |[r, c]| rows[r].get(c).copied().unwrap_or(pad));
        let mask = NdTensor::from_fn(shape, |[r, c]| i32::from(c < rows[r].len()));
        let mut inputs: Vec<(NodeId, ValueOrView)> = vec![
            (self.node("input_ids")?, ids.view().into()),
            (self.node("attention_mask")?, mask.view().into()),
        ];
        if let Some(words) = &self.words {
            let tokens: Vec<i32> = rows
                .iter()
                .flat_map(|r| r.iter().copied().chain(std::iter::repeat(pad)).take(width))
                .collect();
            let found = NdTensor::from_data([rows.len(), width, DIM], words.rows(&tokens)?);
            inputs.push((self.node(lean::ROWS)?, found.into()));
        }
        let [out] = self
            .model
            .run_n(inputs, [self.node(output)?], options)
            .map_err(|e| anyhow!("model run failed: {e}"))?;
        let out: NdTensor<f32, 2> = out.try_into().map_err(|e| anyhow!("unexpected {output}: {e:?}"))?;
        Ok((0..rows.len()).map(|r| out.slice(r).to_vec()).collect())
    }
}

enum Device {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu(crate::gpu::GpuNet),
}

/// What a search needs in memory. Gone again when no search has come for a while.
#[derive(Default)]
struct Loaded {
    tokenizer: Option<Arc<Tokenizer>>,
    embed: Option<Arc<Net>>,
    rerank_tokenizer: Option<Arc<Tokenizer>>,
    rerank: Option<Arc<Net>>,
    used: Option<Instant>,
}

pub struct LocalEncoder {
    dir: PathBuf,
    gpu: Gpu,
    device: Mutex<Device>,
    loaded: Arc<Mutex<Loaded>>,
    idle: Duration,
}

fn lock(loaded: &Mutex<Loaded>) -> MutexGuard<'_, Loaded> {
    loaded.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits until nothing was used for `idle`, then drops it all. Work in progress keeps what it holds.
fn release_when_idle(loaded: &Mutex<Loaded>, idle: Duration) {
    loop {
        let mut now = lock(loaded);
        let left = now.used.map_or(Duration::ZERO, |at| idle.saturating_sub(at.elapsed()));
        if left.is_zero() {
            let gone = std::mem::take(&mut *now);
            drop(now);
            drop(gone);
            return;
        }
        drop(now);
        std::thread::sleep(left);
    }
}

impl LocalEncoder {
    /// Models live under `home/models`; nothing loads until the first call needs it.
    pub fn new(home: &Path, gpu: Gpu) -> LocalEncoder {
        LocalEncoder {
            dir: home.join("models"),
            gpu,
            device: Mutex::new(Device::Cpu),
            loaded: Arc::default(),
            idle: IDLE,
        }
    }

    fn part<T>(
        &self,
        slot: impl Fn(&mut Loaded) -> &mut Option<Arc<T>>,
        load: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        if let Some(part) = slot(&mut self.in_use()) {
            return Ok(part.clone());
        }
        // Not locked while loading, so that two parts can load at the same time.
        let part = Arc::new(load()?);
        *slot(&mut self.in_use()) = Some(part.clone());
        Ok(part)
    }

    /// What is loaded, marked as used just now.
    fn in_use(&self) -> MutexGuard<'_, Loaded> {
        let mut loaded = lock(&self.loaded);
        // A time is there exactly as long as a thread watches it.
        if loaded.used.replace(Instant::now()).is_none() {
            let (shared, idle) = (self.loaded.clone(), self.idle);
            std::thread::spawn(move || release_when_idle(&shared, idle));
        }
        loaded
    }

    /// Downloads the models every search needs. The one for the GPU comes with the first job that uses it.
    pub fn fetch(&self) -> Result<()> {
        ensure_files(&self.dir.join("embed"), &EMBED_FILES)?;
        ensure_files(&self.dir.join("rerank"), &RERANK_FILES)
    }

    pub fn on_gpu(&self) -> bool {
        !matches!(*self.device.lock().expect("device lock"), Device::Cpu)
    }

    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let dir = self.dir.join("embed");
        ensure_files(&dir, &EMBED_FILES[2..])?;
        let tokenizer = self.part(|l| &mut l.tokenizer, || load_tokenizer(&dir))?;
        let mut tokens = Vec::with_capacity(texts.len());
        for text in texts {
            tokens.push(encode(&tokenizer, text.as_str(), EMBED_MAX_TOKENS)?);
        }
        // Similar lengths share a batch, so little work goes to padding.
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| tokens[i].len());
        let mut out = vec![Vec::new(); texts.len()];
        for group in order.chunks(BATCH) {
            let rows: Vec<Vec<i32>> = group.iter().map(|&i| std::mem::take(&mut tokens[i])).collect();
            for (&i, vector) in group.iter().zip(self.embed_rows(&rows)?) {
                out[i] = usable(vector)?;
            }
        }
        Ok(out)
    }

    fn embed_rows(&self, rows: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        #[cfg(feature = "gpu")]
        {
            let mut device = self.device.lock().expect("device lock");
            if let Device::Gpu(net) = &mut *device {
                match net.run(rows) {
                    Ok(vectors) => return Ok(vectors),
                    Err(e) => {
                        eprintln!("[agentmemory] the GPU failed ({e}); continuing on the CPU");
                        *device = Device::Cpu;
                    }
                }
            }
        }
        let dir = self.dir.join("embed");
        ensure_files(&dir, &EMBED_FILES)?;
        self.part(|l| &mut l.embed, || Net::load(&dir, true))?
            .run(rows, 0, "sentence_embedding", None)
    }
}

/// A vector of length one, if the model gave one that can be used.
fn usable(mut vector: Vec<f32>) -> Result<Vec<f32>> {
    if vector.len() != DIM || vector.iter().any(|x| !x.is_finite()) {
        bail!(
            "the embedding model returned an unusable vector of {} dimensions",
            vector.len()
        );
    }
    normalize(&mut vector);
    Ok(vector)
}

/// The published file is in an older format that has to be converted before use, so a converted copy is made once.
fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let failed = |e: tokenizers::Error| anyhow!("loading the tokenizer in {}: {e}", dir.display());
    let path = lean::made_once(dir.join("tokenizer_v2.json"), || {
        let published = std::fs::read_to_string(dir.join("tokenizer.json"))?;
        let converted = tokenizers::canonicalize_str(&published).map_err(|e| failed(e.into()))?;
        Ok(converted.into())
    })?;
    tokenizers::from_json_file(path).map_err(failed)
}

/// Token ids cut to `max`, keeping the closing special token.
fn encode(tokenizer: &Tokenizer, input: impl Into<tokenizers::Inputs>, max: usize) -> Result<Vec<i32>> {
    let enc = tokenizer
        .encode(input, &EncodeOptions::default())
        .wait()
        .map_err(|e| anyhow!("tokenizing: {e}"))?;
    let ids = enc[0].ids();
    let mut out: Vec<i32> = ids.iter().take(max).map(|&t| t as i32).collect();
    if ids.len() > max {
        out[max - 1] = ids[ids.len() - 1] as i32;
    }
    Ok(out)
}

impl Encoder for LocalEncoder {
    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        Ok(self.embed_queries(&[query])?.remove(0))
    }

    fn embed_queries(&self, queries: &[&str]) -> Result<Vec<Vec<f32>>> {
        let dir = self.dir.join("embed");
        ensure_files(&dir, &EMBED_FILES)?;
        let (tokenizer, net) = std::thread::scope(|scope| {
            let net = scope.spawn(|| self.part(|l| &mut l.embed, || Net::load(&dir, true)));
            let tokenizer = self.part(|l| &mut l.tokenizer, || load_tokenizer(&dir));
            (
                tokenizer,
                net.join().unwrap_or_else(|_| Err(anyhow!("loading the model crashed"))),
            )
        });
        let (tokenizer, net) = (tokenizer?, net?);
        let rows = queries
            .iter()
            .map(|q| encode(&tokenizer, format!("{QUERY_PREFIX}{q}"), EMBED_MAX_TOKENS))
            .collect::<Result<Vec<_>>>()?;
        net.run_each(&rows, "sentence_embedding")?
            .into_iter()
            .map(usable)
            .collect()
    }

    fn embed_docs(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.embed_texts(&docs.iter().map(|d| format!("{DOC_PREFIX}{d}")).collect::<Vec<_>>())
    }

    fn rerank(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
        let dir = self.dir.join("rerank");
        ensure_files(&dir, &RERANK_FILES)?;
        let net = self.part(|l| &mut l.rerank, || Net::load(&dir, false))?;
        let tokenizer = self.part(|l| &mut l.rerank_tokenizer, || load_tokenizer(&dir))?;
        let rows = docs
            .iter()
            .map(|doc| {
                let doc = &doc[..doc.floor_char_boundary(RERANK_MAX_CHARS)];
                encode(&tokenizer, (query, doc), RERANK_MAX_TOKENS)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(net.run_each(&rows, "logits")?.iter().map(|score| score[0]).collect())
    }

    fn begin_job(&self, passages: usize) {
        #[cfg(feature = "gpu")]
        if self.gpu == Gpu::On || (self.gpu == Gpu::Auto && passages >= GPU_FROM) {
            let mut device = self.device.lock().expect("device lock");
            if matches!(*device, Device::Cpu) {
                let home = self.dir.parent().unwrap_or(&self.dir);
                let plan = crate::gpu::detect(home);
                let card = plan.card.map_or_else(|| "no supported graphics card".into(), |c| c.1);
                if plan.backends.is_empty() {
                    eprintln!("[agentmemory] {card}: embedding {passages} passages on the CPU");
                    return;
                }
                let dir = self.dir.join("embed-gpu");
                match ensure_files(&dir, &GPU_FILES)
                    .and_then(|()| crate::gpu::GpuNet::open(&dir.join(GPU_FILES[0].file), home, &plan.backends))
                {
                    Ok(net) => {
                        eprintln!(
                            "[agentmemory] {card}: embedding {passages} passages with {}",
                            net.backend.name()
                        );
                        *device = Device::Gpu(net);
                    }
                    Err(e) => {
                        eprintln!("[agentmemory] {card} is not usable, embedding {passages} passages on the CPU: {e:#}")
                    }
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        let _ = (passages, self.gpu, &self.device, GPU_FROM);
    }

    fn end_job(&self) {
        *self.device.lock().expect("device lock") = Device::Cpu;
    }
}

pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

/// Downloads what is missing and checks every new file against its pinned hash.
///
/// `curl` ships with Windows, macOS and nearly every Linux, and using it keeps a TLS stack (and its
/// C and assembly code) out of this binary.
pub fn ensure_files(dir: &Path, files: &[Remote]) -> Result<()> {
    for f in files {
        let path = dir.join(f.file);
        if path.exists() {
            continue;
        }
        std::fs::create_dir_all(dir)?;
        eprintln!("[agentmemory] downloading {} ...", f.file);
        let tmp = dir.join(format!("{}.{}.part", f.file, std::process::id()));
        let status = Command::new("curl")
            .args(["-sSfL", "--retry", "3", "-o"])
            .arg(&tmp)
            .arg(f.url)
            .status()
            .context("running curl to download the models")?;
        let result = if status.success() {
            file_sha256(&tmp)
        } else {
            Err(anyhow!("curl failed for {}", f.url))
        };
        match result {
            Ok(hash) if hash == f.sha256 => std::fs::rename(&tmp, &path)?,
            other => {
                let _ = std::fs::remove_file(&tmp);
                other?;
                bail!("{} does not match its pinned hash; it was not installed", f.url);
            }
        }
    }
    Ok(())
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the real weights: `AGENTMEMORY_HOME=<dir> cargo test real_models -- --ignored --nocapture`.
    #[test]
    #[ignore = "downloads 340 MB of models"]
    fn real_models_rank_by_meaning() {
        let home = std::env::var_os("AGENTMEMORY_HOME").expect("AGENTMEMORY_HOME");
        let home_dir = Path::new(&home);
        let enc = LocalEncoder::new(Path::new(&home), Gpu::On);
        let docs = [
            "We moved the billing service from AWS to Google Cloud in March.",
            "The cat sleeps on the warm windowsill every afternoon.",
            "Uploads over 1 MB failed with a 413 until client_max_body_size was raised.",
        ];
        let q = enc.embed_query("which cloud provider do we host on?").unwrap();
        let vecs = enc.embed_docs(&docs).unwrap();
        let dots: Vec<f32> = vecs
            .iter()
            .map(|v| v.iter().zip(&q).map(|(a, b)| a * b).sum())
            .collect();
        let t = std::time::Instant::now();
        let long: Vec<&str> = (0..32).map(|i| docs[i % 3]).collect();
        enc.embed_docs(&long).unwrap();
        let embed_time = t.elapsed();
        let scores = enc.rerank("which cloud provider do we host on?", &docs).unwrap();
        println!("dots {dots:?}\nrerank {scores:?}\n32 docs in {embed_time:?}");
        assert!(dots[0] > dots[1] && dots[0] > dots[2]);
        assert!(scores[0] > scores[1] && scores[0] > scores[2]);

        let t = std::time::Instant::now();
        let long_doc = docs[0].repeat(25);
        enc.rerank("which cloud provider do we host on?", &[long_doc.as_str(); 32])
            .unwrap();
        println!("rerank of 32 long passages in {:?}", t.elapsed());

        // The model that reads its words from disk answers exactly like the original.
        let dir = home_dir.join("models/embed");
        let whole = Net {
            model: Model::load_file(dir.join("model_quantized.onnx")).unwrap(),
            words: None,
        };
        let rows = vec![vec![2, 1500, 90_000, 262_143, 1], vec![2, 7, 1]];
        let lean = Net::load(&dir, true).unwrap();
        assert_eq!(
            whole.run(&rows, 0, "sentence_embedding", None).unwrap(),
            lean.run(&rows, 0, "sentence_embedding", None).unwrap()
        );
        drop((whole, lean));

        // Nothing stays loaded, and the next question loads it again.
        let short = LocalEncoder {
            idle: Duration::from_millis(300),
            ..LocalEncoder::new(home_dir, Gpu::Off)
        };
        let first = short.embed_query("still there?").unwrap();
        std::thread::sleep(Duration::from_millis(900));
        assert!(lock(&short.loaded).embed.is_none() && lock(&short.loaded).used.is_none());
        assert_eq!(short.embed_query("still there?").unwrap(), first);

        // Queries run on the CPU and bulk indexing on the GPU, so both must land in one space.
        enc.begin_job(32);
        let t = std::time::Instant::now();
        let other = enc.embed_docs(&docs).unwrap();
        println!("on the job's device: {:?}", t.elapsed());
        for (a, b) in vecs.iter().zip(&other) {
            let cos: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            println!("cpu against job device: {cos}");
            assert!(cos > 0.99);
        }
        enc.end_job();
    }
}

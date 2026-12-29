//! Local embedding and reranking, run in-process.
//!
//! The weights are the same pinned ONNX files memhole uses: embeddinggemma-300m for meaning and
//! jina-reranker-v1-tiny for the final order. Large embedding jobs go to a GPU when one works.

use crate::config::Gpu;
use anyhow::{Context, Result, anyhow, bail};
use rten::{Model, NodeId, ValueOrView};
use rten_tensor::NdTensor;
use rten_tensor::prelude::*;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use tokenizers::{EncodeOptions, Tokenizer};

pub const DIM: usize = 768;
const QUERY_PREFIX: &str = "task: search result | query: ";
const DOC_PREFIX: &str = "title: none | text: ";
const EMBED_MAX_TOKENS: usize = 2048;
const RERANK_MAX_TOKENS: usize = 1024;
const RERANK_MAX_CHARS: usize = 3500;
const BATCH: usize = 16;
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
}

impl Net {
    fn load(dir: &Path) -> Result<Net> {
        let model = Model::load_file(dir.join("model_quantized.onnx"))
            .map_err(|e| anyhow!("loading {}: {e}", dir.display()))?;
        Ok(Net { model })
    }

    fn node(&self, name: &str) -> Result<NodeId> {
        self.model.node_id(name).map_err(|e| anyhow!("{name}: {e}"))
    }

    /// Runs right-padded token rows and returns the named output as one flat vector per row.
    fn run(&self, rows: &[Vec<i32>], pad: i32, output: &str) -> Result<Vec<Vec<f32>>> {
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let shape = [rows.len(), width];
        let ids = NdTensor::from_fn(shape, |[r, c]| rows[r].get(c).copied().unwrap_or(pad));
        let mask = NdTensor::from_fn(shape, |[r, c]| i32::from(c < rows[r].len()));
        let inputs: Vec<(NodeId, ValueOrView)> = vec![
            (self.node("input_ids")?, ids.view().into()),
            (self.node("attention_mask")?, mask.view().into()),
        ];
        let [out] = self
            .model
            .run_n(inputs, [self.node(output)?], None)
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

pub struct LocalEncoder {
    dir: PathBuf,
    gpu: Gpu,
    device: Mutex<Device>,
    tokenizer: OnceLock<Tokenizer>,
    embed: OnceLock<Net>,
    rerank_tokenizer: OnceLock<Tokenizer>,
    rerank: OnceLock<Net>,
}

impl LocalEncoder {
    /// Models live under `home/models`; nothing loads until the first call needs it.
    pub fn new(home: &Path, gpu: Gpu) -> LocalEncoder {
        LocalEncoder {
            dir: home.join("models"),
            gpu,
            device: Mutex::new(Device::Cpu),
            tokenizer: OnceLock::new(),
            embed: OnceLock::new(),
            rerank_tokenizer: OnceLock::new(),
            rerank: OnceLock::new(),
        }
    }

    fn net<'a>(&self, slot: &'a OnceLock<Net>, name: &str, files: &[Remote]) -> Result<&'a Net> {
        if let Some(net) = slot.get() {
            return Ok(net);
        }
        let dir = self.dir.join(name);
        ensure_files(&dir, files)?;
        let net = Net::load(&dir)?;
        Ok(slot.get_or_init(|| net))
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
        let tokenizer = match self.tokenizer.get() {
            Some(t) => t,
            None => {
                let t = load_tokenizer(&dir)?;
                self.tokenizer.get_or_init(|| t)
            }
        };
        let mut tokens = Vec::with_capacity(texts.len());
        for text in texts {
            tokens.push(encode(tokenizer, text.as_str(), EMBED_MAX_TOKENS)?);
        }
        // Similar lengths share a batch, so little work goes to padding.
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| tokens[i].len());
        let mut out = vec![Vec::new(); texts.len()];
        for group in order.chunks(BATCH) {
            let rows: Vec<Vec<i32>> = group.iter().map(|&i| std::mem::take(&mut tokens[i])).collect();
            for (&i, mut vector) in group.iter().zip(self.embed_rows(&rows)?) {
                if vector.len() != DIM || vector.iter().any(|x| !x.is_finite()) {
                    bail!(
                        "the embedding model returned an unusable vector of {} dimensions",
                        vector.len()
                    );
                }
                normalize(&mut vector);
                out[i] = vector;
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
        self.net(&self.embed, "embed", &EMBED_FILES)?
            .run(rows, 0, "sentence_embedding")
    }
}

fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    tokenizers::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow!("loading the tokenizer in {}: {e}", dir.display()))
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
        Ok(self.embed_texts(&[format!("{QUERY_PREFIX}{query}")])?.remove(0))
    }

    fn embed_docs(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.embed_texts(&docs.iter().map(|d| format!("{DOC_PREFIX}{d}")).collect::<Vec<_>>())
    }

    fn rerank(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
        let net = self.net(&self.rerank, "rerank", &RERANK_FILES)?;
        let tokenizer = match self.rerank_tokenizer.get() {
            Some(t) => t,
            None => {
                let t = load_tokenizer(&self.dir.join("rerank"))?;
                self.rerank_tokenizer.get_or_init(|| t)
            }
        };
        docs.iter()
            .map(|doc| {
                let doc = &doc[..doc.floor_char_boundary(RERANK_MAX_CHARS)];
                Ok(net.run(&[encode(tokenizer, (query, doc), RERANK_MAX_TOKENS)?], 0, "logits")?[0][0])
            })
            .collect()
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

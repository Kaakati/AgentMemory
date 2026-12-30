//! Keeps the word table of the embedding model on disk.
//!
//! The table has 262,144 rows, stored as one signed byte per number. The model asks for all of it as floats, 805 MB, and then
//! picks the few rows a question needs. Here the model file is copied without those two steps and takes the picked rows
//! as an input, which are read from the weights file. The numbers are the same.

use crate::encoder::DIM;
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const TABLE: &str = "model.embed_tokens.weight_dequantized_tensor";
/// What the model calls the picked rows.
pub const ROWS: &str = "/model/embed_tokens/Gather/output_0";

// From the model file, whose hash is pinned: the table opens the weights file, with one scale for all of it.
const SCALE: f32 = f32::from_bits(0x3bcb_4b4b);
const ZERO: f32 = -21.0;

pub struct Words(Mutex<File>);

impl Words {
    pub fn open(dir: &Path) -> Result<Words> {
        Ok(Words(Mutex::new(File::open(dir.join("model_quantized.onnx_data"))?)))
    }

    /// The rows for these tokens, one after the other.
    pub fn rows(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let mut file = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(tokens.len() * DIM);
        let mut row = [0u8; DIM];
        for &token in tokens {
            file.seek(SeekFrom::Start(u64::try_from(token)? * DIM as u64))?;
            file.read_exact(&mut row).context("reading the word table")?;
            out.extend(row.iter().map(|&b| (f32::from(b.cast_signed()) - ZERO) * SCALE));
        }
        Ok(out)
    }
}

/// The model without its table, made once next to the original.
pub fn model(dir: &Path) -> Result<PathBuf> {
    made_once(dir.join("model_lean.onnx"), || {
        without_table(&std::fs::read(dir.join("model_quantized.onnx"))?)
    })
}

/// A file that is made from another the first time it is needed.
pub fn made_once(path: PathBuf, make: impl FnOnce() -> Result<Vec<u8>>) -> Result<PathBuf> {
    if !path.exists() {
        let tmp = path.with_extension(format!("{}.part", std::process::id()));
        std::fs::write(&tmp, make()?)?;
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            // Another process may have made the same file first, and have it open.
            ensure!(path.exists(), "saving {}: {e}", path.display());
        }
    }
    Ok(path)
}

/// One field of a protobuf message: its number, all its bytes, and its content if it has a length.
type Field<'a> = (u64, &'a [u8], &'a [u8]);

fn varint(data: &mut &[u8]) -> Result<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = data.split_first().context("the model file ends early")?;
        *data = rest;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Ok(value);
        }
    }
    anyhow::bail!("a number in the model file is too long")
}

fn fields(mut data: &[u8]) -> Result<Vec<Field<'_>>> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let start = data;
        let tag = varint(&mut data)?;
        let len = match tag & 7 {
            0 => {
                varint(&mut data)?;
                0
            }
            1 => 8,
            2 => usize::try_from(varint(&mut data)?)?,
            5 => 4,
            other => anyhow::bail!("unknown field type {other} in the model file"),
        };
        let content = data.get(..len).context("the model file ends early")?;
        data = &data[len..];
        out.push((tag >> 3, &start[..start.len() - data.len()], content));
    }
    Ok(out)
}

fn put(out: &mut Vec<u8>, number: u64, content: &[u8]) {
    for mut value in [number << 3 | 2, content.len() as u64] {
        while value >= 0x80 {
            out.push(value as u8 | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }
    out.extend(content);
}

fn without_table(model: &[u8]) -> Result<Vec<u8>> {
    const GRAPH: u64 = 7;
    const NODE: u64 = 1;
    const NODE_OUTPUT: u64 = 2;
    const INPUT: u64 = 11;
    let mut out = Vec::with_capacity(model.len());
    let mut dropped = 0;
    for (number, whole, content) in fields(model)? {
        if number != GRAPH {
            out.extend(whole);
            continue;
        }
        let mut graph = Vec::with_capacity(content.len());
        for (number, whole, content) in fields(content)? {
            let makes = |name: &str| -> Result<bool> {
                Ok(fields(content)?
                    .iter()
                    .any(|f| f.0 == NODE_OUTPUT && f.2 == name.as_bytes()))
            };
            if number == NODE && (makes(TABLE)? || makes(ROWS)?) {
                dropped += 1;
            } else {
                graph.extend(whole);
            }
        }
        // An input called ROWS that holds floats (element type 1).
        let (mut kind, mut input) = (Vec::new(), Vec::new());
        put(&mut kind, 1, &[1 << 3, 1]);
        put(&mut input, 1, ROWS.as_bytes());
        put(&mut input, 2, &kind);
        put(&mut graph, INPUT, &input);
        put(&mut out, GRAPH, &graph);
    }
    ensure!(dropped == 2, "the embedding model is not the expected one");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_two_steps_leave_the_model() {
        let node = |name: &str| {
            let mut n = Vec::new();
            put(&mut n, NODE_OUTPUT_FIELD, name.as_bytes());
            n
        };
        const NODE_OUTPUT_FIELD: u64 = 2;
        let mut graph = Vec::new();
        for name in [TABLE, ROWS, "kept"] {
            put(&mut graph, 1, &node(name));
        }
        let mut model = vec![1 << 3, 10];
        put(&mut model, 7, &graph);
        let lean = without_table(&model).unwrap();
        assert_eq!(lean[..2], [1 << 3, 10]);
        let top = fields(&lean).unwrap();
        let inside = fields(top[1].2).unwrap();
        assert_eq!(inside.iter().map(|f| f.0).collect::<Vec<_>>(), [1, 11]);
        assert_eq!(inside[0].2, node("kept"));
        assert!(without_table(&lean).is_err());
        assert!(fields(&[0x3a, 9, 1]).is_err());
    }
}

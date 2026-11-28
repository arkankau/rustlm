//! Reader/writer for the [safetensors](https://github.com/huggingface/safetensors) format.
//!
//! Layout of a file:
//!
//! ```text
//! [u64 little-endian: N][N bytes of JSON header][raw tensor bytes]
//! header = { "<name>": {"dtype": "F32", "shape": [..], "data_offsets": [begin, end]}, ...,
//!            "__metadata__": {"<key>": "<value>", ...} }
//! ```
//!
//! Hugging Face ships GPT-2 as `model.safetensors`, and the training crate writes its
//! checkpoints in the same format with the same tensor names, so one loader can read
//! both. This module copies the data into owned [`Tensor`]s; a zero-copy, mmap-backed
//! reader can parse the same header and borrow the bytes instead.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::Tensor;

const METADATA_KEY: &str = "__metadata__";

/// The contents of a safetensors file.
#[derive(Debug, Default)]
pub struct SafeTensors {
    pub tensors: BTreeMap<String, Tensor>,
    pub metadata: BTreeMap<String, String>,
}

impl SafeTensors {
    /// Removes and returns a tensor, with a helpful error if it is missing.
    pub fn take(&mut self, name: &str) -> io::Result<Tensor> {
        self.tensors.remove(name).ok_or_else(|| invalid(format!("missing tensor '{name}'")))
    }
}

/// Encodes named tensors (in the given order) plus string metadata as safetensors bytes.
pub fn serialize(tensors: &[(&str, &Tensor)], metadata: &BTreeMap<String, String>) -> Vec<u8> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        header.insert(METADATA_KEY.to_string(), json!(metadata));
    }
    let mut offset = 0usize;
    for (name, t) in tensors {
        let bytes = t.numel() * 4;
        header.insert(
            name.to_string(),
            json!({ "dtype": "F32", "shape": t.shape(), "data_offsets": [offset, offset + bytes] }),
        );
        offset += bytes;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header)).expect("header is valid JSON");
    // Pad with spaces so the tensor data starts 8-byte aligned (as the reference implementation does).
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for (_, t) in tensors {
        for &x in t.data() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

pub fn save(
    path: impl AsRef<Path>,
    tensors: &[(&str, &Tensor)],
    metadata: &BTreeMap<String, String>,
) -> io::Result<()> {
    let bytes = serialize(tensors, metadata);
    // Write to a temp file then rename, so a crash mid-save never leaves a truncated checkpoint.
    let path = path.as_ref();
    let tmp = path.with_extension("safetensors.tmp");
    let mut f = fs::File::create(&tmp)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    fs::rename(&tmp, path)
}

/// Parses safetensors bytes. Only `F32` tensors are supported.
pub fn deserialize(bytes: &[u8]) -> io::Result<SafeTensors> {
    if bytes.len() < 8 {
        return Err(invalid("file too short for safetensors header".into()));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| invalid(format!("header length {header_len} exceeds file size {}", bytes.len())))?;
    let header: Map<String, Value> =
        serde_json::from_slice(&bytes[8..data_start]).map_err(|e| invalid(format!("bad safetensors header: {e}")))?;
    let data = &bytes[data_start..];

    let mut result = SafeTensors::default();
    for (name, info) in header {
        if name == METADATA_KEY {
            if let Value::Object(meta) = info {
                for (k, v) in meta {
                    if let Value::String(s) = v {
                        result.metadata.insert(k, s);
                    }
                }
            }
            continue;
        }
        let dtype = info["dtype"].as_str().unwrap_or("?");
        if dtype != "F32" {
            return Err(invalid(format!("tensor '{name}' has dtype {dtype}; only F32 is supported")));
        }
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .ok_or_else(|| invalid(format!("tensor '{name}' has no shape")))?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize).ok_or_else(|| invalid(format!("bad shape for '{name}'"))))
            .collect::<io::Result<_>>()?;
        let offsets = info["data_offsets"].as_array().filter(|o| o.len() == 2);
        let (begin, end) = match offsets.map(|o| (o[0].as_u64(), o[1].as_u64())) {
            Some((Some(b), Some(e))) => (b as usize, e as usize),
            _ => return Err(invalid(format!("bad data_offsets for '{name}'"))),
        };
        let numel: usize = shape.iter().product();
        if begin > end || end > data.len() || end - begin != numel * 4 {
            return Err(invalid(format!(
                "tensor '{name}': offsets [{begin}, {end}) don't match shape {shape:?} (data is {} bytes)",
                data.len()
            )));
        }
        let values = data[begin..end].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        result.tensors.insert(name, Tensor::new(values, &shape));
    }
    Ok(result)
}

pub fn load(path: impl AsRef<Path>) -> io::Result<SafeTensors> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    deserialize(&bytes)
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let a = Tensor::new(vec![1.0, -2.5, 3.25, 4.0, 5.0, 6.0], &[2, 3]);
        let b = Tensor::new(vec![7.0], &[1]);
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        let bytes = serialize(&[("h.0.weight", &a), ("bias", &b)], &meta);
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        assert_eq!(header_len % 8, 0, "tensor data must start aligned");

        let mut st = deserialize(&bytes).unwrap();
        assert_eq!(st.metadata, meta);
        assert_eq!(st.take("h.0.weight").unwrap(), a);
        assert_eq!(st.take("bias").unwrap(), b);
        assert!(st.take("missing").is_err());
    }

    #[test]
    fn reads_hand_written_file() {
        // A file built byte-by-byte the way the Python `safetensors` package writes it.
        let header = br#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.0f32).to_le_bytes());
        let st = deserialize(&bytes).unwrap();
        assert_eq!(st.tensors["x"].data(), &[1.5, -2.0]);
    }

    #[test]
    fn rejects_corrupt_files() {
        assert!(deserialize(&[1, 2, 3]).is_err());
        let header = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 8]);
        assert!(deserialize(&bytes).is_err(), "shape needs 16 bytes, offsets give 8");
        let header = br#"{"x":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 8]);
        assert!(deserialize(&bytes).unwrap_err().to_string().contains("F16"));
    }
}

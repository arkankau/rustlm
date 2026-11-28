//! safetensors reader/writer: [u64 n][n byte json header][raw data]

use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::Path,
};

use serde_json::{json, Map, Value};

use crate::Tensor;

const METADATA_KEY: &str = "__metadata__";

#[derive(Debug, Default)]
pub struct SafeTensors {
    pub tensors: BTreeMap<String, Tensor>,
    pub metadata: BTreeMap<String, String>,
}

impl SafeTensors {
    pub fn take(&mut self, name: &str) -> io::Result<Tensor> {
        self.tensors
            .remove(name)
            .ok_or_else(|| invalid(format!("missing tensor '{name}'")))
    }
}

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
    let mut header_bytes =
        serde_json::to_vec(&Value::Object(header)).expect("header is valid JSON");
    // pad so the data starts 8-byte aligned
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
    // write to a tmp file then rename, so a crash can't leave half a file
    let path = path.as_ref();
    let tmp = path.with_extension("safetensors.tmp");
    let mut f = fs::File::create(&tmp)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    fs::rename(&tmp, path)
}

/// only reads F32 tensors
pub fn deserialize(bytes: &[u8]) -> io::Result<SafeTensors> {
    if bytes.len() < 8 {
        return Err(invalid("file too short for safetensors header".into()));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| {
            invalid(format!(
                "header length {header_len} exceeds file size {}",
                bytes.len()
            ))
        })?;
    let header: Map<String, Value> = serde_json::from_slice(&bytes[8..data_start])
        .map_err(|e| invalid(format!("bad safetensors header: {e}")))?;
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
            return Err(invalid(format!(
                "tensor '{name}' has dtype {dtype}; only F32 is supported"
            )));
        }
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .ok_or_else(|| invalid(format!("tensor '{name}' has no shape")))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .map(|d| d as usize)
                    .ok_or_else(|| invalid(format!("bad shape for '{name}'")))
            })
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
        let values = data[begin..end]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        result.tensors.insert(name, Tensor::new(values, &shape));
    }
    Ok(result)
}

pub fn load(path: impl AsRef<Path>) -> io::Result<SafeTensors> {
    let path = path.as_ref();
    let bytes =
        fs::read(path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    deserialize(&bytes)
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

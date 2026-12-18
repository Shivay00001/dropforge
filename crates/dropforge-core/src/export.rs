use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::blueprint::ModelBlueprint;
use crate::error::{DropForgeError, Result};
use crate::tokenizer::TokenizerArtifact;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedArtifactInfo {
    pub format: String,
    pub path: String,
    pub size_bytes: u64,
    pub tensor_count: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Writes tensors in standard HuggingFace Safetensors format (8-byte LE header len + JSON + raw F32 bytes).
pub fn write_safetensors(
    out_path: &Path,
    tensors: &[TensorEntry],
    metadata: Option<BTreeMap<String, String>>,
) -> Result<ExportedArtifactInfo> {
    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        header_map.insert("__metadata__".to_string(), serde_json::to_value(meta)?);
    }

    let mut offset = 0usize;
    let mut payload = Vec::new();
    for t in tensors {
        let expected: usize = t.shape.iter().product();
        if expected != t.data.len() {
            return Err(DropForgeError::Export(format!(
                "Tensor '{}' shape {:?} expects {} elems, got {}",
                t.name,
                t.shape,
                expected,
                t.data.len()
            )));
        }
        let byte_len = t.data.len() * 4;
        let end = offset + byte_len;
        header_map.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": t.shape,
                "data_offsets": [offset, end]
            }),
        );
        for &v in &t.data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    // Pad JSON header to 8-byte alignment with spaces per safetensors spec
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let tmp_path = out_path.with_extension("safetensors.tmp");
    let mut hasher = Sha256::new();
    {
        let mut f = File::create(&tmp_path)?;
        let hlen = (header_bytes.len() as u64).to_le_bytes();
        f.write_all(&hlen)?;
        f.write_all(&header_bytes)?;
        f.write_all(&payload)?;
        f.sync_all()?;

        hasher.update(&hlen);
        hasher.update(&header_bytes);
        hasher.update(&payload);
    }
    std::fs::rename(&tmp_path, out_path)?;
    let sha256 = hex::encode(hasher.finalize());
    let size_bytes = std::fs::metadata(out_path)?.len();

    Ok(ExportedArtifactInfo {
        format: "safetensors".into(),
        path: out_path.display().to_string(),
        size_bytes,
        tensor_count: tensors.len(),
        sha256,
    })
}

/// Validates a Safetensors file header and byte offsets cleanly.
pub fn inspect_safetensors(path: &Path) -> Result<(usize, Vec<String>)> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < 8 {
        return Err(DropForgeError::Export("File too small for safetensors".into()));
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || 8 + header_len > file_len || header_len > 64 * 1024 * 1024 {
        return Err(DropForgeError::Export("Invalid safetensors header length".into()));
    }
    let mut hbuf = vec![0u8; header_len as usize];
    f.read_exact(&mut hbuf)?;
    let val: serde_json::Value = serde_json::from_slice(&hbuf)
        .map_err(|e| DropForgeError::Export(format!("Invalid safetensors JSON header: {e}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| DropForgeError::Export("Safetensors header is not an object".into()))?;
    let mut names = Vec::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let offsets = v
            .get("data_offsets")
            .and_then(|d| d.as_array())
            .ok_or_else(|| DropForgeError::Export(format!("Missing data_offsets on '{k}'")))?;
        if offsets.len() != 2 {
            return Err(DropForgeError::Export(format!("Invalid data_offsets on '{k}'")));
        }
        let end = offsets[1].as_u64().unwrap_or(u64::MAX);
        if 8 + header_len + end > file_len {
            return Err(DropForgeError::Export(format!("Tensor '{k}' out of file bounds")));
        }
        names.push(k.clone());
    }
    Ok((names.len(), names))
}

/// Writes a GGUF v3 binary file with architecture metadata, tokenizer metadata, and 32-byte aligned F32 tensors.
pub fn write_gguf_v3(
    out_path: &Path,
    blueprint: &ModelBlueprint,
    tokenizer: &TokenizerArtifact,
    tensors: &[TensorEntry],
) -> Result<ExportedArtifactInfo> {
    let mut buf = Vec::new();
    // Magic + Version 3
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());

    let kv_count: u64 = 12;
    buf.extend_from_slice(&kv_count.to_le_bytes());

    let arch = "llama";
    write_gguf_kv_str(&mut buf, "general.architecture", arch);
    write_gguf_kv_str(&mut buf, "general.name", &blueprint.name);
    write_gguf_kv_u32(&mut buf, "llama.context_length", blueprint.context_length as u32);
    write_gguf_kv_u32(&mut buf, "llama.embedding_length", blueprint.d_model as u32);
    write_gguf_kv_u32(&mut buf, "llama.block_count", blueprint.n_layers as u32);
    write_gguf_kv_u32(&mut buf, "llama.attention.head_count", blueprint.n_heads as u32);
    write_gguf_kv_u32(&mut buf, "llama.attention.head_count_kv", blueprint.n_kv_heads as u32);
    write_gguf_kv_u32(&mut buf, "llama.feed_forward_length", blueprint.d_ff as u32);
    write_gguf_kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");
    write_gguf_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &tokenizer.id_to_token);
    write_gguf_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", tokenizer.bos_id());
    write_gguf_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", tokenizer.eos_id());

    // Tensor descriptors (note: GGUF stores dims in reverse order [cols, rows] or [n_dims])
    let mut tensor_offset = 0u64;
    for t in tensors {
        write_gguf_str(&mut buf, &t.name);
        let ndims = t.shape.len() as u32;
        buf.extend_from_slice(&ndims.to_le_bytes());
        for &dim in t.shape.iter().rev() {
            buf.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        // GGML_TYPE_F32 = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&tensor_offset.to_le_bytes());

        let raw_bytes = (t.data.len() * 4) as u64;
        let aligned = (raw_bytes + 31) & !31;
        tensor_offset += aligned;
    }

    // Align tensor data block start to 32 bytes
    while buf.len() % 32 != 0 {
        buf.push(0);
    }

    for t in tensors {
        for &v in &t.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }

    let tmp_path = out_path.with_extension("gguf.tmp");
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&buf)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp_path, out_path)?;

    let mut hasher = Sha256::new();
    hasher.update(&buf);
    let sha256 = hex::encode(hasher.finalize());

    Ok(ExportedArtifactInfo {
        format: "gguf_v3".into(),
        path: out_path.display().to_string(),
        size_bytes: buf.len() as u64,
        tensor_count: tensors.len(),
        sha256,
    })
}

/// Validates GGUF magic, version, and header counts.
pub fn inspect_gguf(path: &Path) -> Result<(u32, u64, u64)> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 24];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"GGUF" {
        return Err(DropForgeError::Export("Invalid GGUF magic".into()));
    }
    let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let tensor_count = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    let kv_count = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    Ok((version, tensor_count, kv_count))
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn write_gguf_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    write_gguf_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    write_gguf_str(buf, val);
}

fn write_gguf_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    write_gguf_str(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
    buf.extend_from_slice(&val.to_le_bytes());
}

fn write_gguf_kv_str_array(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
    write_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
    buf.extend_from_slice(&8u32.to_le_bytes()); // elem type STRING
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        write_gguf_str(buf, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::TokenizerTrainConfig;

    #[test]
    fn roundtrips_safetensors_and_gguf_v3() {
        let dir = std::env::temp_dir().join("dropforge_export_test");
        let _ = std::fs::create_dir_all(&dir);

        let tensors = vec![
            TensorEntry {
                name: "tok_embeddings.weight".into(),
                shape: vec![32, 8],
                data: vec![0.1; 256],
            },
            TensorEntry {
                name: "output_norm.weight".into(),
                shape: vec![8],
                data: vec![1.0; 8],
            },
        ];

        let st_path = dir.join("model.safetensors");
        let info = write_safetensors(&st_path, &tensors, None).unwrap();
        assert_eq!(info.tensor_count, 2);
        let (cnt, names) = inspect_safetensors(&st_path).unwrap();
        assert_eq!(cnt, 2);
        assert!(names.contains(&"tok_embeddings.weight".to_string()));

        let corpus = vec!["hello world dropforge transformer model".to_string()];
        let tok = TokenizerArtifact::train(
            TokenizerTrainConfig {
                vocab_size: 272,
                min_frequency: 1,
                ..Default::default()
            },
            &corpus,
        )
        .unwrap();
        let bp = ModelBlueprint::preset("nano-gpt", tok.id_to_token.len());
        let gguf_path = dir.join("model.gguf");
        let ginfo = write_gguf_v3(&gguf_path, &bp, &tok, &tensors).unwrap();
        assert_eq!(ginfo.tensor_count, 2);
        let (ver, tcnt, kvcnt) = inspect_gguf(&gguf_path).unwrap();
        assert_eq!(ver, 3);
        assert_eq!(tcnt, 2);
        assert_eq!(kvcnt, 12);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

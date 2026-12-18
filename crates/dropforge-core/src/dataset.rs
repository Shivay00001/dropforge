use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::Path;

use crate::error::{DropForgeError, Result};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSchemaKind {
    PretrainText,
    SftInstruction,
    ChatMessages,
    DpoPreference,
    TabularCsv,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetProfile {
    pub filename: String,
    pub format: String,
    pub schema_kind: DatasetSchemaKind,
    pub total_records: usize,
    pub valid_records: usize,
    pub duplicate_records: usize,
    pub empty_or_malformed: usize,
    pub total_bytes: u64,
    pub total_chars: usize,
    pub estimated_tokens: usize,
    pub secret_hits: usize,
    pub recommended_task: String,
    pub sample_previews: Vec<String>,
    pub sha256: String,
}

/// Profiles any uploaded or watched dataset file (`.txt`, `.md`, `.jsonl`, `.json`, `.csv`)
/// and extracts normalized training texts for downstream tokenization and training.
pub fn profile_dataset_file(path: &Path) -> Result<(DatasetProfile, Vec<String>)> {
    if !path.exists() {
        return Err(DropForgeError::NotFound(format!(
            "Dataset not found: {}",
            path.display()
        )));
    }
    let raw = std::fs::read_to_string(path)?;
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dataset")
        .to_string();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("txt")
        .to_ascii_lowercase();

    profile_dataset_str(&filename, &ext, &raw)
}

pub fn profile_dataset_str(
    filename: &str,
    ext: &str,
    raw: &str,
) -> Result<(DatasetProfile, Vec<String>)> {
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let sha256 = hex::encode(hasher.finalize());

    let secret_re = Regex::new(r"(?i)(sk-[a-zA-Z0-9]{16,}|ghp_[a-zA-Z0-9]{20,}|-----BEGIN [A-Z ]+ PRIVATE KEY-----)").unwrap();

    let mut texts = Vec::new();
    let mut total_records = 0usize;
    let mut empty_or_malformed = 0usize;
    let mut duplicate_records = 0usize;
    let mut secret_hits = 0usize;
    let mut seen_hashes = HashSet::new();

    let mut has_dpo = false;
    let mut has_chat = false;
    let mut has_sft = false;

    match ext {
        "jsonl" => {
            for line in raw.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                total_records += 1;
                match serde_json::from_str::<serde_json::Value>(t) {
                    Ok(val) => {
                        if let Some(extracted) = extract_json_record(&val, &mut has_dpo, &mut has_chat, &mut has_sft) {
                            if secret_re.is_match(&extracted) {
                                secret_hits += 1;
                            }
                            let h = hash_str(&extracted);
                            if !seen_hashes.insert(h) {
                                duplicate_records += 1;
                            }
                            texts.push(extracted);
                        } else {
                            empty_or_malformed += 1;
                        }
                    }
                    Err(_) => {
                        empty_or_malformed += 1;
                    }
                }
            }
        }
        "json" => {
            let val: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
                DropForgeError::InvalidInput(format!("Invalid JSON dataset: {e}"))
            })?;
            let items = match val {
                serde_json::Value::Array(arr) => arr,
                other => vec![other],
            };
            for item in items {
                total_records += 1;
                if let Some(extracted) = extract_json_record(&item, &mut has_dpo, &mut has_chat, &mut has_sft) {
                    if secret_re.is_match(&extracted) {
                        secret_hits += 1;
                    }
                    let h = hash_str(&extracted);
                    if !seen_hashes.insert(h) {
                        duplicate_records += 1;
                    }
                    texts.push(extracted);
                } else {
                    empty_or_malformed += 1;
                }
            }
        }
        "csv" => {
            let mut lines = raw.lines();
            let header = lines.next().unwrap_or("");
            let cols: Vec<&str> = header.split(',').map(|c| c.trim()).collect();
            for line in lines {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                total_records += 1;
                let parts: Vec<&str> = t.split(',').map(|p| p.trim()).collect();
                let formatted = if !cols.is_empty() && parts.len() == cols.len() {
                    cols.iter()
                        .zip(parts.iter())
                        .map(|(k, v)| format!("{k}: {v}"))
                        .collect::<Vec<_>>()
                        .join(" | ")
                } else {
                    t.to_string()
                };
                if secret_re.is_match(&formatted) {
                    secret_hits += 1;
                }
                let h = hash_str(&formatted);
                if !seen_hashes.insert(h) {
                    duplicate_records += 1;
                }
                texts.push(formatted);
            }
        }
        _ => {
            for line in raw.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                total_records += 1;
                if secret_re.is_match(t) {
                    secret_hits += 1;
                }
                let h = hash_str(t);
                if !seen_hashes.insert(h) {
                    duplicate_records += 1;
                }
                texts.push(t.to_string());
            }
        }
    }

    let schema_kind = if has_dpo {
        DatasetSchemaKind::DpoPreference
    } else if has_chat {
        DatasetSchemaKind::ChatMessages
    } else if has_sft {
        DatasetSchemaKind::SftInstruction
    } else if ext == "csv" {
        DatasetSchemaKind::TabularCsv
    } else {
        DatasetSchemaKind::PretrainText
    };

    let recommended_task = match schema_kind {
        DatasetSchemaKind::DpoPreference => "dpo_finetune",
        DatasetSchemaKind::ChatMessages | DatasetSchemaKind::SftInstruction => "lora_sft",
        DatasetSchemaKind::TabularCsv => "sft_or_classifier",
        DatasetSchemaKind::PretrainText => "pretrain_causal_lm",
    }
    .to_string();

    let total_chars: usize = texts.iter().map(|s| s.chars().count()).sum();
    let estimated_tokens = (total_chars / 4).max(texts.len());
    let sample_previews = texts
        .iter()
        .take(3)
        .map(|s| s.chars().take(160).collect())
        .collect();

    let profile = DatasetProfile {
        filename: filename.to_string(),
        format: ext.to_string(),
        schema_kind,
        total_records,
        valid_records: texts.len(),
        duplicate_records,
        empty_or_malformed,
        total_bytes: raw.len() as u64,
        total_chars,
        estimated_tokens,
        secret_hits,
        recommended_task,
        sample_previews,
        sha256,
    };

    Ok((profile, texts))
}

fn extract_json_record(
    val: &serde_json::Value,
    has_dpo: &mut bool,
    has_chat: &mut bool,
    has_sft: &mut bool,
) -> Option<String> {
    if let Some(s) = val.as_str() {
        let t = s.trim();
        return if t.is_empty() { None } else { Some(t.to_string()) };
    }
    let obj = val.as_object()?;
    if obj.contains_key("chosen") && obj.contains_key("rejected") {
        *has_dpo = true;
        let prompt = obj.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let chosen = obj.get("chosen").and_then(|v| v.as_str()).unwrap_or("");
        if chosen.is_empty() {
            return None;
        }
        return Some(format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{chosen}<|im_end|>"));
    }
    if let Some(msgs) = obj.get("messages").and_then(|v| v.as_array()) {
        *has_chat = true;
        let mut out = String::new();
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
            out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
        return if out.trim().is_empty() { None } else { Some(out) };
    }
    if obj.contains_key("instruction") || obj.contains_key("prompt") {
        *has_sft = true;
        let prompt = obj
            .get("instruction")
            .or_else(|| obj.get("prompt"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let input = obj.get("input").and_then(|v| v.as_str()).unwrap_or("");
        let output = obj
            .get("output")
            .or_else(|| obj.get("response"))
            .or_else(|| obj.get("completion"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let combined_prompt = if input.is_empty() {
            prompt.to_string()
        } else {
            format!("{prompt}\n{input}")
        };
        if combined_prompt.trim().is_empty() && output.trim().is_empty() {
            return None;
        }
        return Some(format!(
            "<|im_start|>user\n{combined_prompt}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        ));
    }
    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
        let t = text.trim();
        return if t.is_empty() { None } else { Some(t.to_string()) };
    }
    None
}

fn hash_str(s: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_sft_jsonl_and_detects_duplicates_and_secrets() {
        let sample = r#"{"instruction":"Say hi","output":"Hello!"}
{"instruction":"Say hi","output":"Hello!"}
{"instruction":"Key","output":"sk-abcdefghijklmnopqrstuv"}
{malformed}
"#;
        let (prof, texts) = profile_dataset_str("train.jsonl", "jsonl", sample).unwrap();
        assert_eq!(prof.schema_kind, DatasetSchemaKind::SftInstruction);
        assert_eq!(prof.total_records, 4);
        assert_eq!(prof.valid_records, 3);
        assert_eq!(prof.duplicate_records, 1);
        assert_eq!(prof.empty_or_malformed, 1);
        assert_eq!(prof.secret_hits, 1);
        assert_eq!(texts.len(), 3);
    }
}

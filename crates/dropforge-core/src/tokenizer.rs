use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use unicode_segmentation::UnicodeSegmentation;

use crate::error::{DropForgeError, Result};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerAlgorithm {
    ByteBpe,
    WordPiece,
    Unigram,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PreTokenizerMode {
    ByteLevel,
    Whitespace,
    Cl100kLite,
    Punctuation,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationMode {
    None,
    Lowercase,
    CollapseWhitespace,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerTrainConfig {
    pub name: String,
    pub algorithm: TokenizerAlgorithm,
    pub vocab_size: usize,
    pub min_frequency: usize,
    pub pre_tokenizer: PreTokenizerMode,
    pub normalization: NormalizationMode,
    pub special_tokens: Vec<String>,
    pub chat_template: Option<String>,
}

impl Default for TokenizerTrainConfig {
    fn default() -> Self {
        Self {
            name: "dropforge-bpe".to_string(),
            algorithm: TokenizerAlgorithm::ByteBpe,
            vocab_size: 512,
            min_frequency: 2,
            pre_tokenizer: PreTokenizerMode::Cl100kLite,
            normalization: NormalizationMode::None,
            special_tokens: vec![
                "<pad>".into(),
                "<bos>".into(),
                "<eos>".into(),
                "<unk>".into(),
                "<|im_start|>".into(),
                "<|im_end|>".into(),
                "<tool_call>".into(),
                "<tool_result>".into(),
            ],
            chat_template: Some(
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}".into(),
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerDiagnostics {
    pub vocab_size: usize,
    pub merge_count: usize,
    pub special_token_count: usize,
    pub fertility: f64,
    pub compression_ratio: f64,
    pub oov_rate: f64,
    pub avg_token_length: f64,
    pub roundtrip_verified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenPiece {
    pub id: u32,
    pub token: String,
    pub byte_len: usize,
    pub is_special: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerArtifact {
    pub config: TokenizerTrainConfig,
    pub vocab: BTreeMap<String, u32>,
    pub id_to_token: Vec<String>,
    /// Ordered merges for ByteBpe ("tok_a tok_b")
    pub merges: Vec<String>,
    /// Scores for Unigram log-probs or WordPiece weights
    pub scores: Vec<f64>,
    pub diagnostics: TokenizerDiagnostics,
}

impl TokenizerArtifact {
    /// Trains a Byte-Level BPE, WordPiece, or Unigram tokenizer from scratch on `corpus`.
    pub fn train(config: TokenizerTrainConfig, corpus: &[String]) -> Result<Self> {
        if config.vocab_size < 270 && config.algorithm == TokenizerAlgorithm::ByteBpe {
            return Err(DropForgeError::Tokenizer(
                "Byte-Level BPE vocab_size must be at least 270 (256 byte symbols + special tokens)".into(),
            ));
        }
        if config.vocab_size < 32 {
            return Err(DropForgeError::Tokenizer(
                "vocab_size must be at least 32".into(),
            ));
        }
        let non_empty: Vec<String> = corpus
            .iter()
            .map(|s| normalize_text(s, config.normalization))
            .filter(|s| !s.is_empty())
            .collect();
        if non_empty.is_empty() {
            return Err(DropForgeError::Tokenizer(
                "Cannot train tokenizer on an empty corpus".into(),
            ));
        }

        let mut artifact = match config.algorithm {
            TokenizerAlgorithm::ByteBpe => train_byte_bpe(&config, &non_empty),
            TokenizerAlgorithm::WordPiece => train_wordpiece(&config, &non_empty),
            TokenizerAlgorithm::Unigram => train_unigram(&config, &non_empty),
        }?;

        artifact.diagnostics = artifact.evaluate_corpus(&non_empty);
        Ok(artifact)
    }

    pub fn special_token_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    pub fn bos_id(&self) -> u32 {
        self.special_token_id("<bos>").unwrap_or(1)
    }

    pub fn eos_id(&self) -> u32 {
        self.special_token_id("<eos>").unwrap_or(2)
    }

    pub fn pad_id(&self) -> u32 {
        self.special_token_id("<pad>").unwrap_or(0)
    }

    pub fn unk_id(&self) -> u32 {
        self.special_token_id("<unk>").unwrap_or(3)
    }

    /// Encodes arbitrary UTF-8 text (preserving special tokens verbatim).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let normalized = normalize_text(text, self.config.normalization);
        let segments = split_preserving_specials(&normalized, &self.config.special_tokens);
        let mut ids = Vec::new();
        for (is_special, seg) in segments {
            if is_special {
                if let Some(&id) = self.vocab.get(&seg) {
                    ids.push(id);
                }
                continue;
            }
            let pieces = pre_tokenize(&seg, self.config.pre_tokenizer);
            for piece in pieces {
                match self.config.algorithm {
                    TokenizerAlgorithm::ByteBpe => {
                        self.encode_bpe_piece(&piece, &mut ids);
                    }
                    TokenizerAlgorithm::WordPiece => {
                        self.encode_wordpiece_piece(&piece, &mut ids);
                    }
                    TokenizerAlgorithm::Unigram => {
                        self.encode_unigram_piece(&piece, &mut ids);
                    }
                }
            }
        }
        ids
    }

    /// Encodes and returns detailed per-token metadata for the interactive UI inspector.
    pub fn encode_detailed(&self, text: &str) -> Vec<TokenPiece> {
        self.encode(text)
            .into_iter()
            .map(|id| {
                let tok = self
                    .id_to_token
                    .get(id as usize)
                    .cloned()
                    .unwrap_or_else(|| "<unk>".to_string());
                let is_special = self.config.special_tokens.iter().any(|s| s == &tok);
                let byte_len = match self.config.algorithm {
                    TokenizerAlgorithm::ByteBpe if !is_special => decode_bpe_symbol(&tok).len(),
                    _ => tok.len(),
                };
                TokenPiece {
                    id,
                    token: tok,
                    byte_len,
                    is_special,
                }
            })
            .collect()
    }

    /// Decodes token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32]) -> String {
        match self.config.algorithm {
            TokenizerAlgorithm::ByteBpe => {
                let mut raw_bytes = Vec::new();
                let mut out = String::new();
                for &id in ids {
                    let Some(tok) = self.id_to_token.get(id as usize) else {
                        continue;
                    };
                    if self.config.special_tokens.iter().any(|s| s == tok) {
                        if !raw_bytes.is_empty() {
                            out.push_str(&String::from_utf8_lossy(&raw_bytes));
                            raw_bytes.clear();
                        }
                        out.push_str(tok);
                    } else {
                        raw_bytes.extend_from_slice(&decode_bpe_symbol(tok));
                    }
                }
                if !raw_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&raw_bytes));
                }
                out
            }
            TokenizerAlgorithm::WordPiece => {
                let mut out = String::new();
                for &id in ids {
                    let Some(tok) = self.id_to_token.get(id as usize) else {
                        continue;
                    };
                    if let Some(cont) = tok.strip_prefix("##") {
                        out.push_str(cont);
                    } else if tok == "<sp>" {
                        out.push(' ');
                    } else {
                        out.push_str(tok);
                    }
                }
                out
            }
            TokenizerAlgorithm::Unigram => {
                let mut out = String::new();
                for &id in ids {
                    if let Some(tok) = self.id_to_token.get(id as usize) {
                        out.push_str(&tok.replace('▁', " "));
                    }
                }
                out
            }
        }
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = piece.as_bytes().iter().map(|&b| byte_to_sym(b)).collect();
        if syms.is_empty() {
            return;
        }
        // Apply learned merges greedily by rank
        let mut rank_map: HashMap<(&str, &str), usize> = HashMap::with_capacity(self.merges.len());
        for (idx, m) in self.merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                rank_map.insert((a, b), idx);
            }
        }
        while syms.len() >= 2 {
            let mut best_idx = None;
            let mut best_rank = usize::MAX;
            for i in 0..(syms.len() - 1) {
                if let Some(&r) = rank_map.get(&(syms[i].as_str(), syms[i + 1].as_str())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(pos) = best_idx else {
                break;
            };
            let merged = format!("{}{}", syms[pos], syms[pos + 1]);
            syms[pos] = merged;
            syms.remove(pos + 1);
        }
        let unk = self.unk_id();
        for s in syms {
            out.push(*self.vocab.get(&s).unwrap_or(&unk));
        }
    }

    fn encode_wordpiece_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece == " " {
            if let Some(&id) = self.vocab.get("<sp>") {
                out.push(id);
                return;
            }
        }
        let chars: Vec<char> = piece.chars().collect();
        let mut start = 0usize;
        let unk = self.unk_id();
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while end > start {
                let sub: String = chars[start..end].iter().collect();
                let candidate = if start == 0 {
                    sub
                } else {
                    format!("##{sub}")
                };
                if let Some(&id) = self.vocab.get(&candidate) {
                    found = Some((id, end));
                    break;
                }
                end -= 1;
            }
            if let Some((id, next_start)) = found {
                out.push(id);
                start = next_start;
            } else {
                out.push(unk);
                start += 1;
            }
        }
    }

    fn encode_unigram_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let escaped = piece.replace(' ', "▁");
        let chars: Vec<char> = escaped.chars().collect();
        let n = chars.len();
        if n == 0 {
            return;
        }
        // Viterbi DP over character positions
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut back = vec![(0usize, self.unk_id()); n + 1];
        best_score[0] = 0.0;
        let unk = self.unk_id();

        for i in 0..n {
            if best_score[i].is_infinite() && best_score[i].is_sign_negative() {
                continue;
            }
            let max_len = (n - i).min(24);
            let mut matched = false;
            for len in 1..=max_len {
                let sub: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.vocab.get(&sub) {
                    matched = true;
                    let sc = self.scores.get(id as usize).copied().unwrap_or(-10.0);
                    let cand = best_score[i] + sc;
                    if cand > best_score[i + len] {
                        best_score[i + len] = cand;
                        back[i + len] = (i, id);
                    }
                }
            }
            if !matched {
                let cand = best_score[i] - 25.0;
                if cand > best_score[i + 1] {
                    best_score[i + 1] = cand;
                    back[i + 1] = (i, unk);
                }
            }
        }

        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let (prev, id) = back[cur];
            rev.push(id);
            cur = prev;
        }
        rev.reverse();
        out.extend(rev);
    }

    pub fn evaluate_corpus(&self, texts: &[String]) -> TokenizerDiagnostics {
        let mut total_tokens = 0usize;
        let mut total_words = 0usize;
        let mut total_bytes = 0usize;
        let mut unk_count = 0usize;
        let mut roundtrip_verified = true;
        let unk = self.unk_id();

        for (i, t) in texts.iter().enumerate() {
            let ids = self.encode(t);
            total_tokens += ids.len();
            total_words += t.split_whitespace().count().max(1);
            total_bytes += t.len();
            unk_count += ids.iter().filter(|&&id| id == unk).count();
            if i < 32 && self.config.algorithm == TokenizerAlgorithm::ByteBpe {
                let decoded = self.decode(&ids);
                if decoded != *t {
                    roundtrip_verified = false;
                }
            }
        }

        let fertility = total_tokens as f64 / total_words.max(1) as f64;
        let compression_ratio = total_bytes as f64 / total_tokens.max(1) as f64;
        let oov_rate = unk_count as f64 / total_tokens.max(1) as f64;
        let avg_token_length = self
            .id_to_token
            .iter()
            .map(|t| t.chars().count() as f64)
            .sum::<f64>()
            / self.id_to_token.len().max(1) as f64;

        TokenizerDiagnostics {
            vocab_size: self.id_to_token.len(),
            merge_count: self.merges.len(),
            special_token_count: self.config.special_tokens.len(),
            fertility,
            compression_ratio,
            oov_rate,
            avg_token_length,
            roundtrip_verified,
        }
    }

    /// Exports standard HuggingFace `tokenizer.json` representation.
    pub fn to_huggingface_json(&self) -> serde_json::Value {
        let added_tokens: Vec<serde_json::Value> = self
            .config
            .special_tokens
            .iter()
            .filter_map(|t| {
                self.vocab.get(t).map(|&id| {
                    serde_json::json!({
                        "id": id,
                        "content": t,
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": false,
                        "special": true
                    })
                })
            })
            .collect();

        let model_type = match self.config.algorithm {
            TokenizerAlgorithm::ByteBpe => "BPE",
            TokenizerAlgorithm::WordPiece => "WordPiece",
            TokenizerAlgorithm::Unigram => "Unigram",
        };

        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": {
                "type": format!("{:?}", self.config.normalization)
            },
            "pre_tokenizer": {
                "type": format!("{:?}", self.config.pre_tokenizer)
            },
            "model": {
                "type": model_type,
                "vocab": self.vocab,
                "merges": self.merges,
            },
            "chat_template": self.config.chat_template,
            "dropforge_diagnostics": self.diagnostics
        })
    }
}

/// Reversible byte-to-Unicode mapping (GPT-2 style printable mapping so BPE tokens are valid UTF-8).
fn byte_to_sym(b: u8) -> String {
    let cp: u32 = match b {
        b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as u32,
        0..=32 => 256 + b as u32,
        127..=160 => 256 + 33 + (b as u32 - 127),
        0xAD => 256 + 33 + 34,
    };
    char::from_u32(cp).unwrap().to_string()
}

fn decode_bpe_symbol(tok: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(tok.len());
    for ch in tok.chars() {
        let cp = ch as u32;
        let b = match cp {
            33..=126 | 0xA1..=0xAC | 0xAE..=0xFF => cp as u8,
            256..=288 => (cp - 256) as u8,
            289..=322 => (cp - 289 + 127) as u8,
            323 => 0xAD,
            _ => continue,
        };
        out.push(b);
    }
    out
}

fn normalize_text(s: &str, mode: NormalizationMode) -> String {
    match mode {
        NormalizationMode::None => s.to_string(),
        NormalizationMode::Lowercase => s.to_lowercase(),
        NormalizationMode::CollapseWhitespace => s.split_whitespace().collect::<Vec<_>>().join(" "),
    }
}

fn split_preserving_specials(text: &str, specials: &[String]) -> Vec<(bool, String)> {
    if specials.is_empty() {
        return vec![(false, text.to_string())];
    }
    let mut sorted = specials.to_vec();
    sorted.sort_by(|a, b| b.len().cmp(&a.len()));

    let mut out = Vec::new();
    let mut idx = 0usize;
    let mut plain_start = 0usize;

    while idx < text.len() {
        let rest = &text[idx..];
        let mut matched: Option<&str> = None;
        for sp in &sorted {
            if !sp.is_empty() && rest.starts_with(sp.as_str()) {
                matched = Some(sp.as_str());
                break;
            }
        }
        if let Some(sp) = matched {
            if idx > plain_start {
                out.push((false, text[plain_start..idx].to_string()));
            }
            out.push((true, sp.to_string()));
            idx += sp.len();
            plain_start = idx;
        } else {
            let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            idx += ch_len;
        }
    }
    if plain_start < text.len() {
        out.push((false, text[plain_start..].to_string()));
    }
    out
}

fn pre_tokenize(text: &str, mode: PreTokenizerMode) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    match mode {
        PreTokenizerMode::ByteLevel => vec![text.to_string()],
        PreTokenizerMode::Whitespace => {
            let mut out = Vec::new();
            let mut cur = String::new();
            for ch in text.chars() {
                if ch.is_whitespace() {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                    out.push(ch.to_string());
                } else {
                    cur.push(ch);
                }
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            out
        }
        PreTokenizerMode::Cl100kLite | PreTokenizerMode::Punctuation => {
            let mut out = Vec::new();
            let mut cur = String::new();
            let mut prev_kind: Option<u8> = None;
            for g in text.graphemes(true) {
                let ch = g.chars().next().unwrap_or(' ');
                let kind = if ch.is_whitespace() {
                    0
                } else if ch.is_alphanumeric() || ch == '_' {
                    1
                } else {
                    2
                };
                if let Some(pk) = prev_kind {
                    if pk != kind || (kind == 2 && mode == PreTokenizerMode::Punctuation) {
                        if !cur.is_empty() {
                            out.push(std::mem::take(&mut cur));
                        }
                    }
                }
                cur.push_str(g);
                prev_kind = Some(kind);
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            out
        }
    }
}

fn train_byte_bpe(config: &TokenizerTrainConfig, corpus: &[String]) -> Result<TokenizerArtifact> {
    let mut vocab = BTreeMap::new();
    let mut id_to_token = Vec::new();

    for sp in &config.special_tokens {
        if !vocab.contains_key(sp) {
            let id = id_to_token.len() as u32;
            vocab.insert(sp.clone(), id);
            id_to_token.push(sp.clone());
        }
    }
    for b in 0u8..=255 {
        let sym = byte_to_sym(b);
        if !vocab.contains_key(&sym) {
            let id = id_to_token.len() as u32;
            vocab.insert(sym.clone(), id);
            id_to_token.push(sym);
        }
    }

    let mut word_counts: HashMap<Vec<String>, usize> = HashMap::new();
    for doc in corpus {
        for (is_sp, seg) in split_preserving_specials(doc, &config.special_tokens) {
            if is_sp {
                continue;
            }
            for piece in pre_tokenize(&seg, config.pre_tokenizer) {
                let syms: Vec<String> = piece.as_bytes().iter().map(|&b| byte_to_sym(b)).collect();
                if !syms.is_empty() {
                    *word_counts.entry(syms).or_insert(0) += 1;
                }
            }
        }
    }

    let mut words: Vec<(Vec<String>, usize)> = word_counts.into_iter().collect();
    let mut merges = Vec::new();

    while id_to_token.len() < config.vocab_size {
        let mut pair_freq: HashMap<(String, String), usize> = HashMap::new();
        for (syms, count) in &words {
            for w in syms.windows(2) {
                *pair_freq
                    .entry((w[0].clone(), w[1].clone()))
                    .or_insert(0) += *count;
            }
        }

        let best = pair_freq
            .into_iter()
            .filter(|(_, c)| *c >= config.min_frequency)
            .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));

        let Some(((a, b), _freq)) = best else {
            break;
        };

        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            let id = id_to_token.len() as u32;
            vocab.insert(merged.clone(), id);
            id_to_token.push(merged.clone());
        }
        merges.push(format!("{a} {b}"));

        for (syms, _) in &mut words {
            let mut i = 0;
            while i + 1 < syms.len() {
                if syms[i] == a && syms[i + 1] == b {
                    syms[i] = merged.clone();
                    syms.remove(i + 1);
                } else {
                    i += 1;
                }
            }
        }
    }

    let scores = vec![0.0; id_to_token.len()];
    Ok(TokenizerArtifact {
        config: config.clone(),
        vocab,
        id_to_token,
        merges,
        scores,
        diagnostics: TokenizerDiagnostics {
            vocab_size: 0,
            merge_count: 0,
            special_token_count: 0,
            fertility: 0.0,
            compression_ratio: 0.0,
            oov_rate: 0.0,
            avg_token_length: 0.0,
            roundtrip_verified: true,
        },
    })
}

fn train_wordpiece(config: &TokenizerTrainConfig, corpus: &[String]) -> Result<TokenizerArtifact> {
    let mut vocab = BTreeMap::new();
    let mut id_to_token = Vec::new();
    for sp in &config.special_tokens {
        if !vocab.contains_key(sp) {
            vocab.insert(sp.clone(), id_to_token.len() as u32);
            id_to_token.push(sp.clone());
        }
    }
    vocab.insert("<sp>".into(), id_to_token.len() as u32);
    id_to_token.push("<sp>".into());

    let mut word_counts: HashMap<Vec<String>, usize> = HashMap::new();
    for doc in corpus {
        for (is_sp, seg) in split_preserving_specials(doc, &config.special_tokens) {
            if is_sp {
                continue;
            }
            for piece in pre_tokenize(&seg, config.pre_tokenizer) {
                if piece == " " {
                    continue;
                }
                let mut syms = Vec::new();
                for (i, ch) in piece.chars().enumerate() {
                    let sym = if i == 0 {
                        ch.to_string()
                    } else {
                        format!("##{ch}")
                    };
                    if !vocab.contains_key(&sym) {
                        vocab.insert(sym.clone(), id_to_token.len() as u32);
                        id_to_token.push(sym.clone());
                    }
                    syms.push(sym);
                }
                if !syms.is_empty() {
                    *word_counts.entry(syms).or_insert(0) += 1;
                }
            }
        }
    }

    let mut words: Vec<(Vec<String>, usize)> = word_counts.into_iter().collect();
    let mut merges = Vec::new();

    while id_to_token.len() < config.vocab_size {
        let mut sym_freq: HashMap<String, usize> = HashMap::new();
        let mut pair_freq: HashMap<(String, String), usize> = HashMap::new();
        for (syms, count) in &words {
            for s in syms {
                *sym_freq.entry(s.clone()).or_insert(0) += *count;
            }
            for w in syms.windows(2) {
                *pair_freq
                    .entry((w[0].clone(), w[1].clone()))
                    .or_insert(0) += *count;
            }
        }

        let best = pair_freq
            .into_iter()
            .filter(|(_, c)| *c >= config.min_frequency)
            .max_by(|((a1, b1), c1), ((a2, b2), c2)| {
                let s1 = *c1 as f64 / ((sym_freq[a1] * sym_freq[b1]) as f64).max(1.0);
                let s2 = *c2 as f64 / ((sym_freq[a2] * sym_freq[b2]) as f64).max(1.0);
                s1.partial_cmp(&s2).unwrap_or(std::cmp::Ordering::Equal)
            });

        let Some(((a, b), _)) = best else {
            break;
        };
        let b_clean = b.strip_prefix("##").unwrap_or(&b);
        let merged = format!("{a}{b_clean}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged.clone(), id_to_token.len() as u32);
            id_to_token.push(merged.clone());
        }
        merges.push(format!("{a} {b}"));

        for (syms, _) in &mut words {
            let mut i = 0;
            while i + 1 < syms.len() {
                if syms[i] == a && syms[i + 1] == b {
                    syms[i] = merged.clone();
                    syms.remove(i + 1);
                } else {
                    i += 1;
                }
            }
        }
    }

    let scores = vec![0.0; id_to_token.len()];
    Ok(TokenizerArtifact {
        config: config.clone(),
        vocab,
        id_to_token,
        merges,
        scores,
        diagnostics: TokenizerDiagnostics {
            vocab_size: 0,
            merge_count: 0,
            special_token_count: 0,
            fertility: 0.0,
            compression_ratio: 0.0,
            oov_rate: 0.0,
            avg_token_length: 0.0,
            roundtrip_verified: false,
        },
    })
}

fn train_unigram(config: &TokenizerTrainConfig, corpus: &[String]) -> Result<TokenizerArtifact> {
    let mut sub_freq: HashMap<String, usize> = HashMap::new();
    let mut char_set = std::collections::BTreeSet::new();

    for doc in corpus {
        for (is_sp, seg) in split_preserving_specials(doc, &config.special_tokens) {
            if is_sp {
                continue;
            }
            let escaped = seg.replace(' ', "▁");
            let chars: Vec<char> = escaped.chars().collect();
            for &ch in &chars {
                char_set.insert(ch.to_string());
            }
            for i in 0..chars.len() {
                let max_l = (chars.len() - i).min(8);
                for l in 1..=max_l {
                    let sub: String = chars[i..i + l].iter().collect();
                    *sub_freq.entry(sub).or_insert(0) += 1;
                }
            }
        }
    }

    let mut vocab = BTreeMap::new();
    let mut id_to_token = Vec::new();
    let mut scores = Vec::new();

    for sp in &config.special_tokens {
        if !vocab.contains_key(sp) {
            vocab.insert(sp.clone(), id_to_token.len() as u32);
            id_to_token.push(sp.clone());
            scores.push(0.0);
        }
    }
    for ch in &char_set {
        if !vocab.contains_key(ch) {
            let freq = *sub_freq.get(ch).unwrap_or(&1) as f64;
            vocab.insert(ch.clone(), id_to_token.len() as u32);
            id_to_token.push(ch.clone());
            scores.push((freq + 1.0).ln() - 10.0);
        }
    }

    let mut multi: Vec<(String, usize)> = sub_freq
        .into_iter()
        .filter(|(s, c)| s.chars().count() > 1 && *c >= config.min_frequency)
        .collect();
    multi.sort_by(|a, b| {
        let sa = a.1 * a.0.chars().count();
        let sb = b.1 * b.0.chars().count();
        sb.cmp(&sa)
    });

    let total_freq: f64 = multi.iter().map(|(_, c)| *c as f64).sum::<f64>().max(1.0);
    for (sub, freq) in multi {
        if id_to_token.len() >= config.vocab_size {
            break;
        }
        if !vocab.contains_key(&sub) {
            vocab.insert(sub.clone(), id_to_token.len() as u32);
            id_to_token.push(sub);
            scores.push((freq as f64 / total_freq).ln());
        }
    }

    Ok(TokenizerArtifact {
        config: config.clone(),
        vocab,
        id_to_token,
        merges: Vec::new(),
        scores,
        diagnostics: TokenizerDiagnostics {
            vocab_size: 0,
            merge_count: 0,
            special_token_count: 0,
            fertility: 0.0,
            compression_ratio: 0.0,
            oov_rate: 0.0,
            avg_token_length: 0.0,
            roundtrip_verified: false,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_bpe_trains_and_roundtrips_unicode_losslessly() {
        let corpus = vec![
            "<|im_start|>user\nBuild a fast Rust AI model!<|im_end|>".to_string(),
            "<|im_start|>assistant\nSure, training Byte-Level BPE with 🚀 emojis & Unicode café!<|im_end|>".to_string(),
            "Rust + Python orchestration for Agentic and Non-Agentic AI pipelines.".to_string(),
        ];
        let cfg = TokenizerTrainConfig {
            vocab_size: 320,
            min_frequency: 1,
            ..Default::default()
        };
        let tok = TokenizerArtifact::train(cfg, &corpus).unwrap();
        assert!(tok.diagnostics.roundtrip_verified);
        assert!(tok.diagnostics.merge_count > 0);
        for sample in &corpus {
            let ids = tok.encode(sample);
            let dec = tok.decode(&ids);
            assert_eq!(&dec, sample);
        }
    }

    #[test]
    fn wordpiece_and_unigram_train_cleanly() {
        let corpus = vec![
            "neural network tokenizer builder".to_string(),
            "neural language model fine-tuning".to_string(),
            "agentic orchestration pipeline".to_string(),
        ];
        let wp = TokenizerArtifact::train(
            TokenizerTrainConfig {
                algorithm: TokenizerAlgorithm::WordPiece,
                vocab_size: 96,
                min_frequency: 1,
                ..Default::default()
            },
            &corpus,
        )
        .unwrap();
        assert!(!wp.encode("neural network").is_empty());

        let uni = TokenizerArtifact::train(
            TokenizerTrainConfig {
                algorithm: TokenizerAlgorithm::Unigram,
                vocab_size: 96,
                min_frequency: 1,
                ..Default::default()
            },
            &corpus,
        )
        .unwrap();
        assert!(!uni.encode("agentic pipeline").is_empty());
    }
}

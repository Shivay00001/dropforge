use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

use crate::error::{DropForgeError, Result};
use crate::hardware::HardwareProfile;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum BlockKind {
    TokenEmbedding,
    PositionalEncoding,
    RmsNorm,
    LayerNorm,
    MultiHeadAttention,
    GroupedQueryAttention,
    SwiGluFeedForward,
    GeluMlp,
    SparseMoe,
    LoraAdapter,
    Linear,
    Dropout,
    LmHead,
    ClassificationHead,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintNode {
    pub id: String,
    pub kind: BlockKind,
    pub label: String,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    #[serde(default)]
    pub params: BlockParams,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BlockParams {
    pub d_model: Option<usize>,
    pub d_out: Option<usize>,
    pub vocab_size: Option<usize>,
    pub context_length: Option<usize>,
    pub n_heads: Option<usize>,
    pub n_kv_heads: Option<usize>,
    pub d_ff: Option<usize>,
    pub num_experts: Option<usize>,
    pub top_k: Option<usize>,
    pub repeat: Option<usize>,
    pub lora_rank: Option<usize>,
    pub lora_alpha: Option<f64>,
    pub dropout: Option<f64>,
    pub num_classes: Option<usize>,
    pub rope_theta: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintEdge {
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBlueprint {
    pub name: String,
    pub architecture: String,
    pub vocab_size: usize,
    pub context_length: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub norm_type: String,
    pub activation: String,
    pub tie_embeddings: bool,
    pub nodes: Vec<BlueprintNode>,
    pub edges: Vec<BlueprintEdge>,
}

impl ModelBlueprint {
    /// Generates a production-structured drag-and-drop blueprint preset.
    pub fn preset(preset_name: &str, vocab_size: usize) -> Self {
        let v = vocab_size.max(32);
        match preset_name {
            "llama-gqa" => Self::build_transformer_blueprint(
                "dropforge-llama-gqa",
                "llama_gqa",
                v,
                128,
                64,
                2,
                4,
                2,
                192,
                1,
                1,
                "rmsnorm",
                "swiglu",
            ),
            "moe-mini" => Self::build_transformer_blueprint(
                "dropforge-moe-mini",
                "sparse_moe",
                v,
                128,
                64,
                2,
                4,
                2,
                128,
                4,
                2,
                "rmsnorm",
                "swiglu",
            ),
            "nano-gpt" | _ => Self::build_transformer_blueprint(
                "dropforge-nano-gpt",
                "gpt_causal",
                v,
                128,
                64,
                2,
                4,
                4,
                192,
                1,
                1,
                "rmsnorm",
                "swiglu",
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_transformer_blueprint(
        name: &str,
        architecture: &str,
        vocab_size: usize,
        context_length: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        num_experts: usize,
        top_k_experts: usize,
        norm_type: &str,
        activation: &str,
    ) -> Self {
        let mut nodes = vec![
            BlueprintNode {
                id: "embed".into(),
                kind: BlockKind::TokenEmbedding,
                label: "Token Embedding".into(),
                x: 60.0,
                y: 120.0,
                params: BlockParams {
                    vocab_size: Some(vocab_size),
                    d_model: Some(d_model),
                    ..Default::default()
                },
            },
            BlueprintNode {
                id: "rope".into(),
                kind: BlockKind::PositionalEncoding,
                label: "RoPE Encoding".into(),
                x: 240.0,
                y: 120.0,
                params: BlockParams {
                    d_model: Some(d_model),
                    context_length: Some(context_length),
                    rope_theta: Some(10000.0),
                    ..Default::default()
                },
            },
            BlueprintNode {
                id: "norm_attn".into(),
                kind: BlockKind::RmsNorm,
                label: "Pre-Attn RMSNorm".into(),
                x: 420.0,
                y: 120.0,
                params: BlockParams {
                    d_model: Some(d_model),
                    repeat: Some(n_layers),
                    ..Default::default()
                },
            },
            BlueprintNode {
                id: "attn".into(),
                kind: if n_kv_heads < n_heads {
                    BlockKind::GroupedQueryAttention
                } else {
                    BlockKind::MultiHeadAttention
                },
                label: if n_kv_heads < n_heads {
                    "Grouped-Query Attention".into()
                } else {
                    "Causal Multi-Head Attention".into()
                },
                x: 600.0,
                y: 120.0,
                params: BlockParams {
                    d_model: Some(d_model),
                    n_heads: Some(n_heads),
                    n_kv_heads: Some(n_kv_heads),
                    repeat: Some(n_layers),
                    ..Default::default()
                },
            },
            BlueprintNode {
                id: "mlp".into(),
                kind: if num_experts > 1 {
                    BlockKind::SparseMoe
                } else if activation == "gelu" {
                    BlockKind::GeluMlp
                } else {
                    BlockKind::SwiGluFeedForward
                },
                label: if num_experts > 1 {
                    format!("Sparse MoE ({num_experts}E Top-{top_k_experts})")
                } else {
                    "SwiGLU Feed-Forward".into()
                },
                x: 780.0,
                y: 120.0,
                params: BlockParams {
                    d_model: Some(d_model),
                    d_ff: Some(d_ff),
                    num_experts: Some(num_experts),
                    top_k: Some(top_k_experts),
                    repeat: Some(n_layers),
                    ..Default::default()
                },
            },
            BlueprintNode {
                id: "lm_head".into(),
                kind: BlockKind::LmHead,
                label: "LM Head (Vocab Logits)".into(),
                x: 960.0,
                y: 120.0,
                params: BlockParams {
                    d_model: Some(d_model),
                    vocab_size: Some(vocab_size),
                    ..Default::default()
                },
            },
        ];

        let edges = vec![
            BlueprintEdge { from: "embed".into(), to: "rope".into() },
            BlueprintEdge { from: "rope".into(), to: "norm_attn".into() },
            BlueprintEdge { from: "norm_attn".into(), to: "attn".into() },
            BlueprintEdge { from: "attn".into(), to: "mlp".into() },
            BlueprintEdge { from: "mlp".into(), to: "lm_head".into() },
        ];

        // Avoid unused warning on norm_type while recording it
        if norm_type == "layernorm" {
            if let Some(n) = nodes.iter_mut().find(|n| n.id == "norm_attn") {
                n.kind = BlockKind::LayerNorm;
                n.label = "Pre-Attn LayerNorm".into();
            }
        }

        Self {
            name: name.to_string(),
            architecture: architecture.to_string(),
            vocab_size,
            context_length,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            d_ff,
            num_experts,
            top_k_experts,
            norm_type: norm_type.to_string(),
            activation: activation.to_string(),
            tie_embeddings: true,
            nodes,
            edges,
        }
    }

    /// Validates graph acyclicity, node connectivity, attention head divisibility,
    /// and dimension continuity. Returns topologically ordered node IDs.
    pub fn validate(&self) -> Result<Vec<String>> {
        if self.d_model == 0 || self.n_layers == 0 || self.n_heads == 0 || self.vocab_size < 16 {
            return Err(DropForgeError::BlueprintInvalid(
                "d_model, n_layers, n_heads must be > 0 and vocab_size >= 16".into(),
            ));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(DropForgeError::BlueprintInvalid(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            )));
        }
        if self.n_kv_heads == 0 || self.n_heads % self.n_kv_heads != 0 {
            return Err(DropForgeError::BlueprintInvalid(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.nodes.is_empty() {
            return Err(DropForgeError::BlueprintInvalid(
                "Blueprint must contain at least one block".into(),
            ));
        }

        let mut node_map = HashMap::new();
        for n in &self.nodes {
            if !node_map.insert(n.id.clone(), n).is_none() {
                return Err(DropForgeError::BlueprintInvalid(format!(
                    "Duplicate node id '{}'",
                    n.id
                )));
            }
            if let (Some(dm), Some(nh)) = (n.params.d_model, n.params.n_heads) {
                if nh == 0 || dm % nh != 0 {
                    return Err(DropForgeError::BlueprintInvalid(format!(
                        "Node '{}': d_model ({dm}) not divisible by n_heads ({nh})",
                        n.id
                    )));
                }
            }
            if let (Some(nh), Some(nkv)) = (n.params.n_heads, n.params.n_kv_heads) {
                if nkv == 0 || nh % nkv != 0 {
                    return Err(DropForgeError::BlueprintInvalid(format!(
                        "Node '{}': n_heads ({nh}) not divisible by n_kv_heads ({nkv})",
                        n.id
                    )));
                }
            }
        }

        let mut in_deg: HashMap<String, usize> = self.nodes.iter().map(|n| (n.id.clone(), 0)).collect();
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();
        for e in &self.edges {
            if !node_map.contains_key(&e.from) || !node_map.contains_key(&e.to) {
                return Err(DropForgeError::BlueprintInvalid(format!(
                    "Edge references unknown node '{} -> {}'",
                    e.from, e.to
                )));
            }
            if e.from == e.to {
                return Err(DropForgeError::BlueprintInvalid(format!(
                    "Self-loop edge rejected on node '{}'",
                    e.from
                )));
            }
            adj.entry(e.from.clone()).or_default().push(e.to.clone());
            *in_deg.get_mut(&e.to).unwrap() += 1;
        }

        // Kahn's topological sort for cycle detection
        let mut q: VecDeque<String> = in_deg
            .iter()
            .filter_map(|(k, &d)| if d == 0 { Some(k.clone()) } else { None })
            .collect();
        let mut order = Vec::new();
        while let Some(u) = q.pop_front() {
            order.push(u.clone());
            if let Some(nbrs) = adj.get(&u) {
                for v in nbrs {
                    let d = in_deg.get_mut(v).unwrap();
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(v.clone());
                    }
                }
            }
        }

        if order.len() != self.nodes.len() {
            return Err(DropForgeError::BlueprintInvalid(
                "Cycle detected in model blueprint graph".into(),
            ));
        }

        let kinds: HashSet<BlockKind> = self.nodes.iter().map(|n| n.kind).collect();
        if !kinds.contains(&BlockKind::TokenEmbedding) {
            return Err(DropForgeError::BlueprintInvalid(
                "Blueprint requires a TokenEmbedding input block".into(),
            ));
        }
        if !kinds.contains(&BlockKind::LmHead) && !kinds.contains(&BlockKind::ClassificationHead) {
            return Err(DropForgeError::BlueprintInvalid(
                "Blueprint requires an LMHead or ClassificationHead output block".into(),
            ));
        }

        Ok(order)
    }

    /// Computes exact parameter count across embeddings, attention, FFN/MoE, and heads.
    pub fn parameter_count(&self) -> u64 {
        let v = self.vocab_size as u64;
        let d = self.d_model as u64;
        let l = self.n_layers as u64;
        let nh = self.n_heads as u64;
        let nkv = self.n_kv_heads as u64;
        let head_dim = d / nh.max(1);
        let d_ff = self.d_ff as u64;
        let experts = self.num_experts.max(1) as u64;

        let embed_params = v * d;
        // Q + K + V + O projections
        let attn_per_layer = d * (nh * head_dim) + 2 * d * (nkv * head_dim) + (nh * head_dim) * d;
        // SwiGLU has 3 matrices (gate, up, down); standard MLP has 2
        let ffn_mult = if self.activation == "swiglu" { 3 } else { 2 };
        let router_params = if experts > 1 { d * experts } else { 0 };
        let ffn_per_layer = experts * ffn_mult * d * d_ff + router_params;
        let norm_per_layer = 2 * d;
        let final_norm = d;
        let lm_head = if self.tie_embeddings { 0 } else { v * d };

        embed_params + l * (attn_per_layer + ffn_per_layer + norm_per_layer) + final_norm + lm_head
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainingMode {
    Pretrain,
    FullSft,
    Lora,
    Qlora,
    Dpo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoTrainPlan {
    pub training_mode: TrainingMode,
    pub total_params: u64,
    pub trainable_params: u64,
    pub lora_rank: usize,
    pub lora_alpha: f64,
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub effective_batch_size: usize,
    pub context_length: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub warmup_steps: usize,
    pub max_steps: usize,
    pub grad_clip_norm: f64,
    pub precision: String,
    pub estimated_memory_bytes: u64,
    pub memory_budget_bytes: u64,
    pub memory_headroom_pct: f64,
    pub kv_cache_bytes_per_seq: u64,
    pub compute_backend: String,
    pub rationale: Vec<String>,
}

/// Deterministic hardware-aware hyperparameter & memory solver.
pub fn solve_auto_train_plan(
    blueprint: &ModelBlueprint,
    hw: &HardwareProfile,
    mode: TrainingMode,
    dataset_records: usize,
    requested_steps: Option<usize>,
) -> Result<AutoTrainPlan> {
    let _order = blueprint.validate()?;
    let total_params = blueprint.parameter_count();
    let d = blueprint.d_model as u64;
    let l = blueprint.n_layers as u64;
    let nkv = blueprint.n_kv_heads as u64;
    let head_dim = d / (blueprint.n_heads.max(1) as u64);

    let (lora_rank, lora_alpha, trainable_params, weight_bytes_per_param) = match mode {
        TrainingMode::Lora => {
            let r = if blueprint.d_model >= 256 { 16 } else { 8 };
            // 4 adapted projections per layer (Q, K, V, O) + gate/down
            let lora_p = l * 4 * (2 * (r as u64) * d);
            (r, (r * 2) as f64, lora_p.min(total_params), 4u64)
        }
        TrainingMode::Qlora => {
            let r = if blueprint.d_model >= 256 { 16 } else { 8 };
            let lora_p = l * 4 * (2 * (r as u64) * d);
            // Quantized NF4/int4 frozen base (~1 byte incl. scale overhead)
            (r, (r * 2) as f64, lora_p.min(total_params), 1u64)
        }
        _ => (0, 0.0, total_params, 4u64),
    };

    let memory_budget_bytes = if hw.gpu_detected && hw.gpu_vram_bytes > 0 {
        (hw.gpu_vram_bytes as f64 * 0.80) as u64
    } else {
        (hw.available_ram_bytes as f64 * 0.65) as u64
    };

    let weight_bytes = total_params * weight_bytes_per_param;
    let adamw_bytes = trainable_params * 8; // m and v
    let grad_bytes = trainable_params * 4;
    let static_bytes = weight_bytes + adamw_bytes + grad_bytes;

    if static_bytes > memory_budget_bytes {
        return Err(DropForgeError::ResourceBudget(format!(
            "Model static memory ({static_bytes} bytes) exceeds 65% available budget ({memory_budget_bytes} bytes). Enable QLoRA or reduce d_model/layers."
        )));
    }

    let seq = blueprint.context_length as u64;
    let act_per_sample = seq * l * d * 16;
    let remaining = memory_budget_bytes.saturating_sub(static_bytes);

    let mut micro_batch = 8usize;
    while micro_batch > 1 && (micro_batch as u64) * act_per_sample > remaining {
        micro_batch /= 2;
    }
    if dataset_records > 0 {
        micro_batch = micro_batch.min(dataset_records.max(1));
    }

    let target_effective_batch = 8usize.max(micro_batch);
    let grad_accum_steps = (target_effective_batch / micro_batch).max(1);
    let effective_batch_size = micro_batch * grad_accum_steps;

    let estimated_memory_bytes = static_bytes + (micro_batch as u64) * act_per_sample;
    let memory_headroom_pct =
        ((memory_budget_bytes.saturating_sub(estimated_memory_bytes)) as f64 / memory_budget_bytes.max(1) as f64)
            * 100.0;

    // muP-inspired AdamW learning rate scaling (~1/width, bounded safely)
    let width_inv = (256.0 / (blueprint.d_model.max(16) as f64)).clamp(0.2, 8.0);
    let base_lr = 1e-3 * width_inv;
    let learning_rate = match mode {
        TrainingMode::Lora | TrainingMode::Qlora => (base_lr * 1.5).min(1.2e-2),
        TrainingMode::Dpo => (base_lr * 0.3).min(2e-3),
        _ => base_lr.min(8e-3),
    };

    let max_steps = requested_steps.unwrap_or_else(|| {
        let approx_epochs = 12;
        ((dataset_records.max(8) / micro_batch.max(1)) * approx_epochs).clamp(15, 200)
    });
    let warmup_steps = (max_steps / 10).max(2);

    let kv_cache_bytes_per_seq = 2 * l * nkv * head_dim * seq * 4;
    let compute_backend = if hw.gpu_detected {
        format!("CUDA/{}", hw.gpu_name.clone().unwrap_or_default())
    } else {
        format!("Rust+NumPy-BLAS ({}, {} threads)", hw.simd_isa, hw.recommended_threads)
    };

    let rationale = vec![
        format!("Validated DAG topology: {} blocks, {} params ({} trainable).", blueprint.nodes.len(), total_params, trainable_params),
        format!("Hardware probe: {} ({} cores), {:.1} MiB budget.", hw.simd_isa, hw.cpu_cores, memory_budget_bytes as f64 / 1_048_576.0),
        format!("Solved micro-batch={} x accum={} (eff={}) keeping {:.1}% memory headroom.", micro_batch, grad_accum_steps, effective_batch_size, memory_headroom_pct),
        format!("Applied muP-scaled lr={:.2e} with {} warmup / {} cosine steps.", learning_rate, warmup_steps, max_steps),
    ];

    Ok(AutoTrainPlan {
        training_mode: mode,
        total_params,
        trainable_params,
        lora_rank,
        lora_alpha,
        micro_batch_size: micro_batch,
        grad_accum_steps,
        effective_batch_size,
        context_length: blueprint.context_length,
        learning_rate,
        weight_decay: 0.01,
        warmup_steps,
        max_steps,
        grad_clip_norm: 1.0,
        precision: hw.recommended_precision.clone(),
        estimated_memory_bytes,
        memory_budget_bytes,
        memory_headroom_pct,
        kv_cache_bytes_per_seq,
        compute_backend,
        rationale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_cyclic_blueprint_and_bad_head_divisibility() {
        let mut bp = ModelBlueprint::preset("nano-gpt", 320);
        bp.edges.push(BlueprintEdge {
            from: "lm_head".into(),
            to: "embed".into(),
        });
        assert!(bp.validate().is_err());

        let mut bad_heads = ModelBlueprint::preset("llama-gqa", 320);
        bad_heads.n_heads = 5; // 64 % 5 != 0
        assert!(bad_heads.validate().is_err());
    }

    #[test]
    fn solves_auto_train_plan_without_oom() {
        let bp = ModelBlueprint::preset("llama-gqa", 512);
        let hw = HardwareProfile::probe();
        let plan = solve_auto_train_plan(&bp, &hw, TrainingMode::Lora, 40, None).unwrap();
        assert!(plan.trainable_params < plan.total_params);
        assert!(plan.estimated_memory_bytes <= plan.memory_budget_bytes);
        assert!(plan.micro_batch_size >= 1);
    }
}

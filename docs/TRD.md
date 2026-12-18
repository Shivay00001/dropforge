# Technical Requirements Document (TRD): DropForge

**Version:** 1.0.0  
**Date:** 2026-12-18  
**System Architecture:** Rust Control Plane + Pure-Rust Tokenizer/Exporter/Solver + Python Vectorized NumPy Compute & Orchestration Engine

---

## 1. High-Level System Architecture

```
+-----------------------------------------------------------------------------------+
|                        Embedded Drag-and-Drop Web Studio (/)                      |
|  [Canvas Builder]  [Tokenizer Architect]  [Fine-Tune & Train]  [Agent/DAG Orch]   |
+-----------------------------------------+-----------------------------------------+
                                          | HTTP / Multipart / SSE
+-----------------------------------------v-----------------------------------------+
|                    dropforge-server (Rust / Axum Control Plane)                   |
|  - REST API (/api/*, /v1/*)  - Prometheus (/metrics)  - Probes (/healthz,/readyz) |
|  - Path Sanitizer & Upload Guard  - SSE Event Broadcaster  - CLI (`clap`)         |
+-----------------------+-----------------------------------+-----------------------+
                        |                                   |
        +---------------v---------------+   +---------------v---------------+
        |        dropforge-core         |   |       dropforge-engine        |
        |  - Hardware Prober            |   |  - Rust Native Inference/Eval |
        |  - Tokenizer Architect        |   |  - Supervised Python Worker   |
        |    (BPE, WordPiece, Unigram)  |   |    Bridge (JSONL stdin/stdout)|
        |  - Blueprint Graph Validator  |   |  - Job Registry & State Store |
        |  - AutoConfigSolver           |   +---------------+---------------+
        |  - Dataset Profiler           |                   |
        |  - Safetensors & GGUF Writers |   +---------------v---------------+
        +-------------------------------+   |    python/dropforge_py        |
                                            |  - NumPy Autograd Engine      |
                                            |  - Transformer / GQA / MoE    |
                                            |  - LoRA / QLoRA / SFT / DPO   |
                                            |  - Non-Agentic DAG Engine     |
                                            |  - Agentic AI ReAct/Supervisor|
                                            |  - BM25/TF-IDF Episodic Memory|
                                            +-------------------------------+
```

---

## 2. Repository & Crate Layout

```
dropforge/
├── Cargo.toml                  # Rust workspace manifest
├── LICENSE                     # Proprietary Commercial License
├── LICENSE-COMMERCIAL          # Enterprise Commercial License Terms
├── README.md                   # Quickstart, architecture, API reference
├── docs/
│   ├── PRD.md
│   └── TRD.md
├── crates/
│   ├── dropforge-core/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── error.rs        # Typed errors (`DropForgeError`)
│   │       ├── hardware.rs     # CPU/ISA/RAM/Disk/GPU hardware probing
│   │       ├── dataset.rs      # Dataset schema inference, dedup, secret scan
│   │       ├── tokenizer.rs    # BPE, WordPiece, Unigram trainers + HF/GGUF export
│   │       ├── blueprint.rs    # Drag-and-drop model graph, validator, AutoConfigSolver
│   │       ├── export.rs       # Safetensors & GGUF v3 binary writers + checksums
│   │       └── security.rs     # Path traversal prevention & safe filename sanitization
│   ├── dropforge-engine/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── job.rs          # Job lifecycle, SSE telemetry events, state registry
│   │       ├── python_bridge.rs# Supervised Python worker invocation & JSONL streaming
│   │       └── native.rs       # Fast Rust-native tokenizer & tensor/GGUF inspection & E2E checks
│   └── dropforge-server/
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs
│           ├── main.rs         # CLI (`serve`, `train-tokenizer`, `build`, `train`, `finetune`, `orchestrate`, `eval`)
│           ├── state.rs        # Shared AppState, metrics counters, workspace dirs
│           ├── routes.rs       # Axum REST/SSE handlers
│           └── ui.html         # Self-contained Drag-and-Drop Web Studio (no CDN deps)
└── python/
    └── dropforge_py/
        ├── __init__.py
        ├── autograd.py         # Pure NumPy tensor + reverse-mode autograd & AdamW
        ├── transformer.py      # Causal Transformer, RoPE, RMSNorm, GQA, SwiGLU, MoE, LoRA, DPO
        ├── trainer.py          # Pre-training, SFT, LoRA, QLoRA-sim, DPO loops + streaming
        ├── orchestrator.py     # Non-Agentic DAG Engine + Agentic AI ReAct/Supervisor + Memory
        ├── exporters.py        # Safetensors / GGUF / PyTorch cloud recipe generators
        └── worker.py           # JSON-RPC/JSONL worker entrypoint for Rust bridge
```

---

## 3. Core Subsystem Specifications

### 3.1 Tokenizer Architect (`dropforge-core/src/tokenizer.rs`)
Supports training from raw corpus text or JSONL records:
1. **Byte-Level BPE (`Algorithm::ByteBpe`):**
   - Pre-tokenizes text according to `PreTokenizerMode` (`ByteLevel`, `Whitespace`, `Cl100kLite`, `Punctuation`).
   - Encodes UTF-8 bytes into reversible byte-level symbols (256 base tokens + special tokens) guaranteeing **0% OOV** and **100% lossless roundtrip** on arbitrary Unicode, code, and binary-safe text.
   - Iteratively computes adjacent pair frequencies across pre-tokenized word counts and merges the highest-frequency pair until `vocab_size` is reached or `min_frequency` threshold stops merging.
2. **WordPiece (`Algorithm::WordPiece`):**
   - Splits words into initial character + `##char` continuation symbols.
   - Scores candidate merges $(a, b)$ using likelihood ratio $\frac{\text{freq}(ab)}{\text{freq}(a)\cdot\text{freq}(b)}$, adding `##`-prefixed subwords and decoding greedily via longest-prefix matching.
3. **Unigram (`Algorithm::Unigram`):**
   - Initializes a seed subword vocabulary from high-frequency substrings + single characters/bytes.
   - Iteratively estimates token probabilities via expectation-maximization / Viterbi segmentation and prunes lowest-loss subwords down to `vocab_size`.
4. **Diagnostics Computed:**
   - `fertility` = $\frac{\text{total\_tokens}}{\max(1, \text{total\_words})}$
   - `compression_ratio` = $\frac{\text{total\_utf8\_bytes}}{\max(1, \text{total\_tokens})}$
   - `roundtrip_verified` = exact `decode(encode(sample)) == sample` assertion
   - Export formats: HuggingFace `tokenizer.json` v1.0 schema and GGUF `tokenizer.ggml.{model,tokens,merges,bos_token_id,eos_token_id}`.

### 3.2 Drag-and-Drop Model Blueprint & AutoConfigSolver (`dropforge-core/src/blueprint.rs`)
A `ModelBlueprint` is a directed acyclic graph of typed nodes (`BlueprintNode`) and edges (`BlueprintEdge`):
- **Validation Rules:**
  1. Acyclicity verified via Kahn's topological sort (`O(V + E)`).
  2. Exactly one `TokenEmbedding` input root (or feature input for MLP) and at least one head (`LMHead` or `ClassificationHead`).
  3. Head divisibility: `d_model % n_heads == 0` and for `GroupedQueryAttention`, `n_heads % n_kv_heads == 0`.
  4. Dimension continuity across connected edges unless bridged by a `Linear` projection.
- **AutoConfigSolver Equations:**
  - Parameter count $P$ computed analytically per node (embedding $V \cdot d$, attention projections, SwiGLU $3 \cdot d \cdot d_{ff}$, MoE experts $E \cdot 3 \cdot d \cdot d_{ff}$, LoRA $2 \cdot r \cdot (d_{in} + d_{out})$ per adapted projection).
  - Memory budget:
    - Weights: $M_w = P \cdot b_{\text{param}}$ (4 bytes FP32, 2 bytes BF16/FP16, 0.5 bytes NF4 quantized base).
    - Optimizer (AdamW): $M_{\text{opt}} = 8 \cdot P_{\text{trainable}}$ bytes ($m_t, v_t$ in FP32).
    - Gradients: $M_{\text{grad}} = 4 \cdot P_{\text{trainable}}$ bytes.
    - Activations: $M_{\text{act}} \approx B \cdot S \cdot L \cdot d_{\text{model}} \cdot 16$ bytes.
    - Available budget: $M_{\text{avail}} = 0.65 \cdot \text{available\_ram\_bytes}$ (plus GPU VRAM when detected).
  - Solves largest power-of-2 micro-batch $B \in [1, 32]$ and `grad_accum_steps` such that $M_{\text{total}} \le M_{\text{avail}}$ and effective batch tokens $\ge 128$ (or scaled to dataset size).
  - $\mu$P-inspired Learning Rate:
    $$\eta_{\text{full}} = \min\left(3 \times 10^{-3},\; \frac{3 \times 10^{-4}}{\sqrt{d_{\text{model}} / 256}}\right), \quad \eta_{\text{lora}} = 3 \times \eta_{\text{full}}$$

### 3.3 Hybrid Training & Fine-Tuning Engine (`python/dropforge_py/`)
1. **NumPy Reverse-Mode Autograd (`autograd.py`)**:
   - Supports `Tensor` nodes with topological tape backprop for `matmul`, `add`, `sub`, `mul`, `reshape`, `transpose`, `sum`, `mean`, `rmsnorm`, `layernorm`, `silu`, `gelu`, `softmax_cross_entropy`, `embedding_lookup`, `rope_apply`, `causal_mask_attn`, and `log_sigmoid` (for DPO).
   - Finite-difference numerical gradient verification built into unit tests (`rel_err < 1e-4`).
2. **Modular Transformer & LoRA (`transformer.py`)**:
   - Supports pre-training from scratch with `RMSNorm`, Rotary Position Embeddings (`RoPE`), Grouped-Query Attention (`GQA`), `SwiGLU` / `GeLU` MLP, optional `SparseMoE` top-k gating with load-balancing auxiliary loss, and tied/untied `LMHead`.
   - Supports **LoRA / QLoRA-sim Fine-Tuning**: freezes base weights (optionally 8-bit/4-bit simulated symmetric quantization for QLoRA memory savings + dequantized matmul) and injects trainable low-rank matrices $A \in \mathbb{R}^{r \times d_{in}}$ (Kaiming init) and $B \in \mathbb{R}^{d_{out} \times r}$ (zero init) scaled by $\frac{\alpha}{r}$. On completion, supports both adapter-only export and **LoRA weight merge** ($W' = W + \frac{\alpha}{r} B A$) into standalone `.safetensors` / `.gguf`!
   - Supports **DPO Fine-Tuning**: optimizes
     $$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma\left(\beta \left[\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right]\right)$$

### 3.4 Agentic & Non-Agentic Orchestration (`python/dropforge_py/orchestrator.py`)
1. **Non-Agentic AI Runtime (`NonAgenticDAGRunner`):**
   - Validates acyclicity (`toposort`) before any execution.
   - Typed node handlers: `data_ingest`, `tokenize_encode`, `deterministic_router`, `rule_classifier`, `structured_extractor`, `model_train`, `model_finetune`, `model_eval`, `artifact_export`, `batch_infer`.
   - Records deterministic `execution_hash` (SHA-256 over ordered node configs & inputs), per-node duration, retries, and SLA compliance.
2. **Agentic AI Runtime (`AgenticRunner`):**
   - Supports `react`, `plan_execute`, and `supervisor_workers` topologies.
   - Tool execution strictly sandboxed via allowlist & path containment within the workspace directory.
   - Persistent **Episodic Memory** backed by JSON + BM25/TF-IDF cosine scoring for retrieval across steps/sessions.
   - Bounded by `max_steps` (default 8, hard cap 32) and `max_tool_calls`, returning structured trace events (`thought`, `tool_call`, `observation`, `verification`, `final_answer`).

### 3.5 Binary Exporters (`dropforge-core/src/export.rs` & `python/dropforge_py/exporters.py`)
- **Safetensors:** 8-byte little-endian header length $N$, UTF-8 JSON tensor metadata (`dtype`, `shape`, `data_offsets`), 8-byte aligned raw little-endian `F32` tensor payloads, plus `.sha256` manifest.
- **GGUF v3:** Magic `"GGUF"`, version `3`, `tensor_count`, `kv_count`, standard metadata KVs (`general.architecture`, `general.name`, `llama.context_length`, `llama.embedding_length`, `llama.block_count`, `llama.attention.head_count`, `llama.attention.head_count_kv`, `tokenizer.ggml.model`, `tokenizer.ggml.tokens`, `tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`), tensor descriptors, 32-byte alignment padding, and raw `F32` weights.

---

## 4. Security & Production Hardening

1. **Path Traversal Guard:** All dataset, model, tokenizer, and pipeline file names are validated with `sanitize_artifact_name()` (rejects `/`, `\`, `..`, NUL bytes, leading `.`) and canonicalized inside workspace subdirectories.
2. **Resource Caps:** Multipart uploads and JSON payloads enforce size limits; training jobs compute memory budgets prior to spawning workers.
3. **Agent Sandboxing:** `safe_math_eval` uses AST-restricted arithmetic evaluation (no `eval()`/`exec()`); file tools reject paths outside the active workspace; prompt-injection patterns are flagged in trace metadata.
4. **Observability:** Structured `tracing` logs, `/healthz`, `/readyz`, and Prometheus `/metrics`.

---

## 5. End-to-End Test & Verification Plan

| Suite | Scope | Pass Criteria |
| :--- | :--- | :--- |
| **Rust Unit Tests** | Hardware probe, path sanitizer, BPE/WordPiece/Unigram roundtrip & fertility, Blueprint cycle/shape validation, AutoConfigSolver, Safetensors & GGUF binary roundtrip | 100% pass, 0 warnings |
| **Python Autograd & ML Tests** | Finite-diff gradient check (`< 1e-4`), Causal Transformer pre-training convergence, LoRA fine-tuning convergence & merge equivalence, DPO loss decrease | Loss decreases monotonically & gradient checks pass |
| **Orchestration Tests** | Non-Agentic DAG deterministic execution + cycle rejection; Agentic ReAct & Supervisor multi-step tool calling + BM25 memory recall + guardrail blocking | 100% pass including adversarial cases |
| **Live Server E2E (`dropforge eval`)** | Start real HTTP server, upload dataset via multipart, train BPE tokenizer, build & auto-configure blueprint, train model + LoRA fine-tune via HTTP/SSE, run Non-Agentic & Agentic workflows, export `.safetensors` & `.gguf`, run inference, check `/metrics` & adversarial inputs | All checks pass end-to-end |

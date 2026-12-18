# Product Requirements Document (PRD): DropForge

**Product Name:** DropForge  
**Version:** 1.0.0  
**Date:** 2026-12-18  
**Status:** Approved for Production Implementation  
**Tech Stack:** Rust (Control Plane, Tokenizer Engine, Binary Artifact Exporters, Auto-Config Solver, Web Studio) + Python (Vectorized NumPy Autograd Compute Engine, Fine-Tuning Workers, Agentic & Non-Agentic Orchestration Runtime)  
**License:** Proprietary Commercial License (`LICENSE`, `LICENSE-COMMERCIAL`)

---

## 1. Executive Summary

Building, tokenizing, pre-training, fine-tuning, and orchestrating AI systems today requires assembling fragmented toolchains: custom data cleaners, separate tokenizer trainers, fragile PyTorch/CUDA YAML configs, manual hyperparameter tuning (`lr`, batch size, gradient accumulation, LoRA rank, KV-cache sizing), ad-hoc agent frameworks, and brittle export scripts. A single misconfigured tensor shape, vocabulary mismatch, or memory oversubscription silently crashes long-running jobs.

**DropForge** unifies the entire AI lifecycle into an **all-in-one, zero-configuration, production-grade drag-and-drop studio and Rust+Python engine**:

1. **Drag-and-Drop Data & Auto-Profiler:** Drop `.txt`, `.jsonl`, `.json`, or `.csv` files; DropForge automatically infers schema, detects duplicates, scans for secrets/PII, splits train/val sets, and streams tokenized shards.
2. **Easy Tokenizer Architect:** Visually design and train **Byte-Level BPE**, **WordPiece**, or **Unigram** tokenizers from scratch with customizable pre-tokenizers, normalization, special tokens, chat templates, live fertility/compression diagnostics, and instant `tokenizer.json` + GGUF tokenizer export.
3. **Drag-and-Drop Model Builder:** Assemble neural architectures on an interactive visual canvas (`TokenEmbedding`, `RoPE`, `RMSNorm`, `LayerNorm`, `MultiHeadAttention`, `GroupedQueryAttention`, `SwiGLU`, `GeLUMLP`, `SparseMoE`, `LoRAAdapter`, `LMHead`, `ClassificationHead`) with real-time shape verification, parameter counting, and memory estimation.
4. **Auto-Configured Training & Drag-and-Drop Fine-Tuning:** Drop a dataset onto a newly built model or an existing `.safetensors`/`.gguf` checkpoint; the **AutoConfigSolver** probes host hardware (CPU cores, SIMD/NEON/AVX, RAM, GPU) and automatically computes an OOM-free `AutoTrainPlan` (batch size, gradient accumulation, $\mu$P-scaled learning rate, warmup, cosine decay, LoRA rank/alpha, checkpointing). Runs real backpropagation via the Rust+NumPy hybrid engine (works natively on ARM64/x86 CPUs and exports cloud PyTorch/CUDA recipes).
5. **Dual-Mode AI Orchestration (Agentic AI + Non-Agentic AI):**
   - **Non-Agentic AI Pipelines:** Deterministic, auditable, schema-validated DAG workflows (rule routing, classifiers, structured extraction, batch inference, automated train-eval-export pipelines) with strict latency bounds and zero autonomous loops.
   - **Agentic AI Systems:** Autonomous ReAct / Plan-Execute-Verify / Supervisor-Worker agents with tool registries, persistent BM25/TF-IDF episodic memory, step/token budgets, prompt-injection & path-traversal guardrails, and human-in-the-loop approval gates.
   - **Unified Hybrid Canvas:** Compose Non-Agentic deterministic nodes, Agentic reasoning nodes, Tokenizer nodes, and Training/Fine-Tuning nodes in a single executable pipeline.
6. **Production Export & DropInfer Compatibility:** Export trained/fine-tuned models as **Safetensors** (`.safetensors`), **GGUF v3** (`.gguf` with embedded tokenizer metadata, directly loadable by DropInfer), or **Cloud PyTorch/HuggingFace packages**.

---

## 2. Problem Statement & TRIZ Innovation

### The AI Engineering Paradox
- **Desirable State:** A builder drags datasets, tokenizers, model blocks, fine-tuning adapters, and agent/workflow nodes onto a canvas and clicks **Run**—with zero manual hyperparameter guesswork.
- **Degrading Factor:** Production AI requires strict tensor shape invariants, tokenizer-embedding alignment, memory-bounded training/inference, deterministic non-agentic reliability for compliance workloads, bounded safety for agentic loops, and standard binary artifact formats.
- **DropForge Resolution:** Combine a **Rust Topology & Auto-Config Solver** (compile-time/pre-flight proof of valid tensor shapes, vocab alignment, and RAM/VRAM budgets) with a **Hybrid Rust + NumPy Execution Engine** and **Unified Orchestrator**, delivering turnkey execution on local workstations/ARM64 edge devices as well as cloud export.

---

## 3. Target Personas & Use Cases

| Persona | Pain Point | DropForge Value |
| :--- | :--- | :--- |
| **AI Product Builder** | Fragile Python scripts for tokenization, LoRA fine-tuning, and agent orchestration | Drag-and-drop end-to-end studio: train tokenizer, build/fine-tune model, attach agents or deterministic pipelines, export `.gguf` |
| **ML Platform / Infra Engineer** | OOM crashes, mismatched vocab sizes, unmonitored training runs, non-reproducible pipelines | Hardware-aware `AutoTrainPlan`, `/healthz`, `/readyz`, `/metrics` (Prometheus), SHA-256 artifact manifests, deterministic DAG replay |
| **Enterprise / Regulated Teams** | Need deterministic Non-Agentic AI for compliance *and* bounded Agentic AI for research/automation | First-class separation and composition of Non-Agentic DAGs and guarded Agentic ReAct/Supervisor runtimes |

---

## 4. Functional Requirements

### 4.1 Data Ingestion & Auto-Profiling (`FR-DATA`)
- **FR-DATA-01:** Drag-and-drop multipart upload (`POST /api/datasets/upload`) and watched `./datasets/` directory ingestion with strict path-traversal sanitization.
- **FR-DATA-02:** Auto-detect `.txt`, `.jsonl`, `.json`, `.csv`; automatically recognize instruction/chat (`messages`, `instruction`/`output`, `prompt`/`completion`), preference (`chosen`/`rejected`), or raw pre-training text schemas.
- **FR-DATA-03:** Compute dataset diagnostics: record count, byte size, token estimate, duplicate ratio, empty/malformed row count, and optional PII/secret pattern scan (`API_KEY`, `sk-`, email, private keys).

### 4.2 Tokenizer Architect (`FR-TOK`)
- **FR-TOK-01:** Support training three tokenizer algorithms from scratch in pure Rust:
  - **Byte-Level BPE** (lossless UTF-8 byte fallback, GPT-style merge table)
  - **WordPiece** (likelihood-scored subword merges with `##` continuation prefix)
  - **Unigram** (frequency-initialized seed vocab with Viterbi EM-style iterative pruning)
- **FR-TOK-02:** Interactive configuration: vocab size, min frequency, pre-tokenizer mode (`byte_level`, `whitespace`, `cl100k_regex`, `punctuation`), normalization (`NFC`, `NFKC`, `lowercase`, `none`), special tokens (`<bos>`, `<eos>`, `<pad>`, `<unk>`, `<|im_start|>`, `<|im_end|>`, `<tool_call>`, `<tool_result>`), and chat template builder.
- **FR-TOK-03:** Live **Tokenizer Scorecard**: fertility (tokens/word), compression ratio (bytes/token), exact lossless roundtrip check, OOV rate, and visual color-coded token boundary inspector.
- **FR-TOK-04:** Export HuggingFace-compatible `tokenizer.json` and GGUF `tokenizer.ggml.*` metadata blocks.

### 4.3 Drag-and-Drop Model Builder & Auto-Config Solver (`FR-MODEL`)
- **FR-MODEL-01:** Visual node-and-edge `ModelBlueprint` supporting presets (`nano-gpt`, `llama-gqa`, `moe-mini`, `classifier-mlp`) and custom drag-and-drop composition of blocks (`TokenEmbedding`, `PositionalEncoding`, `RMSNorm`, `LayerNorm`, `MultiHeadAttention`, `GroupedQueryAttention`, `SwiGLUFeedForward`, `GeLUMLP`, `SparseMoE`, `LoRAAdapter`, `Linear`, `Dropout`, `LMHead`, `ClassificationHead`).
- **FR-MODEL-02:** Pre-flight **Graph Topology & Shape Validator**: topological sort, cycle rejection, dimension continuity verification (`d_model`, `n_heads`, `n_kv_heads`, `vocab_size` sync with selected tokenizer).
- **FR-MODEL-03:** **AutoConfigSolver**: Probes host hardware (`HardwareProfile`) and computes an explainable `AutoConfigPlan` (exact parameter count, weight bytes, AdamW optimizer state bytes, activation & KV-cache memory, safe micro-batch size, gradient accumulation steps, $\mu$P-informed learning rate, warmup steps, cosine decay schedule, LoRA rank/alpha, memory headroom status).

### 4.4 Pre-Training & Drag-and-Drop Fine-Tuning (`FR-TRAIN`)
- **FR-TRAIN-01:** Support **From-Scratch Pre-Training** (causal language modeling next-token cross-entropy loss) and **Drag-and-Drop Fine-Tuning** modes:
  - **SFT (Supervised Fine-Tuning)**: Full parameter or **LoRA** ($W + \frac{\alpha}{r} B A$) or **QLoRA-style** (quantized frozen base + FP32 trainable low-rank adapters).
  - **DPO (Direct Preference Optimization)**: Pairwise preference loss on `(prompt, chosen, rejected)` datasets.
- **FR-TRAIN-02:** Real gradient-based training loop (forward pass, cross-entropy / DPO loss, exact analytical backpropagation, gradient norm clipping, AdamW optimizer with decoupled weight decay, cosine LR schedule, validation evaluation).
- **FR-TRAIN-03:** Live SSE streaming (`GET /api/jobs/:id/events`) of step, epoch, train loss, val loss, perplexity, gradient norm, learning rate, tokens/sec, and ETA, plus checkpoint saving and interactive text generation test against trained weights.
- **FR-TRAIN-04:** Export trained/fine-tuned artifacts to `.safetensors` (with SHA-256 checksum), `.gguf` (v3 binary format compatible with DropInfer), LoRA adapter bundle (`adapter_config.json` + `adapter_model.safetensors`), and cloud PyTorch recipe (`train_cloud.py`).

### 4.5 Orchestration: Agentic AI & Non-Agentic AI (`FR-ORCH`)
- **FR-ORCH-01 (Non-Agentic AI Engine):** Deterministic DAG orchestration (`DAGPipeline`) supporting:
  - Built-in non-agentic AI nodes: `DataIngest`, `TokenizerEncode`, `ModelTrain`, `ModelFineTune`, `ModelEval`, `ArtifactExport`, `DeterministicRouter` (regex/threshold/classifier routing), `StructuredExtractor` (JSON Schema validated), `RuleGuardrail`, `BatchInference`.
  - Strict topological execution, deterministic seed/hash audit trail, per-node SLA timeout, automatic retry with exponential backoff, and zero autonomous prompt loops.
- **FR-ORCH-02 (Agentic AI Engine):** Autonomous multi-step runtime supporting:
  - Modes: `react` (Thought -> Action -> Observation), `plan_execute` (Planner -> Executor -> Verifier), and `supervisor_workers` (Multi-agent delegation).
  - Tool Registry: `tokenize_inspect`, `profile_dataset`, `validate_blueprint`, `run_inference`, `bm25_memory_search`, `kv_memory_write`, `safe_math_eval`, `eval_checkpoint`, `export_artifact`.
  - Episodic & Working Memory: Persistent workspace memory store with TF-IDF/BM25 retrieval.
  - Safety Guardrails: Max iteration budget, max token budget, tool allowlist enforcement, path-traversal/injection validation, and optional human-approval checkpointing.
- **FR-ORCH-03 (Unified Hybrid Pipeline):** Drag-and-drop orchestration canvas allowing Non-Agentic nodes and Agentic nodes to pass typed JSON artifacts seamlessly in one end-to-end run.

### 4.6 Production Operations, Security & Observability (`FR-OPS`)
- **FR-OPS-01:** `GET /healthz`, `GET /readyz`, `GET /metrics` (Prometheus text exposition for training jobs, tokens processed, tokenizer calls, agent runs, DAG runs, and memory usage).
- **FR-OPS-02:** Security: strict filename sanitization (`..`, null bytes, hidden paths rejected), bounded upload & JSON body sizes, sandboxed math/tool evaluation (no arbitrary shell execution in agent tools), atomic writes for artifacts.
- **FR-OPS-03:** Zero-argument startup (`dropforge` or `dropforge serve`) launches the control plane, hardware prober, Python worker bridge, and embedded Web Studio immediately.

---

## 5. Non-Functional Requirements & Acceptance Criteria

| Category | Target | Verification Method |
| :--- | :--- | :--- |
| **Correctness** | Real loss decreases monotonically/significantly during pre-training & LoRA fine-tuning; lossless tokenizer roundtrip on UTF-8 | Automated E2E tests verifying `final_loss < initial_loss * 0.7` and exact encode/decode roundtrip |
| **Artifact Interop** | Exported `.safetensors` and `.gguf` pass strict binary header/alignment/checksum verification | Binary parser tests + optional `dropinfer inspect` check |
| **Orchestration** | Non-Agentic DAG rejects cycles & executes deterministically; Agentic AI solves multi-step tool task within step budget | Integration + adversarial tests (cycle injection, disallowed tool, path traversal) |
| **Resilience** | Graceful error handling on malformed inputs, missing files, OOM budget exceedance, or oversized payloads | Unit + HTTP API adversarial test suite |
| **Licensing** | Proprietary commercial license present in `LICENSE` and `LICENSE-COMMERCIAL` across repo root and crates | Repository audit before `git push` |

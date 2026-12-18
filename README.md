# DropForge

Production-grade, zero-configuration **Drag-and-Drop Model Builder, Tokenizer Architect, Pre-Training & Fine-Tuning Engine, and Agentic + Non-Agentic AI Orchestration Studio** built in **Rust + Python**.

## Core Capabilities

- **Visual Drag-and-Drop Model & Pipeline Studio (`GET /`)**: Compose Transformer blocks (`TokenEmbedding`, `RoPE`, `RMSNorm`/`LayerNorm`, `GQA`/`MHA`, `SwiGLU`, `SparseMoE`, `LoRA Adapter`, `LMHead`) and orchestration nodes on an interactive SVG canvas.
- **Auto-Configuration Solver (`AutoConfigSolver`)**: Probes host CPU/SIMD/RAM/GPU and solves safe micro-batch size, gradient accumulation, $\mu$P-scaled learning rate, cosine warmup/decay, LoRA rank/alpha, and memory headroom automatically.
- **Pure-Rust Tokenizer Architect**: Train **Byte-Level BPE**, **WordPiece**, or **Unigram** tokenizers from scratch on any corpus with lossless UTF-8 roundtrip checks, fertility & compression diagnostics, colored token boundary inspector, and HuggingFace `tokenizer.json` + GGUF export.
- **Pre-Training & Drag-and-Drop Fine-Tuning**: Real backpropagation via a Rust + NumPy hybrid engine supporting **From-Scratch Pre-Training**, **Full SFT**, **LoRA**, **QLoRA-simulated 4-bit base**, and **DPO** preference optimization, with live SSE telemetry and `.safetensors`, `.gguf` (v3), LoRA adapter, and cloud PyTorch (`train_cloud.py`) export.
- **Dual-Mode AI Orchestration**:
  - **Non-Agentic AI**: Deterministic, auditable, cycle-checked DAGs (`guardrail_filter`, `rule_classifier`, `deterministic_router`, `structured_extractor`, `batch_infer`) with SHA-256 execution hashes.
  - **Agentic AI**: Autonomous ReAct & Supervisor-Worker loops with persistent BM25 episodic memory, AST-sandboxed math/workspace tools, step budgets, and prompt-injection guardrails.

## Documentation

- [Product Requirements Document (PRD)](docs/PRD.md)
- [Technical Requirements Document (TRD)](docs/TRD.md)

## Quickstart

```bash
# Run full Rust workspace unit + live end-to-end integration tests
cargo test --workspace

# Run Python engine gradient, LoRA merge, MoE, DPO & orchestration tests
python3 -m unittest discover -s python/tests -v

# Start DropForge Studio (http://127.0.0.1:8090)
cargo run --release --bin dropforge

# Run the strict live End-to-End & Adversarial Scorecard CLI
cargo run --release --bin dropforge -- eval
```

## Licensing

Proprietary Commercial Software. See [LICENSE](LICENSE) and [LICENSE-COMMERCIAL](LICENSE-COMMERCIAL).

"""Pre-Training & Drag-and-Drop Fine-Tuning Trainer (Pretrain, Full SFT, LoRA, QLoRA, DPO)."""

from __future__ import annotations
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from .autograd import AdamW
from .exporters import (
    generate_cloud_pytorch_recipe,
    load_safetensors,
    save_gguf_v3,
    save_safetensors,
)
from .transformer import DropForgeTransformer


def cosine_lr_with_warmup(step: int, max_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    min_lr = base_lr * 0.1
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_lm_batches(
    token_sequences: List[List[int]],
    seq_len: int,
    pad_id: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Packs variable-length token IDs into aligned `(N, seq_len)` input & target arrays."""
    inputs: List[List[int]] = []
    targets: List[List[int]] = []

    for seq in token_sequences:
        if len(seq) < 2:
            continue
        for start in range(0, len(seq) - 1, seq_len):
            chunk = seq[start : start + seq_len + 1]
            if len(chunk) < 2:
                continue
            x = chunk[:-1]
            y = chunk[1:]
            if len(x) < seq_len:
                pad_len = seq_len - len(x)
                x = x + [pad_id] * pad_len
                y = y + [-100] * pad_len
            inputs.append(x)
            targets.append(y)

    if not inputs:
        inputs.append([pad_id] * seq_len)
        targets.append([-100] * seq_len)

    arr_x = np.array(inputs, dtype=np.int64)
    arr_y = np.array(targets, dtype=np.int64)
    perm = rng.permutation(len(arr_x))
    return arr_x[perm], arr_y[perm]


def run_training_job(
    job_id: str,
    blueprint: Dict[str, Any],
    plan: Dict[str, Any],
    train_sequences: List[List[int]],
    val_sequences: List[List[int]],
    tokenizer_vocab: List[str],
    output_dir: str,
    base_checkpoint_path: Optional[str] = None,
    dpo_pairs: Optional[List[Dict[str, List[int]]]] = None,
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Executes real gradient training/fine-tuning and exports DropInfer-compatible artifacts."""
    os.makedirs(output_dir, exist_ok=True)
    mode = str(plan.get("training_mode", "pretrain")).lower()
    seq_len = min(int(blueprint.get("context_length", 64)), 64)
    if train_sequences:
        max_tok_len = max((len(s) for s in train_sequences), default=16)
        seq_len = max(8, min(seq_len, max_tok_len))

    model = DropForgeTransformer(blueprint, seed=42)
    if base_checkpoint_path and os.path.exists(base_checkpoint_path):
        weights = load_safetensors(base_checkpoint_path)
        model.load_state_dict(weights)

    if mode in ("lora", "qlora"):
        rank = max(int(plan.get("lora_rank", 8)), 2)
        alpha = float(plan.get("lora_alpha", rank * 2))
        model.enable_lora(rank=rank, alpha=alpha, qlora=(mode == "qlora"))

    rng = np.random.default_rng(123)
    train_x, train_y = build_lm_batches(train_sequences, seq_len, pad_id, rng)
    val_x, val_y = build_lm_batches(val_sequences or train_sequences[: max(1, len(train_sequences) // 5)], seq_len, pad_id, rng)

    trainable = model.trainable_parameters()
    base_lr = float(plan.get("learning_rate", 1e-3))
    weight_decay = float(plan.get("weight_decay", 0.01))
    max_steps = int(plan.get("max_steps", 25))
    warmup_steps = int(plan.get("warmup_steps", 2))
    batch_size = max(1, min(int(plan.get("micro_batch_size", 4)), len(train_x)))
    grad_clip = float(plan.get("grad_clip_norm", 1.0))

    opt = AdamW(trainable, lr=base_lr, weight_decay=weight_decay)

    # Precompute reference log-probs if DPO
    ref_chosen_lp = None
    ref_rejected_lp = None
    if mode == "dpo" and dpo_pairs:
        c_seqs = [p["chosen"] for p in dpo_pairs]
        r_seqs = [p["rejected"] for p in dpo_pairs]
        cx, cy = build_lm_batches(c_seqs, seq_len, pad_id, np.random.default_rng(1))
        rx, ry = build_lm_batches(r_seqs, seq_len, pad_id, np.random.default_rng(1))
        ref_chosen_lp = model.sequence_logprob(cx, cy).data.copy()
        ref_rejected_lp = model.sequence_logprob(rx, ry).data.copy()
    else:
        cx = cy = rx = ry = None

    def eval_val() -> Tuple[float, float]:
        vb = min(len(val_x), 8)
        vloss = float(model.loss(val_x[:vb], val_y[:vb]).data)
        vppl = float(math.exp(min(vloss, 20.0)))
        return vloss, vppl

    init_val_loss, init_val_ppl = eval_val()
    history: List[Dict[str, Any]] = []
    initial_train_loss: Optional[float] = None
    final_train_loss = init_val_loss
    t_start = time.time()

    for step in range(1, max_steps + 1):
        step_t0 = time.time()
        lr = cosine_lr_with_warmup(step - 1, max_steps, warmup_steps, base_lr)
        opt.lr = lr
        opt.zero_grad()

        if mode == "dpo" and cx is not None and ref_chosen_lp is not None:
            loss_t = model.dpo_loss(cx, cy, rx, ry, ref_chosen_lp, ref_rejected_lp, beta=0.1)
            toks_this_step = int(cx.size + rx.size)
        else:
            idx = rng.integers(0, len(train_x), size=batch_size)
            bx = train_x[idx]
            by = train_y[idx]
            loss_t = model.loss(bx, by)
            toks_this_step = int(bx.size)

        loss_t.backward()
        gnorm = opt.clip_grad_norm(grad_clip)
        opt.step()

        step_loss = float(loss_t.data)
        if initial_train_loss is None:
            initial_train_loss = step_loss
        final_train_loss = step_loss
        dt = max(time.time() - step_t0, 1e-4)
        tps = toks_this_step / dt

        val_loss, val_ppl = (eval_val() if (step % max(1, max_steps // 5) == 0 or step == max_steps) else (None, None))
        evt = {
            "event": "train_step",
            "job_id": job_id,
            "step": step,
            "max_steps": max_steps,
            "train_loss": round(step_loss, 5),
            "val_loss": round(val_loss, 5) if val_loss is not None else None,
            "perplexity": round(val_ppl, 3) if val_ppl is not None else None,
            "grad_norm": round(gnorm, 4),
            "lr": lr,
            "tokens_per_sec": round(tps, 1),
        }
        history.append(evt)
        if on_event is not None:
            on_event(evt)

    final_val_loss, final_val_ppl = eval_val()

    # Export LoRA adapters separately before merging, if LoRA/QLoRA
    adapter_info = None
    if model.lora_enabled:
        adapter_dir = os.path.join(output_dir, "lora_adapter")
        os.makedirs(adapter_dir, exist_ok=True)
        with open(os.path.join(adapter_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(model.lora_config, f, indent=2)
        adapter_info = save_safetensors(
            os.path.join(adapter_dir, "adapter_model.safetensors"),
            model.lora_tensors(),
            metadata={"dropforge_mode": mode, "job_id": job_id},
        )
        model.merge_lora()

    merged_tensors = model.named_tensors()
    st_path = os.path.join(output_dir, "model.safetensors")
    st_info = save_safetensors(
        st_path,
        merged_tensors,
        metadata={
            "dropforge_job": job_id,
            "architecture": str(blueprint.get("architecture", "gpt_causal")),
            "training_mode": mode,
        },
    )

    gguf_path = os.path.join(output_dir, "model.gguf")
    gguf_info = save_gguf_v3(
        gguf_path,
        blueprint,
        tokenizer_vocab,
        merged_tensors,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(blueprint, f, indent=2)
    with open(os.path.join(output_dir, "train_cloud.py"), "w", encoding="utf-8") as f:
        f.write(generate_cloud_pytorch_recipe(blueprint, plan))

    sample_ids = model.generate([bos_id], max_new_tokens=16, temperature=0.7, top_k=10, eos_id=eos_id)
    elapsed = round(time.time() - t_start, 3)

    return {
        "job_id": job_id,
        "training_mode": mode,
        "initial_train_loss": round(initial_train_loss or init_val_loss, 5),
        "final_train_loss": round(final_train_loss, 5),
        "initial_val_loss": round(init_val_loss, 5),
        "final_val_loss": round(final_val_loss, 5),
        "initial_perplexity": round(init_val_ppl, 3),
        "final_perplexity": round(final_val_ppl, 3),
        "steps_completed": max_steps,
        "elapsed_sec": elapsed,
        "safetensors": st_info,
        "gguf": gguf_info,
        "lora_adapter": adapter_info,
        "sample_generated_ids": sample_ids,
        "history": history,
    }

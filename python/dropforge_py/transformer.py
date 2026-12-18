"""Modular Causal Transformer, RoPE, GQA, Sparse MoE, LoRA/QLoRA, and DPO Engine."""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .autograd import Tensor, cross_entropy_loss, embedding_lookup, log_sigmoid


def apply_rope(x: Tensor, seq_len: int, head_dim: int, theta: float = 10000.0) -> Tensor:
    """Applies Rotary Position Embeddings (RoPE) to `(B, H, S, D)` tensor."""
    half = head_dim // 2
    if half == 0:
        return x
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    angles = pos * freqs[None, :]
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]

    # Differentiable rotation via even/odd slices using linear transform
    x_data = x.data
    x_even = x_data[..., 0::2]
    x_odd = x_data[..., 1::2]
    out_arr = np.empty_like(x_data, dtype=np.float32)
    out_arr[..., 0::2] = x_even * cos - x_odd * sin
    out_arr[..., 1::2] = x_even * sin + x_odd * cos

    out = Tensor(out_arr, requires_grad=x.requires_grad, _children=(x,), _op="rope")

    def _backward() -> None:
        if out.grad is not None and x.requires_grad:
            g = out.grad
            g_even = g[..., 0::2]
            g_odd = g[..., 1::2]
            dx = np.empty_like(g, dtype=np.float32)
            dx[..., 0::2] = g_even * cos + g_odd * sin
            dx[..., 1::2] = -g_even * sin + g_odd * cos
            x._ensure_grad()[:] += dx

    out._backward = _backward
    return out


class LinearLoRA:
    """Linear projection supporting standard training, LoRA, and QLoRA-simulated 8/4-bit base."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator,
        name: str = "linear",
    ):
        self.name = name
        self.in_features = in_features
        self.out_features = out_features
        scale = 1.0 / math.sqrt(max(in_features, 1))
        self.weight = Tensor(
            rng.normal(0.0, scale, size=(in_features, out_features)).astype(np.float32),
            requires_grad=True,
        )
        self.lora_A: Optional[Tensor] = None
        self.lora_B: Optional[Tensor] = None
        self.lora_scale: float = 1.0
        self.quant_scale: Optional[np.ndarray] = None
        self.quant_int: Optional[np.ndarray] = None

    def enable_lora(self, rank: int, alpha: float, rng: np.random.Generator, qlora: bool = False) -> None:
        self.weight.requires_grad = False
        self.weight.zero_grad()
        if qlora:
            # Per-column symmetric int4/int8 simulated quantization of frozen base weights
            max_abs = np.max(np.abs(self.weight.data), axis=0, keepdims=True)
            qmax = 7.0  # signed 4-bit range [-7, 7]
            scale = np.maximum(max_abs / qmax, 1e-6).astype(np.float32)
            q = np.clip(np.round(self.weight.data / scale), -7, 7).astype(np.int8)
            self.quant_int = q
            self.quant_scale = scale
            # Store dequantized approximation in weight.data for fast matmul
            self.weight.data = (q.astype(np.float32) * scale).astype(np.float32)

        self.lora_A = Tensor(
            rng.normal(0.0, 1.0 / math.sqrt(max(rank, 1)), size=(self.in_features, rank)).astype(np.float32),
            requires_grad=True,
        )
        self.lora_B = Tensor(
            np.zeros((rank, self.out_features), dtype=np.float32),
            requires_grad=True,
        )
        self.lora_scale = float(alpha) / float(max(rank, 1))

    def merge_lora(self) -> None:
        if self.lora_A is not None and self.lora_B is not None:
            delta = np.matmul(self.lora_A.data, self.lora_B.data) * self.lora_scale
            self.weight.data = (self.weight.data + delta).astype(np.float32)
            self.lora_A = None
            self.lora_B = None
            self.lora_scale = 1.0
            self.quant_int = None
            self.quant_scale = None

    def parameters(self) -> List[Tensor]:
        out: List[Tensor] = []
        if self.weight.requires_grad:
            out.append(self.weight)
        if self.lora_A is not None and self.lora_A.requires_grad:
            out.append(self.lora_A)
        if self.lora_B is not None and self.lora_B.requires_grad:
            out.append(self.lora_B)
        return out

    def __call__(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.lora_A is not None and self.lora_B is not None:
            lora_out = (x @ self.lora_A) @ self.lora_B
            out = out + (lora_out * self.lora_scale)
        return out


class CausalAttention:
    """Multi-Head & Grouped-Query Causal Attention with RoPE."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, rng: np.random.Generator, layer_idx: int):
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim
        self.q_proj = LinearLoRA(d_model, d_model, rng, f"layers.{layer_idx}.attention.wq")
        self.k_proj = LinearLoRA(d_model, self.kv_dim, rng, f"layers.{layer_idx}.attention.wk")
        self.v_proj = LinearLoRA(d_model, self.kv_dim, rng, f"layers.{layer_idx}.attention.wv")
        self.o_proj = LinearLoRA(d_model, d_model, rng, f"layers.{layer_idx}.attention.wo")

    def lora_modules(self) -> List[LinearLoRA]:
        return [self.q_proj, self.k_proj, self.v_proj, self.o_proj]

    def parameters(self) -> List[Tensor]:
        ps: List[Tensor] = []
        for m in self.lora_modules():
            ps.extend(m.parameters())
        return ps

    def __call__(self, x: Tensor, rope_theta: float = 10000.0) -> Tensor:
        b, s, d = x.shape
        q = self.q_proj(x).reshape(b, s, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = apply_rope(q, s, self.head_dim, theta=rope_theta)
        k = apply_rope(k, s, self.head_dim, theta=rope_theta)

        if self.n_kv_heads < self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k = _repeat_kv(k, repeat)
            v = _repeat_kv(v, repeat)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale

        # Causal mask: future tokens -> -1e9
        mask = np.triu(np.full((s, s), -1e9, dtype=np.float32), k=1)
        scores = scores + Tensor(mask[None, None, :, :], requires_grad=False)
        attn = scores.softmax(axis=-1)
        ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(b, s, d)
        return self.o_proj(ctx)


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Differentiable GQA KV head expansion `(B, H_kv, S, D)` -> `(B, H_kv * n_rep, S, D)`."""
    if n_rep == 1:
        return x
    b, h_kv, s, d = x.shape
    expanded = np.repeat(x.data, n_rep, axis=1)
    out = Tensor(expanded, requires_grad=x.requires_grad, _children=(x,), _op="repeat_kv")

    def _backward() -> None:
        if out.grad is not None and x.requires_grad:
            g = out.grad.reshape(b, h_kv, n_rep, s, d).sum(axis=2)
            x._ensure_grad()[:] += g

    out._backward = _backward
    return out


class SwiGLUFFN:
    def __init__(self, d_model: int, d_ff: int, activation: str, rng: np.random.Generator, prefix: str):
        self.activation = activation
        self.gate = LinearLoRA(d_model, d_ff, rng, f"{prefix}.w_gate")
        self.up = LinearLoRA(d_model, d_ff, rng, f"{prefix}.w_up")
        self.down = LinearLoRA(d_ff, d_model, rng, f"{prefix}.w_down")

    def lora_modules(self) -> List[LinearLoRA]:
        return [self.gate, self.up, self.down]

    def parameters(self) -> List[Tensor]:
        ps: List[Tensor] = []
        for m in self.lora_modules():
            ps.extend(m.parameters())
        return ps

    def __call__(self, x: Tensor) -> Tensor:
        if self.activation == "gelu":
            return self.down(self.up(x).gelu())
        return self.down(self.gate(x).silu() * self.up(x))


class SparseMoEFFN:
    """Differentiable Top-K Sparse Mixture-of-Experts Feed-Forward Layer."""

    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int, activation: str, rng: np.random.Generator, layer_idx: int):
        self.num_experts = max(num_experts, 2)
        self.top_k = max(1, min(top_k, self.num_experts))
        self.router = LinearLoRA(d_model, self.num_experts, rng, f"layers.{layer_idx}.moe.router")
        self.experts = [
            SwiGLUFFN(d_model, d_ff, activation, rng, f"layers.{layer_idx}.moe.expert_{e}")
            for e in range(self.num_experts)
        ]

    def lora_modules(self) -> List[LinearLoRA]:
        mods = [self.router]
        for ex in self.experts:
            mods.extend(ex.lora_modules())
        return mods

    def parameters(self) -> List[Tensor]:
        ps = self.router.parameters()
        for ex in self.experts:
            ps.extend(ex.parameters())
        return ps

    def __call__(self, x: Tensor) -> Tensor:
        b, s, d = x.shape
        gate_probs = self.router(x).softmax(axis=-1)  # (B, S, E)
        # Mask out non-top-k experts softly per token while preserving gradient flow to chosen experts
        p_arr = gate_probs.data
        top_idx = np.argpartition(p_arr, -self.top_k, axis=-1)[..., -self.top_k :]
        mask = np.zeros_like(p_arr, dtype=np.float32)
        np.put_along_axis(mask, top_idx, 1.0, axis=-1)
        masked_probs = gate_probs * Tensor(mask, requires_grad=False)
        denom = masked_probs.sum(axis=-1, keepdims=True) + 1e-6
        weights = masked_probs * (Tensor(1.0 / denom.data, requires_grad=False))

        acc: Optional[Tensor] = None
        for e_idx, ex in enumerate(self.experts):
            w_e = Tensor(weights.data[..., e_idx : e_idx + 1], requires_grad=False)
            # Keep router gradient connected through weights slice
            e_slice = weights * Tensor(
                np.eye(self.num_experts, dtype=np.float32)[e_idx][None, None, :],
                requires_grad=False,
            )
            e_weight = e_slice.sum(axis=-1, keepdims=True)
            contrib = ex(x) * e_weight
            acc = contrib if acc is None else (acc + contrib)
        assert acc is not None
        return acc


class TransformerBlock:
    def __init__(self, blueprint: dict, rng: np.random.Generator, layer_idx: int):
        d = int(blueprint["d_model"])
        nh = int(blueprint["n_heads"])
        nkv = int(blueprint["n_kv_heads"])
        d_ff = int(blueprint["d_ff"])
        n_exp = int(blueprint.get("num_experts", 1))
        top_k = int(blueprint.get("top_k_experts", 1))
        self.norm_type = blueprint.get("norm_type", "rmsnorm")
        act = blueprint.get("activation", "swiglu")

        self.attn_norm_w = Tensor(np.ones((d,), dtype=np.float32), requires_grad=True)
        self.ffn_norm_w = Tensor(np.ones((d,), dtype=np.float32), requires_grad=True)
        self.attn_norm_b = Tensor(np.zeros((d,), dtype=np.float32), requires_grad=(self.norm_type == "layernorm"))
        self.ffn_norm_b = Tensor(np.zeros((d,), dtype=np.float32), requires_grad=(self.norm_type == "layernorm"))

        self.attn = CausalAttention(d, nh, nkv, rng, layer_idx)
        if n_exp > 1:
            self.ffn = SparseMoEFFN(d, d_ff, n_exp, top_k, act, rng, layer_idx)
        else:
            self.ffn = SwiGLUFFN(d, d_ff, act, rng, f"layers.{layer_idx}.ffn")

    def norm(self, x: Tensor, w: Tensor, b: Tensor) -> Tensor:
        if self.norm_type == "layernorm":
            return x.layernorm(w, b)
        return x.rmsnorm(w)

    def lora_modules(self) -> List[LinearLoRA]:
        return self.attn.lora_modules() + self.ffn.lora_modules()

    def parameters(self) -> List[Tensor]:
        ps = [self.attn_norm_w, self.ffn_norm_w]
        if self.norm_type == "layernorm":
            ps.extend([self.attn_norm_b, self.ffn_norm_b])
        ps.extend(self.attn.parameters())
        ps.extend(self.ffn.parameters())
        return ps

    def __call__(self, x: Tensor) -> Tensor:
        h = x + self.attn(self.norm(x, self.attn_norm_w, self.attn_norm_b))
        out = h + self.ffn(self.norm(h, self.ffn_norm_w, self.ffn_norm_b))
        return out


class DropForgeTransformer:
    """Complete Blueprint-driven Causal Transformer with Pre-Train, LoRA/QLoRA, DPO, and Export."""

    def __init__(self, blueprint: dict, seed: int = 42):
        self.blueprint = blueprint
        self.rng = np.random.default_rng(seed)
        self.vocab_size = int(blueprint["vocab_size"])
        self.context_length = int(blueprint["context_length"])
        self.d_model = int(blueprint["d_model"])
        self.n_layers = int(blueprint["n_layers"])
        self.tie_embeddings = bool(blueprint.get("tie_embeddings", True))
        self.norm_type = blueprint.get("norm_type", "rmsnorm")

        self.tok_emb = Tensor(
            self.rng.normal(0.0, 0.02, size=(self.vocab_size, self.d_model)).astype(np.float32),
            requires_grad=True,
        )
        self.blocks = [TransformerBlock(blueprint, self.rng, i) for i in range(self.n_layers)]
        self.final_norm_w = Tensor(np.ones((self.d_model,), dtype=np.float32), requires_grad=True)
        self.final_norm_b = Tensor(np.zeros((self.d_model,), dtype=np.float32), requires_grad=(self.norm_type == "layernorm"))
        self.lm_head = (
            None
            if self.tie_embeddings
            else LinearLoRA(self.d_model, self.vocab_size, self.rng, "lm_head")
        )
        self.lora_enabled = False
        self.lora_config: Optional[dict] = None

    def enable_lora(self, rank: int = 8, alpha: float = 16.0, qlora: bool = False) -> None:
        self.tok_emb.requires_grad = False
        self.final_norm_w.requires_grad = False
        self.final_norm_b.requires_grad = False
        for blk in self.blocks:
            blk.attn_norm_w.requires_grad = False
            blk.ffn_norm_w.requires_grad = False
            blk.attn_norm_b.requires_grad = False
            blk.ffn_norm_b.requires_grad = False
            for mod in blk.lora_modules():
                mod.enable_lora(rank, alpha, self.rng, qlora=qlora)
        if self.lm_head is not None:
            self.lm_head.enable_lora(rank, alpha, self.rng, qlora=qlora)
        self.lora_enabled = True
        self.lora_config = {
            "rank": rank,
            "alpha": alpha,
            "qlora": qlora,
            "target_modules": ["wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"],
        }

    def merge_lora(self) -> None:
        for blk in self.blocks:
            for mod in blk.lora_modules():
                mod.merge_lora()
        if self.lm_head is not None:
            self.lm_head.merge_lora()
        self.lora_enabled = False

    def trainable_parameters(self) -> List[Tensor]:
        ps: List[Tensor] = []
        if self.tok_emb.requires_grad:
            ps.append(self.tok_emb)
        for blk in self.blocks:
            ps.extend(blk.parameters())
        if self.final_norm_w.requires_grad:
            ps.append(self.final_norm_w)
        if self.final_norm_b.requires_grad:
            ps.append(self.final_norm_b)
        if self.lm_head is not None:
            ps.extend(self.lm_head.parameters())
        return ps

    def forward(self, input_ids: np.ndarray) -> Tensor:
        h = embedding_lookup(self.tok_emb, input_ids)
        for blk in self.blocks:
            h = blk(h)
        if self.norm_type == "layernorm":
            h = h.layernorm(self.final_norm_w, self.final_norm_b)
        else:
            h = h.rmsnorm(self.final_norm_w)
        if self.lm_head is not None:
            return self.lm_head(h)
        return h @ self.tok_emb.transpose(1, 0)

    def loss(self, input_ids: np.ndarray, targets: np.ndarray) -> Tensor:
        logits = self.forward(input_ids)
        return cross_entropy_loss(logits, targets, ignore_index=-100)

    def sequence_logprob(self, input_ids: np.ndarray, targets: np.ndarray) -> Tensor:
        """Computes differentiable summed log-probability over non-ignored target tokens (for DPO)."""
        logits = self.forward(input_ids)
        b, s, v = logits.shape
        shifted = logits.data - np.max(logits.data, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        log_probs = shifted - lse

        tgt = np.asarray(targets, dtype=np.int64)
        mask = (tgt != -100).astype(np.float32)
        safe_tgt = np.where(tgt != -100, tgt, 0)
        gathered = np.take_along_axis(log_probs, safe_tgt[..., None], axis=-1)[..., 0] * mask
        total = np.sum(gathered, axis=-1)

        out = Tensor(total.astype(np.float32), requires_grad=logits.requires_grad, _children=(logits,), _op="seq_logprob")

        def _backward() -> None:
            if out.grad is not None and logits.requires_grad:
                probs = np.exp(log_probs)
                grad = -probs * mask[..., None]
                rows = np.arange(b)[:, None]
                cols = np.arange(s)[None, :]
                grad[rows, cols, safe_tgt] += mask
                grad *= out.grad[:, None, None]
                logits._ensure_grad()[:] += grad

        out._backward = _backward
        return out

    def dpo_loss(
        self,
        chosen_in: np.ndarray,
        chosen_tgt: np.ndarray,
        rejected_in: np.ndarray,
        rejected_tgt: np.ndarray,
        ref_chosen_lp: np.ndarray,
        ref_rejected_lp: np.ndarray,
        beta: float = 0.1,
    ) -> Tensor:
        pi_w = self.sequence_logprob(chosen_in, chosen_tgt)
        pi_l = self.sequence_logprob(rejected_in, rejected_tgt)
        diff = (pi_w - Tensor(ref_chosen_lp)) - (pi_l - Tensor(ref_rejected_lp))
        return (-log_sigmoid(diff * beta)).mean()

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        top_k: int = 20,
        eos_id: Optional[int] = None,
    ) -> List[int]:
        ids = list(prompt_ids[-self.context_length :])
        if not ids:
            ids = [1]
        generated: List[int] = []
        for _ in range(max_new_tokens):
            ctx = np.array([ids[-self.context_length :]], dtype=np.int64)
            logits = self.forward(ctx).data[0, -1]
            if temperature <= 1e-4:
                next_id = int(np.argmax(logits))
            else:
                scaled = logits / float(temperature)
                if 0 < top_k < len(scaled):
                    top_idx = np.argpartition(scaled, -top_k)[-top_k:]
                    mask = np.full_like(scaled, -1e9)
                    mask[top_idx] = scaled[top_idx]
                    scaled = mask
                scaled -= np.max(scaled)
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                next_id = int(self.rng.choice(len(probs), p=probs))
            ids.append(next_id)
            generated.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break
        return generated

    def named_tensors(self) -> Dict[str, np.ndarray]:
        """Exports canonical tensor dictionary (merges LoRA if requested separately or exports base)."""
        out: Dict[str, np.ndarray] = {
            "tok_embeddings.weight": self.tok_emb.data.copy(),
            "output_norm.weight": self.final_norm_w.data.copy(),
        }
        for i, blk in enumerate(self.blocks):
            out[f"layers.{i}.attention_norm.weight"] = blk.attn_norm_w.data.copy()
            out[f"layers.{i}.ffn_norm.weight"] = blk.ffn_norm_w.data.copy()
            for mod in blk.lora_modules():
                out[f"{mod.name}.weight"] = mod.weight.data.copy()
        if self.lm_head is not None:
            out["lm_head.weight"] = self.lm_head.weight.data.copy()
        return out

    def lora_tensors(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for blk in self.blocks:
            for mod in blk.lora_modules():
                if mod.lora_A is not None and mod.lora_B is not None:
                    out[f"{mod.name}.lora_A"] = mod.lora_A.data.copy()
                    out[f"{mod.name}.lora_B"] = mod.lora_B.data.copy()
        if self.lm_head is not None and self.lm_head.lora_A is not None and self.lm_head.lora_B is not None:
            out["lm_head.lora_A"] = self.lm_head.lora_A.data.copy()
            out["lm_head.lora_B"] = self.lm_head.lora_B.data.copy()
        return out

    def load_state_dict(self, tensors: Dict[str, np.ndarray]) -> None:
        if "tok_embeddings.weight" in tensors and tensors["tok_embeddings.weight"].shape == self.tok_emb.shape:
            self.tok_emb.data = tensors["tok_embeddings.weight"].astype(np.float32).copy()
        if "output_norm.weight" in tensors and tensors["output_norm.weight"].shape == self.final_norm_w.shape:
            self.final_norm_w.data = tensors["output_norm.weight"].astype(np.float32).copy()
        for i, blk in enumerate(self.blocks):
            ak = f"layers.{i}.attention_norm.weight"
            fk = f"layers.{i}.ffn_norm.weight"
            if ak in tensors and tensors[ak].shape == blk.attn_norm_w.shape:
                blk.attn_norm_w.data = tensors[ak].astype(np.float32).copy()
            if fk in tensors and tensors[fk].shape == blk.ffn_norm_w.shape:
                blk.ffn_norm_w.data = tensors[fk].astype(np.float32).copy()
            for mod in blk.lora_modules():
                wk = f"{mod.name}.weight"
                if wk in tensors and tensors[wk].shape == mod.weight.shape:
                    mod.weight.data = tensors[wk].astype(np.float32).copy()
        if self.lm_head is not None and "lm_head.weight" in tensors and tensors["lm_head.weight"].shape == self.lm_head.weight.shape:
            self.lm_head.weight.data = tensors["lm_head.weight"].astype(np.float32).copy()

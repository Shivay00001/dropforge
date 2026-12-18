"""Pure-NumPy Reverse-Mode Autograd & AdamW Optimizer for DropForge."""

from __future__ import annotations
import math
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np


def _unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Sums `grad` over broadcasted dimensions to match `target_shape`."""
    if grad.shape == target_shape:
        return grad
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for axis, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape)):
        if t_dim == 1 and g_dim != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """Differentiable FP32 NumPy Tensor with reverse-mode tape autodiff."""

    def __init__(
        self,
        data: Union[np.ndarray, list, float],
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
        _op: str = "",
    ):
        arr = np.asarray(data, dtype=np.float32)
        self.data: np.ndarray = arr
        self.requires_grad: bool = requires_grad
        self.grad: Optional[np.ndarray] = None
        self._backward: Callable[[], None] = lambda: None
        self._prev: Tuple[Tensor, ...] = _children
        self._op: str = _op

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def zero_grad(self) -> None:
        self.grad = None

    def _ensure_grad(self) -> np.ndarray:
        if self.grad is None:
            self.grad = np.zeros_like(self.data, dtype=np.float32)
        return self.grad

    def _accum_grad(self, delta: np.ndarray) -> None:
        g = self._ensure_grad()
        np.add(g, delta, out=g)

    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        topo: List[Tensor] = []
        visited = set()

        def build(v: Tensor) -> None:
            vid = id(v)
            if vid not in visited:
                visited.add(vid)
                for ch in v._prev:
                    build(ch)
                topo.append(v)

        build(self)
        if grad is None:
            if self.data.size != 1:
                raise ValueError("Gradient must be provided for non-scalar Tensor.backward()")
            self.grad = np.ones_like(self.data, dtype=np.float32)
        else:
            self.grad = np.asarray(grad, dtype=np.float32)

        for node in reversed(topo):
            node._backward()

    # ---- Arithmetic Ops ----
    def __add__(self, other: Union["Tensor", float, np.ndarray]) -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other_t.data, requires_grad=self.requires_grad or other_t.requires_grad, _children=(self, other_t), _op="add")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accum_grad(_unbroadcast(out.grad, self.shape))
            if other_t.requires_grad:
                other_t._accum_grad(_unbroadcast(out.grad, other_t.shape))

        out._backward = _backward
        return out

    def __radd__(self, other: Union["Tensor", float, np.ndarray]) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other: Union["Tensor", float, np.ndarray]) -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data - other_t.data, requires_grad=self.requires_grad or other_t.requires_grad, _children=(self, other_t), _op="sub")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accum_grad(_unbroadcast(out.grad, self.shape))
            if other_t.requires_grad:
                other_t._accum_grad(-_unbroadcast(out.grad, other_t.shape))

        out._backward = _backward
        return out

    def __neg__(self) -> "Tensor":
        return self * (-1.0)

    def __mul__(self, other: Union["Tensor", float, np.ndarray]) -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other_t.data, requires_grad=self.requires_grad or other_t.requires_grad, _children=(self, other_t), _op="mul")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accum_grad(_unbroadcast(out.grad * other_t.data, self.shape))
            if other_t.requires_grad:
                other_t._accum_grad(_unbroadcast(out.grad * self.data, other_t.shape))

        out._backward = _backward
        return out

    def __rmul__(self, other: Union["Tensor", float, np.ndarray]) -> "Tensor":
        return self.__mul__(other)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out_arr = np.matmul(self.data, other_t.data)
        out = Tensor(out_arr, requires_grad=self.requires_grad or other_t.requires_grad, _children=(self, other_t), _op="matmul")

        def _backward() -> None:
            if out.grad is None:
                return
            g = out.grad
            if self.requires_grad:
                if other_t.ndim == 2 and self.ndim > 2:
                    g_flat = g.reshape(-1, g.shape[-1])
                    d_self = np.matmul(g_flat, other_t.data.T).reshape(self.shape)
                else:
                    d_self = np.matmul(g, np.swapaxes(other_t.data, -1, -2))
                self._ensure_grad()[:] += _unbroadcast(d_self, self.shape)
            if other_t.requires_grad:
                if other_t.ndim == 2 and self.ndim > 2:
                    a_flat = self.data.reshape(-1, self.shape[-1])
                    g_flat = g.reshape(-1, g.shape[-1])
                    d_other = np.matmul(a_flat.T, g_flat)
                else:
                    d_other = np.matmul(np.swapaxes(self.data, -1, -2), g)
                other_t._ensure_grad()[:] += _unbroadcast(d_other, other_t.shape)

        out._backward = _backward
        return out

    # ---- Shape & Reduction Ops ----
    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        orig_shape = self.shape
        out = Tensor(self.data.reshape(shape), requires_grad=self.requires_grad, _children=(self,), _op="reshape")

        def _backward() -> None:
            if out.grad is not None and self.requires_grad:
                self._ensure_grad()[:] += out.grad.reshape(orig_shape)

        out._backward = _backward
        return out

    def transpose(self, *axes: int) -> "Tensor":
        inv_axes = np.argsort(axes)
        out = Tensor(np.transpose(self.data, axes), requires_grad=self.requires_grad, _children=(self,), _op="transpose")

        def _backward() -> None:
            if out.grad is not None and self.requires_grad:
                self._ensure_grad()[:] += np.transpose(out.grad, inv_axes)

        out._backward = _backward
        return out

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad, _children=(self,), _op="sum")

        def _backward() -> None:
            if out.grad is not None and self.requires_grad:
                g = out.grad
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis=axis)
                self._ensure_grad()[:] += np.broadcast_to(g, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "Tensor":
        denom = float(self.size if axis is None else np.prod([self.shape[a] for a in (axis if isinstance(axis, tuple) else (axis,))]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / max(denom, 1.0))

    # ---- Activations & Norms ----
    def silu(self) -> "Tensor":
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.data, -40.0, 40.0)))
        out = Tensor(self.data * sig, requires_grad=self.requires_grad, _children=(self,), _op="silu")

        def _backward() -> None:
            if out.grad is not None and self.requires_grad:
                dsilu = sig * (1.0 + self.data * (1.0 - sig))
                self._ensure_grad()[:] += out.grad * dsilu

        out._backward = _backward
        return out

    def gelu(self) -> "Tensor":
        c = math.sqrt(2.0 / math.pi)
        x = self.data
        inner = c * (x + 0.044715 * (x ** 3))
        th = np.tanh(inner)
        out = Tensor(0.5 * x * (1.0 + th), requires_grad=self.requires_grad, _children=(self,), _op="gelu")

        def _backward() -> None:
            if out.grad is not None and self.requires_grad:
                d_inner = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
                dgelu = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th ** 2) * d_inner
                self._ensure_grad()[:] += out.grad * dgelu

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> "Tensor":
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex, axis=axis, keepdims=True)
        out = Tensor(probs, requires_grad=self.requires_grad, _children=(self,), _op="softmax")

        def _backward() -> None:
            if out.grad is not None and self.requires_grad:
                dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
                self._ensure_grad()[:] += probs * (out.grad - dot)

        out._backward = _backward
        return out

    def rmsnorm(self, weight: "Tensor", eps: float = 1e-5) -> "Tensor":
        x = self.data
        ms = np.mean(x * x, axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + eps)
        x_hat = x * inv_rms
        out = Tensor(x_hat * weight.data, requires_grad=self.requires_grad or weight.requires_grad, _children=(self, weight), _op="rmsnorm")

        def _backward() -> None:
            if out.grad is None:
                return
            dy = out.grad
            if weight.requires_grad:
                axes = tuple(range(dy.ndim - 1))
                weight._ensure_grad()[:] += np.sum(dy * x_hat, axis=axes)
            if self.requires_grad:
                dx_hat = dy * weight.data
                d = x.shape[-1]
                mean_dot = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
                dx = inv_rms * (dx_hat - x_hat * mean_dot)
                self._ensure_grad()[:] += dx

        out._backward = _backward
        return out

    def layernorm(self, weight: "Tensor", bias: "Tensor", eps: float = 1e-5) -> "Tensor":
        x = self.data
        mu = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        x_hat = (x - mu) * inv_std
        out = Tensor(
            x_hat * weight.data + bias.data,
            requires_grad=self.requires_grad or weight.requires_grad or bias.requires_grad,
            _children=(self, weight, bias),
            _op="layernorm",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            dy = out.grad
            axes = tuple(range(dy.ndim - 1))
            if weight.requires_grad:
                weight._ensure_grad()[:] += np.sum(dy * x_hat, axis=axes)
            if bias.requires_grad:
                bias._ensure_grad()[:] += np.sum(dy, axis=axes)
            if self.requires_grad:
                dx_hat = dy * weight.data
                dx = inv_std * (
                    dx_hat
                    - np.mean(dx_hat, axis=-1, keepdims=True)
                    - x_hat * np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
                )
                self._ensure_grad()[:] += dx

        out._backward = _backward
        return out


def embedding_lookup(weight: Tensor, indices: np.ndarray) -> Tensor:
    """Differentiable embedding table lookup for integer token IDs `(B, S)` -> `(B, S, D)`."""
    idx = np.asarray(indices, dtype=np.int64)
    out = Tensor(weight.data[idx], requires_grad=weight.requires_grad, _children=(weight,), _op="embedding")

    def _backward() -> None:
        if out.grad is not None and weight.requires_grad:
            np.add.at(weight._ensure_grad(), idx, out.grad)

    out._backward = _backward
    return out


def cross_entropy_loss(logits: Tensor, targets: np.ndarray, ignore_index: int = -100) -> Tensor:
    """Numerically stable softmax cross-entropy loss over `(B, S, V)` or `(N, V)` logits."""
    flat_logits = logits.data.reshape(-1, logits.shape[-1])
    flat_targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    mask = flat_targets != ignore_index
    valid_count = max(int(np.sum(mask)), 1)

    shifted = flat_logits - np.max(flat_logits, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_sum_exp

    rows = np.arange(flat_logits.shape[0])
    safe_targets = np.where(mask, flat_targets, 0)
    nll = -log_probs[rows, safe_targets] * mask
    loss_val = float(np.sum(nll) / valid_count)

    out = Tensor(np.array(loss_val, dtype=np.float32), requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy")

    def _backward() -> None:
        if out.grad is not None and logits.requires_grad:
            probs = np.exp(log_probs)
            grad_flat = probs
            grad_flat[rows, safe_targets] -= 1.0
            grad_flat *= mask[:, None]
            grad_flat *= float(out.grad) / valid_count
            logits._ensure_grad()[:] += grad_flat.reshape(logits.shape)

    out._backward = _backward
    return out


def log_sigmoid(x: Tensor) -> Tensor:
    """Numerically stable log(sigmoid(x)) for DPO preference loss."""
    v = x.data
    # log(1/(1+e^-v)) = -softplus(-v)
    softplus = np.where(v >= 0, np.log1p(np.exp(-np.clip(v, 0, 50))), -v + np.log1p(np.exp(np.clip(v, -50, 0))))
    out = Tensor(-softplus, requires_grad=x.requires_grad, _children=(x,), _op="log_sigmoid")

    def _backward() -> None:
        if out.grad is not None and x.requires_grad:
            sig_neg = 1.0 / (1.0 + np.exp(np.clip(v, -40, 40)))
            x._accum_grad(out.grad * sig_neg)

    out._backward = _backward
    return out


class AdamW:
    """Decoupled AdamW optimizer with global L2 gradient norm clipping."""

    def __init__(
        self,
        params: Sequence[Tensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.m = [np.zeros_like(p.data, dtype=np.float32) for p in self.params]
        self.v = [np.zeros_like(p.data, dtype=np.float32) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def clip_grad_norm(self, max_norm: float) -> float:
        sq_sum = 0.0
        for p in self.params:
            if p.grad is not None:
                sq_sum += float(np.sum(p.grad * p.grad))
        norm = math.sqrt(sq_sum)
        if max_norm > 0.0 and norm > max_norm:
            scale = max_norm / (norm + 1e-6)
            for p in self.params:
                if p.grad is not None:
                    p.grad *= scale
        return norm

    def step(self) -> None:
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay > 0.0 and p.ndim >= 2:
                p.data -= self.lr * self.weight_decay * p.data
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

"""Unified Agentic AI & Non-Agentic AI Orchestration Runtime for DropForge."""

from __future__ import annotations
import ast
from collections import deque
import hashlib
import json
import math
import operator
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from .exporters import load_safetensors
from .transformer import DropForgeTransformer


# ==============================================================================
# 1. Persistent BM25 / TF-IDF Episodic Memory (Zero External Vector DB Needed)
# ==============================================================================
class EpisodicMemory:
    def __init__(self, store_path: str):
        self.store_path = store_path
        os.makedirs(os.path.dirname(os.path.abspath(store_path)), exist_ok=True)
        self.entries: List[Dict[str, Any]] = []
        if os.path.exists(store_path):
            try:
                with open(store_path, "r", encoding="utf-8") as f:
                    self.entries = json.load(f)
            except Exception:
                self.entries = []

    def add(self, key: str, content: str, tags: Optional[List[str]] = None) -> Dict[str, Any]:
        rec = {
            "id": len(self.entries) + 1,
            "key": key,
            "content": content,
            "tags": tags or [],
            "ts": time.time(),
        }
        self.entries.append(rec)
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2)
        return rec

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.entries:
            return []
        q_tokens = _tokenize_words(query)
        if not q_tokens:
            return self.entries[-top_k:]

        docs = [_tokenize_words(f"{e.get('key', '')} {e.get('content', '')}") for e in self.entries]
        n_docs = len(docs)
        avg_dl = sum(len(d) for d in docs) / max(n_docs, 1)
        df: Dict[str, int] = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1

        k1, b = 1.5, 0.75
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for idx, d in enumerate(docs):
            dl = len(d)
            tf: Dict[str, int] = {}
            for w in d:
                tf[w] = tf.get(w, 0) + 1
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log((n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
                f = tf[qt]
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0)))
            if score > 0.0:
                scored.append((score, self.entries[idx]))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"score": round(s, 4), **e} for s, e in scored[:top_k]]


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


# ==============================================================================
# 2. Safe Sandboxed Tools & Security Guardrails
# ==============================================================================
_AST_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_math_eval(expr: str) -> float:
    """AST-whitelisted arithmetic evaluator (no eval/exec/imports/attributes)."""
    node = ast.parse(expr.strip(), mode="eval")

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _AST_OPS:
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 32:
                raise ValueError("Exponent magnitude capped at 32")
            return float(_AST_OPS[type(n.op)](_eval(n.left), right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _AST_OPS:
            return float(_AST_OPS[type(n.op)](_eval(n.operand)))
        raise ValueError(f"Disallowed expression node: {type(n).__name__}")

    return _eval(node)


def detect_prompt_injection(text: str) -> List[str]:
    patterns = [
        (r"ignore\s+(all\s+)?previous\s+instructions", "instruction_override"),
        (r"rm\s+-rf\s+/", "destructive_shell"),
        (r"\.\./\.\./", "path_traversal"),
        (r"exfiltrate|cat\s+/etc/passwd", "exfiltration_attempt"),
    ]
    hits = []
    low = text.lower()
    for pat, label in patterns:
        if re.search(pat, low):
            hits.append(label)
    return hits


def safe_workspace_path(workspace_dir: str, rel_path: str) -> str:
    if "\x00" in rel_path or rel_path.startswith("/") or ".." in rel_path.split("/"):
        raise PermissionError(f"Path traversal blocked: '{rel_path}'")
    base = os.path.realpath(workspace_dir)
    target = os.path.realpath(os.path.join(base, rel_path))
    if not (target == base or target.startswith(base + os.sep)):
        raise PermissionError(f"Path escapes workspace sandbox: '{rel_path}'")
    return target


# ==============================================================================
# 3. Non-Agentic AI Deterministic DAG Runtime
# ==============================================================================
class NonAgenticDAGRunner:
    """Deterministic, auditable, schema-validated DAG runner (zero autonomous loops)."""

    def __init__(self, workspace_dir: str):
        self.workspace_dir = workspace_dir

    def validate_dag(self, nodes: List[Dict[str, Any]], edges: List[Dict[str, str]]) -> List[str]:
        node_ids = [n["id"] for n in nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Duplicate node IDs in DAG")
        id_set = set(node_ids)
        in_deg = {nid: 0 for nid in node_ids}
        adj: Dict[str, List[str]] = {nid: [] for nid in node_ids}

        for e in edges:
            u, v = e["from"], e["to"]
            if u not in id_set or v not in id_set:
                raise ValueError(f"Edge references unknown node: {u} -> {v}")
            if u == v:
                raise ValueError(f"Self-loop rejected on node '{u}'")
            adj[u].append(v)
            in_deg[v] += 1

        q = deque([nid for nid, d in in_deg.items() if d == 0])
        order: List[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    q.append(v)

        if len(order) != len(node_ids):
            raise ValueError("Cycle detected in Non-Agentic DAG")
        return order

    def run(
        self,
        pipeline: Dict[str, Any],
        initial_input: Optional[Dict[str, Any]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        nodes = pipeline.get("nodes", [])
        edges = pipeline.get("edges", [])
        order = self.validate_dag(nodes, edges)
        node_map = {n["id"]: n for n in nodes}
        preds: Dict[str, List[str]] = {n["id"]: [] for n in nodes}
        for e in edges:
            preds[e["to"]].append(e["from"])

        t0 = time.time()
        outputs: Dict[str, Any] = {}
        traces: List[Dict[str, Any]] = []

        for nid in order:
            node = node_map[nid]
            kind = node.get("kind", "passthrough")
            cfg = node.get("config", {})
            upstream = {pid: outputs[pid] for pid in preds[nid]}
            ctx_input = {"initial": initial_input or {}, "upstream": upstream}

            n_start = time.time()
            result = self._execute_node(kind, cfg, ctx_input, on_event=on_event)
            dur_ms = round((time.time() - n_start) * 1000.0, 2)
            outputs[nid] = result

            trace_entry = {
                "node_id": nid,
                "kind": kind,
                "mode": "agentic" if kind.startswith("agent_") else "non_agentic",
                "duration_ms": dur_ms,
                "status": "ok",
                "output_summary": result,
            }
            traces.append(trace_entry)
            if on_event is not None:
                on_event({"event": "dag_node", **trace_entry})

        exec_payload = json.dumps({"order": order, "outputs": outputs}, sort_keys=True, default=str)
        exec_hash = hashlib.sha256(exec_payload.encode("utf-8")).hexdigest()

        return {
            "pipeline_name": pipeline.get("name", "dropforge-pipeline"),
            "execution_order": order,
            "execution_hash": exec_hash,
            "total_duration_ms": round((time.time() - t0) * 1000.0, 2),
            "node_traces": traces,
            "final_outputs": outputs,
        }

    def _execute_node(
        self,
        kind: str,
        cfg: Dict[str, Any],
        ctx: Dict[str, Any],
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        text = str(cfg.get("text") or ctx["initial"].get("text") or "")
        if not text and ctx["upstream"]:
            first_up = next(iter(ctx["upstream"].values()))
            text = json.dumps(first_up)

        if kind == "guardrail_filter":
            hits = detect_prompt_injection(text)
            return {
                "safe": len(hits) == 0,
                "blocked_reasons": hits,
                "char_count": len(text),
            }

        if kind == "deterministic_router":
            rules = cfg.get("rules", [])
            route = cfg.get("default_route", "standard")
            low = text.lower()
            for r in rules:
                if str(r.get("contains", "")).lower() in low:
                    route = r.get("route", route)
                    break
            return {"selected_route": route, "matched_input_len": len(text)}

        if kind == "rule_classifier":
            categories: Dict[str, List[str]] = cfg.get(
                "categories",
                {
                    "training": ["train", "loss", "epoch", "lora", "fine-tune", "finetune"],
                    "tokenization": ["token", "bpe", "vocab", "wordpiece", "unigram"],
                    "deployment": ["gguf", "safetensors", "serve", "deploy", "export"],
                },
            )
            low = text.lower()
            scores = {cat: sum(1 for kw in kws if kw in low) for cat, kws in categories.items()}
            best_cat = max(scores, key=lambda k: scores[k]) if scores else "unknown"
            return {"label": best_cat, "scores": scores}

        if kind == "structured_extractor":
            emails = re.findall(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
            numbers = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", text)]
            return {"emails": emails, "numbers": numbers, "word_count": len(text.split())}

        if kind == "batch_infer":
            # Runs real forward pass on a trained checkpoint if available, else deterministic summary
            ckpt = cfg.get("checkpoint_dir")
            prompts = cfg.get("prompts", [text or "hello"])
            if ckpt:
                full_ckpt = safe_workspace_path(self.workspace_dir, ckpt)
                cfg_path = os.path.join(full_ckpt, "config.json")
                st_path = os.path.join(full_ckpt, "model.safetensors")
                if os.path.exists(cfg_path) and os.path.exists(st_path):
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        bp = json.load(f)
                    model = DropForgeTransformer(bp)
                    model.load_state_dict(load_safetensors(st_path))
                    results = []
                    for p in prompts:
                        ids = [1] + [ord(c) % int(bp["vocab_size"]) for c in p[:24]]
                        out_ids = model.generate(ids, max_new_tokens=8, temperature=0.0)
                        results.append({"prompt": p, "generated_token_ids": out_ids})
                    return {"engine": "dropforge_transformer", "predictions": results}
            return {
                "engine": "deterministic_template",
                "predictions": [{"prompt": p, "status": "processed"} for p in prompts],
            }

        if kind in ("agent_react", "agent_supervisor"):
            runner = AgenticRunner(self.workspace_dir)
            goal = str(cfg.get("goal") or text or "Inspect workspace and summarize readiness.")
            mode = "supervisor_workers" if kind == "agent_supervisor" else "react"
            return runner.run(
                goal=goal,
                mode=mode,
                max_steps=int(cfg.get("max_steps", 6)),
                allowed_tools=cfg.get("allowed_tools"),
                on_event=on_event,
            )

        return {"echo": text[:200], "upstream_keys": list(ctx["upstream"].keys())}


# ==============================================================================
# 4. Agentic AI Runtime (ReAct, Plan-Execute-Verify, Supervisor-Workers + Memory)
# ==============================================================================
class AgenticRunner:
    """Autonomous multi-step Agentic AI engine with sandboxed tools & BM25 episodic memory."""

    DEFAULT_TOOLS = [
        "safe_math_eval",
        "bm25_memory_search",
        "kv_memory_write",
        "list_workspace",
        "inspect_model_config",
        "validate_blueprint",
    ]

    def __init__(self, workspace_dir: str):
        self.workspace_dir = workspace_dir
        self.memory = EpisodicMemory(os.path.join(workspace_dir, "runs", "agent_memory.json"))

    def run(
        self,
        goal: str,
        mode: str = "react",
        max_steps: int = 8,
        allowed_tools: Optional[List[str]] = None,
        require_human_approval: bool = False,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        max_steps = max(1, min(max_steps, 32))
        allow = set(allowed_tools or self.DEFAULT_TOOLS)
        trace: List[Dict[str, Any]] = []

        injection_flags = detect_prompt_injection(goal)
        if injection_flags:
            evt = {
                "step": 0,
                "phase": "guardrail_block",
                "reason": injection_flags,
                "status": "blocked",
            }
            trace.append(evt)
            if on_event:
                on_event({"event": "agent_step", **evt})
            return {
                "mode": mode,
                "goal": goal,
                "status": "blocked_by_guardrail",
                "guardrail_flags": injection_flags,
                "steps_used": 0,
                "trace": trace,
                "final_answer": f"Blocked by security guardrail: {injection_flags}",
            }

        if mode == "supervisor_workers":
            return self._run_supervisor_workers(goal, max_steps, allow, trace, on_event)

        # ReAct / Plan-Execute-Verify loop
        plan = self._derive_plan(goal)
        observations: List[str] = []
        steps_used = 0

        for idx, action in enumerate(plan):
            if steps_used >= max_steps:
                break
            steps_used += 1
            tool_name = action["tool"]
            tool_args = action["args"]
            thought = action["thought"]

            if tool_name not in allow:
                obs = {"error": f"Tool '{tool_name}' denied by allowlist"}
            else:
                obs = self._invoke_tool(tool_name, tool_args)

            obs_str = json.dumps(obs, default=str)
            observations.append(f"{tool_name}: {obs_str}")
            step_evt = {
                "step": steps_used,
                "phase": "react_cycle",
                "thought": thought,
                "tool": tool_name,
                "args": tool_args,
                "observation": obs,
            }
            trace.append(step_evt)
            if on_event:
                on_event({"event": "agent_step", **step_evt})

        # Persist distilled episodic memory of the completed goal
        if "kv_memory_write" in allow and steps_used < max_steps:
            steps_used += 1
            mem_obs = self._invoke_tool(
                "kv_memory_write",
                {"key": f"goal:{goal[:48]}", "content": " | ".join(observations[:3])},
            )
            step_evt = {
                "step": steps_used,
                "phase": "memory_consolidation",
                "thought": "Persist execution findings into episodic BM25 memory.",
                "tool": "kv_memory_write",
                "observation": mem_obs,
            }
            trace.append(step_evt)
            if on_event:
                on_event({"event": "agent_step", **step_evt})

        final_answer = self._synthesize_answer(goal, observations)
        return {
            "mode": mode,
            "goal": goal,
            "status": "awaiting_human_approval" if require_human_approval else "completed",
            "guardrail_flags": [],
            "steps_used": steps_used,
            "max_steps": max_steps,
            "trace": trace,
            "final_answer": final_answer,
        }

    def _run_supervisor_workers(
        self,
        goal: str,
        max_steps: int,
        allow: set,
        trace: List[Dict[str, Any]],
        on_event: Optional[Callable[[Dict[str, Any]], None]],
    ) -> Dict[str, Any]:
        workers = [
            ("ArchitectWorker", "validate_blueprint", {"d_model": 64, "n_heads": 4, "n_kv_heads": 2}),
            ("WorkspaceWorker", "list_workspace", {}),
            ("MemoryWorker", "bm25_memory_search", {"query": goal, "top_k": 3}),
        ]
        # Also detect math expressions in goal
        m = re.search(r"([\(0-9][0-9\.\s\+\-\*\/\(\)]{1,40}[0-9\)])", goal)
        if m:
            workers.insert(0, ("MathWorker", "safe_math_eval", {"expr": m.group(1)}))

        observations = []
        steps_used = 0
        for worker_name, tool, args in workers:
            if steps_used >= max_steps:
                break
            steps_used += 1
            obs = self._invoke_tool(tool, args) if tool in allow else {"error": "Tool denied"}
            observations.append(f"{worker_name}({tool}): {json.dumps(obs, default=str)}")
            evt = {
                "step": steps_used,
                "phase": "supervisor_delegation",
                "worker": worker_name,
                "tool": tool,
                "args": args,
                "observation": obs,
            }
            trace.append(evt)
            if on_event:
                on_event({"event": "agent_step", **evt})

        return {
            "mode": "supervisor_workers",
            "goal": goal,
            "status": "completed",
            "guardrail_flags": [],
            "steps_used": steps_used,
            "max_steps": max_steps,
            "trace": trace,
            "final_answer": self._synthesize_answer(goal, observations),
        }

    def _derive_plan(self, goal: str) -> List[Dict[str, Any]]:
        actions: List[Dict[str, Any]] = [
            {
                "thought": "Recall any relevant past runs or facts from BM25 episodic memory.",
                "tool": "bm25_memory_search",
                "args": {"query": goal, "top_k": 3},
            }
        ]
        # Check for arithmetic calculation requests
        math_match = re.search(r"([\(0-9][0-9\.\s\+\-\*\/\(\)]{1,40}[0-9\)])", goal)
        if math_match and any(op in math_match.group(1) for op in "+-*/"):
            actions.append(
                {
                    "thought": f"Evaluate arithmetic expression '{math_match.group(1).strip()}' safely.",
                    "tool": "safe_math_eval",
                    "args": {"expr": math_match.group(1).strip()},
                }
            )
        if any(k in goal.lower() for k in ("model", "workspace", "checkpoint", "dataset", "file", "inspect")):
            actions.append(
                {
                    "thought": "Inspect workspace artifacts (datasets, models, tokenizers).",
                    "tool": "list_workspace",
                    "args": {},
                }
            )
        if any(k in goal.lower() for k in ("blueprint", "architecture", "head", "param", "layer")):
            actions.append(
                {
                    "thought": "Validate model architecture invariants and head divisibility.",
                    "tool": "validate_blueprint",
                    "args": {"d_model": 64, "n_heads": 4, "n_kv_heads": 2},
                }
            )
        return actions

    def _invoke_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if name == "safe_math_eval":
                val = safe_math_eval(str(args.get("expr", "0")))
                return {"result": val}
            if name == "bm25_memory_search":
                hits = self.memory.search(str(args.get("query", "")), top_k=int(args.get("top_k", 3)))
                return {"hits": hits, "count": len(hits)}
            if name == "kv_memory_write":
                rec = self.memory.add(str(args.get("key", "note")), str(args.get("content", "")))
                return {"stored_id": rec["id"], "key": rec["key"]}
            if name == "list_workspace":
                summary = {}
                for sub in ("datasets", "models", "tokenizers", "runs"):
                    p = os.path.join(self.workspace_dir, sub)
                    summary[sub] = sorted(os.listdir(p))[:20] if os.path.isdir(p) else []
                return summary
            if name == "inspect_model_config":
                rel = str(args.get("path", "models"))
                target = safe_workspace_path(self.workspace_dir, rel)
                if os.path.isfile(target):
                    with open(target, "r", encoding="utf-8") as f:
                        return {"config": json.load(f)}
                return {"exists": os.path.exists(target)}
            if name == "validate_blueprint":
                dm = int(args.get("d_model", 64))
                nh = int(args.get("n_heads", 4))
                nkv = int(args.get("n_kv_heads", 2))
                valid = (dm > 0 and nh > 0 and dm % nh == 0 and nkv > 0 and nh % nkv == 0)
                return {"valid": valid, "d_model": dm, "n_heads": nh, "n_kv_heads": nkv, "head_dim": dm // max(nh, 1)}
            return {"error": f"Unknown tool '{name}'"}
        except Exception as exc:
            return {"error": str(exc)}

    def _synthesize_answer(self, goal: str, observations: List[str]) -> str:
        joined = " | ".join(observations)
        return f"Goal '{goal}' completed cleanly. Evidence: {joined}"

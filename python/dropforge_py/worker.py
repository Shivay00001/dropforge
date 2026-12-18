"""JSONL Worker Bridge connecting Rust dropforge-engine to Python NumPy & Orchestration."""

from __future__ import annotations
import json
import os
import sys
from typing import Any, Dict

from .exporters import load_safetensors
from .orchestrator import AgenticRunner, NonAgenticDAGRunner
from .trainer import run_training_job
from .transformer import DropForgeTransformer


def emit(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def handle_command(req: Dict[str, Any]) -> None:
    cmd = req.get("cmd")
    if cmd == "train":
        result = run_training_job(
            job_id=req["job_id"],
            blueprint=req["blueprint"],
            plan=req["plan"],
            train_sequences=req["train_sequences"],
            val_sequences=req.get("val_sequences", []),
            tokenizer_vocab=req["tokenizer_vocab"],
            output_dir=req["output_dir"],
            base_checkpoint_path=req.get("base_checkpoint_path"),
            dpo_pairs=req.get("dpo_pairs"),
            pad_id=int(req.get("pad_id", 0)),
            bos_id=int(req.get("bos_id", 1)),
            eos_id=int(req.get("eos_id", 2)),
            on_event=emit,
        )
        emit({"event": "train_complete", "result": result})

    elif cmd == "infer":
        model_dir = req["model_dir"]
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            bp = json.load(f)
        model = DropForgeTransformer(bp)
        weights = load_safetensors(os.path.join(model_dir, "model.safetensors"))
        model.load_state_dict(weights)
        out_ids = model.generate(
            prompt_ids=req.get("prompt_ids", [1]),
            max_new_tokens=int(req.get("max_new_tokens", 24)),
            temperature=float(req.get("temperature", 0.7)),
            top_k=int(req.get("top_k", 20)),
            eos_id=req.get("eos_id"),
        )
        emit({"event": "infer_complete", "generated_ids": out_ids})

    elif cmd == "orchestrate_dag":
        runner = NonAgenticDAGRunner(req["workspace_dir"])
        res = runner.run(
            pipeline=req["pipeline"],
            initial_input=req.get("initial_input"),
            on_event=emit,
        )
        emit({"event": "dag_complete", "result": res})

    elif cmd == "orchestrate_agent":
        runner = AgenticRunner(req["workspace_dir"])
        res = runner.run(
            goal=req["goal"],
            mode=req.get("mode", "react"),
            max_steps=int(req.get("max_steps", 8)),
            allowed_tools=req.get("allowed_tools"),
            require_human_approval=bool(req.get("require_human_approval", False)),
            on_event=emit,
        )
        emit({"event": "agent_complete", "result": res})

    else:
        raise ValueError(f"Unknown worker cmd: {cmd}")


def main() -> None:
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            req = json.load(f)
    else:
        raw = sys.stdin.read()
        req = json.loads(raw)
    try:
        handle_command(req)
    except Exception as exc:
        emit({"event": "error", "error": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()

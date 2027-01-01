#!/usr/bin/env python3
"""Evaluate any LFM3-1.7B checkpoint (base, SFT, RLVR, or looped-core) on our exact
137 unseen reserved-topic Lua 5.5 tasks (`data/flash-short/val.jsonl`) + 4 custom prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoTokenizer

from trans1.lfm3_looped import load_lfm3_checkpoint
from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch


def format_prompt(task: dict) -> str:
    return f"User: {task['prompt']}\nAssistant:\n"


@torch.no_grad()
def evaluate_tasks(
    model,
    tok,
    tasks: list[dict],
    k: int = 8,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 43,
    verify_workers: int = 8,
    verbose: bool = True,
) -> dict:
    model.eval()
    device = next(model.parameters()).device
    vcfg = VerifyConfig(restricted_lua=True)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tot_compiled = 0
    tot_truncated = 0
    tot_passed = 0
    tot_rollouts = 0
    solved_tasks = 0
    mixed_groups = 0
    per_task = []
    t0 = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        prompt_str = format_prompt(task)
        enc = tok(prompt_str, return_tensors="pt").to(device)
        p_len = enc["input_ids"].shape[1]
        in_ids = enc["input_ids"].expand(k, -1)
        attn_mask = enc["attention_mask"].expand(k, -1)

        out = model.generate(
            input_ids=in_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_ids = out[:, p_len:]
        comps = tok.batch_decode(gen_ids, skip_special_tokens=True)
        hit_max = [int((gen_ids[i] != tok.eos_token_id).sum().item()) >= max_new_tokens for i in range(k)]

        v_items = [(task["language"], comps[i], task["test_code"], hit_max[i]) for i in range(k)]
        v_res = verify_batch(v_items, vcfg, max_workers=verify_workers)

        passes = sum(1 for r in v_res if r.passed)
        compiled = sum(1 for r in v_res if r.compiled)
        truncated = sum(1 for h in hit_max if h)
        tot_passed += passes
        tot_compiled += compiled
        tot_truncated += truncated
        tot_rollouts += k
        if passes > 0:
            solved_tasks += 1
        if 0 < passes < k:
            mixed_groups += 1
        per_task.append({"id": task["id"], "passes": passes, "compiled": compiled, "truncated": truncated})

        if verbose and (idx % 20 == 0 or idx == len(tasks)):
            dt = time.perf_counter() - t0
            print(
                f"[{idx:3d}/{len(tasks)}] compile={100*tot_compiled/tot_rollouts:.1f}% "
                f"trunc={100*tot_truncated/tot_rollouts:.1f}% "
                f"pass@1={100*tot_passed/tot_rollouts:.2f}% "
                f"pass@{k}={100*solved_tasks/idx:.2f}% ({solved_tasks}/{idx}) | {dt:.1f}s",
                flush=True,
            )

    gate_val = float(torch.tanh(model.model.loop_gate).item()) if hasattr(model.model, "loop_gate") else None
    return {
        "tasks": len(tasks),
        "k": k,
        "compiled": round(100.0 * tot_compiled / max(1, tot_rollouts), 2),
        "truncated": round(100.0 * tot_truncated / max(1, tot_rollouts), 2),
        "pass_at_1": round(100.0 * tot_passed / max(1, tot_rollouts), 2),
        "pass_at_k": round(100.0 * solved_tasks / max(1, len(tasks)), 2),
        "solved_tasks": solved_tasks,
        "mixed_groups": mixed_groups,
        "loop_gate_tanh": round(gate_val, 4) if gate_val is not None else None,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "per_task": per_task,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B-Base")
    ap.add_argument("--tokenizer", default="LiquidAI/LFM3-1.7B-Base")
    ap.add_argument("--tasks", default="data/flash-short/val.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    preflight()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    model = load_lfm3_checkpoint(args.model, device="cuda", dtype=torch.bfloat16)
    tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    res = evaluate_tasks(model, tok, tasks, k=args.k, max_new_tokens=args.max_new_tokens, temperature=args.temp, seed=args.seed)
    summary = {k: v for k, v in res.items() if k != "per_task"}
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

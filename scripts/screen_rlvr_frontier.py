#!/usr/bin/env python3
"""Screen an RLVR task bank with incremental KV+conv caching to extract:
  1. Frontier prompts (1 <= passes <= K-1) for zero-waste DAPO RLVR
  2. Self-generated verified passing solutions (for optional STaR / expert iteration)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from rlvr_dapo import format_prompt, sample_rollouts

from trans1.config import ModelConfig
from trans1.model import NanoLM
from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch
from trans1.tokenizer import load_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description="Screen RLVR prompts for mixed-group frontier tasks.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer-path", required=True)
    ap.add_argument("--tasks", default="data/flash-short/rl.jsonl")
    ap.add_argument("--out-frontier", default="data/flash-short/rl_frontier.jsonl")
    ap.add_argument("--out-sft", default="data/flash-short/rl_solved_sft.jsonl")
    ap.add_argument("--out-stats", default="data/flash-short/rl_screen_stats.json")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--verify-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    preflight()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    mcfg = ModelConfig(**ckpt["mcfg"])
    model = NanoLM(mcfg).to(device=device, dtype=torch.bfloat16).eval()
    model.load_state_dict(ckpt["model"])
    enc = load_tokenizer(args.tokenizer_path, ckpt=ckpt)
    del ckpt

    tasks = [json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line.strip()]
    vcfg = VerifyConfig(restricted_lua=True)

    frontier: list[dict] = []
    solved_sft: list[dict] = []
    all_fail = 0
    all_pass = 0
    tot_compiled = 0
    tot_passed = 0
    tot_rollouts = 0
    t0 = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        p_ids = enc.encode(format_prompt(task))
        seq, _mask, lens, hit_max = sample_rollouts(
            model, p_ids, args.group_size, args.max_new_tokens, args.temperature, args.top_p, enc.eot_id, device
        )
        p_len = len(p_ids[-(mcfg.seq_len - args.max_new_tokens) :])
        comps = [enc.decode(seq[i, p_len : p_len + lens[i]].tolist()) for i in range(args.group_size)]
        v_items = [(task["language"], comps[i], task["test_code"], hit_max[i]) for i in range(args.group_size)]
        v_res = verify_batch(v_items, vcfg, max_workers=args.verify_workers)

        passes = sum(1 for r in v_res if r.passed)
        compiled = sum(1 for r in v_res if r.compiled)
        tot_compiled += compiled
        tot_passed += passes
        tot_rollouts += args.group_size

        if passes == 0:
            all_fail += 1
        elif passes == args.group_size:
            all_pass += 1
        else:
            frontier.append(task)

        # Keep up to 2 shortest passing solutions per solved task for clean STaR data
        passing_comps = sorted((comps[i] for i, r in enumerate(v_res) if r.passed), key=len)
        for comp in passing_comps[:2]:
            solved_sft.append(
                {"id": task.get("id"), "messages": [{"role": "user", "content": task["prompt"]}, {"role": "assistant", "content": comp.strip()}]}
            )

        if idx % 50 == 0 or idx == len(tasks):
            dt = time.perf_counter() - t0
            print(
                f"[{idx:3d}/{len(tasks)}] frontier={len(frontier)} all_pass={all_pass} all_fail={all_fail} "
                f"| compile={100*tot_compiled/tot_rollouts:.1f}% pass@1={100*tot_passed/tot_rollouts:.2f}% "
                f"| solved={len(frontier)+all_pass}/{idx} ({100*(len(frontier)+all_pass)/idx:.1f}%) | {dt:.1f}s",
                flush=True,
            )

    Path(args.out_frontier).write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in frontier), encoding="utf-8")
    Path(args.out_sft).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in solved_sft), encoding="utf-8")
    stats = {
        "total_tasks": len(tasks),
        "group_size": args.group_size,
        "temperature": args.temperature,
        "frontier_tasks": len(frontier),
        "all_pass_tasks": all_pass,
        "all_fail_tasks": all_fail,
        "solved_tasks": len(frontier) + all_pass,
        "pass_at_1_pct": round(100.0 * tot_passed / max(1, tot_rollouts), 2),
        "pass_at_k_pct": round(100.0 * (len(frontier) + all_pass) / max(1, len(tasks)), 2),
        "compile_pct": round(100.0 * tot_compiled / max(1, tot_rollouts), 2),
        "saved_sft_examples": len(solved_sft),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(args.out_stats).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

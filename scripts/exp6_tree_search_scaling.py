#!/usr/bin/env python3
"""WAVE 2 - EXP 6: Execution-Guided Tree Search Scaling Law on Bonus 2 Champion.

Measures the exact inference-time scaling curve of our 1.7B 32L Procrustes + Self-Repair
champion (`bonus2_procrustes_self_repair/best_model`) on all 137 unseen Lua 5.5 tasks:
  - Budget 1:  1-shot greedy-ish (temp=0.4)
  - Budget 3:  3-turn linear self-repair (1 -> 1 -> 1)
  - Budget 4:  4-shot parallel (temp=0.7)
  - Budget 8:  4-branch Turn-1 + 4-branch Turn-2 execution-guided repair (4 + 4 tree!)
  - Budget 16: 8-branch Turn-1 + 8-branch Turn-2 execution-guided repair (8 + 8 tree!)

For Turn-2 repair in tree search, if none of the N Turn-1 branches pass, we pick the
best failing branch (preferring one that compiled over a syntax error) + its exact
/usr/bin/lua5.5 stderr and fan out N parallel repair candidates!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bonus2_procrustes_self_repair import make_repair_prompt
from eval_lfm3_lua import format_prompt
from exp1_lfm3_procrustes_loop import attach_bridged_loop
from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch


@torch.no_grad()
def run_tree_search(model, tok, tasks: list[dict], device, n_branches: int = 8, temp: float = 0.7, seed: int = 43) -> dict:
    model.eval()
    vcfg = VerifyConfig(restricted_lua=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Track cumulative solve rates at:
    #   b1 (1st branch T1), b4 (first 4 branches T1), b8 (all 8 branches T1),
    #   t4x2 (4 T1 + 4 T2 repairs = 8 total calls),
    #   t8x2 (8 T1 + 8 T2 repairs = 16 total calls)
    solved_b1 = solved_b4 = solved_b8 = solved_4x2 = solved_8x2 = 0
    t0 = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        p1 = format_prompt(task)
        enc1 = tok(p1, return_tensors="pt").to(device)
        p_len = enc1["input_ids"].shape[1]
        seq1 = model.generate(
            input_ids=enc1["input_ids"].expand(n_branches, -1),
            attention_mask=enc1["attention_mask"].expand(n_branches, -1),
            max_new_tokens=256, do_sample=True, temperature=temp, top_p=0.95,
            use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        )
        c1s = [c.strip() for c in tok.batch_decode(seq1[:, p_len:], skip_special_tokens=True)]
        r1s = verify_batch([("lua", c1s[i], task["test_code"], False) for i in range(n_branches)], vcfg, max_workers=8)

        p_b1 = r1s[0].passed
        p_b4 = any(r.passed for r in r1s[:4])
        p_b8 = any(r.passed for r in r1s)

        solved_b1 += int(p_b1)
        solved_b4 += int(p_b4)
        solved_b8 += int(p_b8)

        # 4x2 tree: if first 4 failed, repair from best compiling failure among first 4
        if p_b4:
            solved_4x2 += 1
        else:
            best_i = next((i for i in range(4) if r1s[i].compiled), 0)
            p2 = make_repair_prompt(p1, c1s[best_i], r1s[best_i].stderr)
            enc2 = tok(p2, return_tensors="pt").to(device)
            p2_len = enc2["input_ids"].shape[1]
            seq2 = model.generate(
                input_ids=enc2["input_ids"].expand(4, -1),
                attention_mask=enc2["attention_mask"].expand(4, -1),
                max_new_tokens=256, do_sample=True, temperature=temp, top_p=0.95,
                use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            c2s = [c.strip() for c in tok.batch_decode(seq2[:, p2_len:], skip_special_tokens=True)]
            r2s = verify_batch([("lua", c2s[i], task["test_code"], False) for i in range(4)], vcfg, max_workers=4)
            if any(r.passed for r in r2s):
                solved_4x2 += 1

        # 8x2 tree: if all 8 failed, repair from best compiling failure among all 8 (with 8 parallel repairs)
        if p_b8:
            solved_8x2 += 1
        else:
            best_i = next((i for i in range(8) if r1s[i].compiled), 0)
            p2 = make_repair_prompt(p1, c1s[best_i], r1s[best_i].stderr)
            enc2 = tok(p2, return_tensors="pt").to(device)
            p2_len = enc2["input_ids"].shape[1]
            seq2 = model.generate(
                input_ids=enc2["input_ids"].expand(8, -1),
                attention_mask=enc2["attention_mask"].expand(8, -1),
                max_new_tokens=256, do_sample=True, temperature=temp, top_p=0.95,
                use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            c2s = [c.strip() for c in tok.batch_decode(seq2[:, p2_len:], skip_special_tokens=True)]
            r2s = verify_batch([("lua", c2s[i], task["test_code"], False) for i in range(8)], vcfg, max_workers=8)
            if any(r.passed for r in r2s):
                solved_8x2 += 1

        if idx % 35 == 0 or idx == len(tasks):
            print(
                f"[Exp6 Tree {idx:3d}/{len(tasks)}] B1={100*solved_b1/idx:5.1f}% | B4={100*solved_b4/idx:5.1f}% "
                f"| B8(flat)={100*solved_b8/idx:5.1f}% | 4x2(tree=8)={100*solved_4x2/idx:5.1f}% "
                f"| 8x2(tree=16)={100*solved_8x2/idx:5.1f}% ({solved_8x2}) | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    n = len(tasks)
    return {
        "tasks": n,
        "budget_1_flat": {"solved": solved_b1, "pct": round(100 * solved_b1 / n, 2)},
        "budget_4_flat": {"solved": solved_b4, "pct": round(100 * solved_b4 / n, 2)},
        "budget_8_flat_pass8": {"solved": solved_b8, "pct": round(100 * solved_b8 / n, 2)},
        "budget_8_tree_4x2": {"solved": solved_4x2, "pct": round(100 * solved_4x2 / n, 2)},
        "budget_16_tree_8x2": {"solved": solved_8x2, "pct": round(100 * solved_8x2 / n, 2)},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    preflight()
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp6_tree_search")
    out_dir.mkdir(parents=True, exist_ok=True)

    b2_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus2_procrustes_self_repair/best_model")
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained(str(b2_dir), dtype=torch.bfloat16).to(device)
    ad = torch.load(b2_dir / "bridge_adapter.pt", map_location=device)
    attach_bridged_loop(model, ad["loop_bridge"]["weight"].to(device), ad["loop_bridge"]["bias"].to(device), 8, 16, init_gate=float(ad["loop_gate"].item()))

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    res = run_tree_search(model, tok, val_tasks, device, n_branches=8, temp=0.7, seed=43)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[EXP6 DONE]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

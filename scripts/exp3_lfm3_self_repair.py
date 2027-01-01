#!/usr/bin/env python3
"""CRAZY EXP 3: 2-Turn Execution-Feedback Self-Repair (`LFM3-SelfRepair`).

Harvests real failing attempts + exact `/usr/bin/lua5.5` errors from Arm A (`rlvr_best`)
on `rl_expanded.jsonl`, pairs each with its verified reference solution ($0 API cost!),
fine-tunes LFM3 to debug its own failing Lua 5.5 code in 1 retry turn, and evaluates
Turn-1 pass@1 vs. Turn-2 Execution-Guided pass@1 on all 137 unseen reserved-topic tasks!
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from eval_lfm3_lua import format_prompt
from train_lfm3_lua import collate_sft
from transformers import AutoModelForCausalLM, AutoTokenizer

from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch, verify_solution


def load_reference_solution(task_id: str) -> str | None:
    idx = int(task_id.split("-")[1])
    for d in (Path("data/flash-short"), Path("data/flash-short-r2"), Path("data/flash-short-r3")):
        p = d / f"{idx:04}.json"
        if p.exists() and p.stat().st_size > 0:
            try:
                content = json.loads(p.read_text())["choices"][0]["message"]["content"]
                sol = json.loads(content)["solution"].strip()
                return f"```lua\n{sol}\n```"
            except Exception:
                continue
    return None


@torch.no_grad()
def eval_two_turn(model, tok, tasks: list[dict], max_new: int = 256, temp: float = 0.4, seed: int = 43) -> dict:
    """Measure greedy-ish 1-shot Turn-1 pass@1 AND 2-turn execution-feedback self-repair pass@1."""
    model.eval()
    device = next(model.parameters()).device
    vcfg = VerifyConfig(restricted_lua=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    t1_pass, t2_pass, t1_comp, t2_comp = 0, 0, 0, 0
    repaired_ids = []
    t0 = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        p1 = format_prompt(task)
        enc1 = tok(p1, return_tensors="pt").to(device)
        out1 = model.generate(
            **enc1, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.95,
            use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        )
        c1 = tok.decode(out1[0, enc1["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        r1 = verify_solution("lua", c1, task["test_code"], vcfg, False)
        if r1.compiled:
            t1_comp += 1
        if r1.passed:
            t1_pass += 1
            t2_pass += 1
            t2_comp += 1
            continue

        # Turn 2: feed back exact Lua 5.5 failure message and ask for fixed implementation
        err_msg = (r1.stderr or "assertion failed").strip()[:260]
        p2 = f"{p1}{c1}\nUser: Your Lua 5.5 code failed the test with:\n{err_msg}\nFix the bug and return only the corrected ```lua code block.\nAssistant:\n"
        enc2 = tok(p2, return_tensors="pt").to(device)
        out2 = model.generate(
            **enc2, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.95,
            use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        )
        c2 = tok.decode(out2[0, enc2["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        r2 = verify_solution("lua", c2, task["test_code"], vcfg, False)
        if r2.compiled:
            t2_comp += 1
        if r2.passed:
            t2_pass += 1
            repaired_ids.append(task["id"])

        if idx % 35 == 0 or idx == len(tasks):
            print(f"[Exp3 2-Turn Eval {idx:3d}/{len(tasks)}] Turn1={100*t1_pass/idx:.1f}% ({t1_pass}) -> Turn2={100*t2_pass/idx:.1f}% ({t2_pass}, +{len(repaired_ids)} repaired) | {time.perf_counter()-t0:.1f}s", flush=True)

    n = len(tasks)
    return {
        "tasks": n,
        "turn1_pass_at_1": round(100.0 * t1_pass / n, 2),
        "turn2_pass_at_1": round(100.0 * t2_pass / n, 2),
        "turn1_solved": t1_pass,
        "turn2_solved": t2_pass,
        "repaired_count": len(repaired_ids),
        "turn1_compile": round(100.0 * t1_comp / n, 2),
        "turn2_compile": round(100.0 * t2_comp / n, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp3_self_repair")
    out_dir.mkdir(parents=True, exist_ok=True)

    armA_dir = "/run/media/tim/New Volume/training-data/runs/lfm3_armA_std/rlvr_best"
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained(armA_dir, dtype=torch.bfloat16).to(device)
    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]

    # 1. Baseline 2-turn eval BEFORE self-repair training
    print("[Exp3] Running BEFORE-training 2-turn baseline on 137 unseen tasks...", flush=True)
    before_ev = eval_two_turn(model, tok, val_tasks, max_new=256, temp=0.4, seed=43)
    print("[Exp3 BEFORE]", json.dumps(before_ev), flush=True)

    # 2. Harvest real failing Arm A attempts + exact Lua 5.5 errors on 600 RL training tasks ($0!)
    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(rl_tasks)
    vcfg = VerifyConfig(restricted_lua=True)
    repair_rows = []
    model.eval()
    t0 = time.perf_counter()
    for idx, task in enumerate(rl_tasks[:650], 1):
        ref = load_reference_solution(task["id"])
        if not ref:
            continue
        p1 = format_prompt(task)
        enc = tok(p1, return_tensors="pt").to(device)
        with torch.no_grad():
            seq = model.generate(
                input_ids=enc["input_ids"].expand(2, -1),
                attention_mask=enc["attention_mask"].expand(2, -1),
                max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.95,
                use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
        comps = tok.batch_decode(seq[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        res = verify_batch([(task["language"], comps[i], task["test_code"], False) for i in range(2)], vcfg, max_workers=2)
        for i, r in enumerate(res):
            if not r.passed:
                err_msg = (r.stderr or "assertion failed").strip()[:260]
                p2 = f"{p1}{comps[i].strip()}\nUser: Your Lua 5.5 code failed the test with:\n{err_msg}\nFix the bug and return only the corrected ```lua code block.\nAssistant:\n"
                p_ids = tok.encode(p2, add_special_tokens=True)
                a_ids = tok.encode(ref, add_special_tokens=False) + [tok.eos_token_id]
                if len(p_ids) + len(a_ids) <= 960:
                    repair_rows.append(( (p_ids + a_ids)[:-1], [-100] * (len(p_ids) - 1) + a_ids ))
                break
        # Also mix 1-turn clean examples so Turn-1 never degrades!
        p1_ids = tok.encode(p1, add_special_tokens=True)
        a1_ids = tok.encode(ref, add_special_tokens=False) + [tok.eos_token_id]
        if len(p1_ids) + len(a1_ids) <= 768 and idx % 2 == 0:
            repair_rows.append(( (p1_ids + a1_ids)[:-1], [-100] * (len(p1_ids) - 1) + a1_ids ))
        if idx % 150 == 0:
            print(f"[Exp3 Harvest {idx}/650] collected {len(repair_rows)} repair+clean rows | {time.perf_counter()-t0:.1f}s", flush=True)

    print(f"[Exp3] Total repair+clean SFT rows: {len(repair_rows)}", flush=True)

    # 3. Fine-tune LFM3 on self-repair (2 epochs, gentle lr=1.5e-5)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, betas=(0.9, 0.95), weight_decay=0.01)
    mb, accum = 2, 4
    eff_bs = mb * accum
    steps_per_ep = len(repair_rows) // eff_bs
    total_steps = steps_per_ep * 2
    gstep = 0
    for ep in range(1, 3):
        rng.shuffle(repair_rows)
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_steps)
            opt.param_groups[0]["lr"] = 1.5e-5 * min(1.0, gstep / 15.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.zero_grad(set_to_none=True)
            for mi in range(accum):
                x, y = collate_sft(repair_rows[s * eff_bs + mi * mb : s * eff_bs + (mi + 1) * mb], tok.eos_token_id, device)
                out = model(input_ids=x, use_cache=False)
                loss = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), y.view(-1), ignore_index=-100)
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print(f"[Exp3 SFT] finished ep {ep}/2", flush=True)

    del opt
    torch.cuda.empty_cache()

    # 4. Evaluate AFTER self-repair training on all 137 unseen tasks!
    after_ev = eval_two_turn(model, tok, val_tasks, max_new=256, temp=0.4, seed=43)
    print("[Exp3 AFTER]", json.dumps(after_ev), flush=True)
    if after_ev["turn2_pass_at_1"] > before_ev["turn2_pass_at_1"]:
        model.save_pretrained(out_dir / "best_model")

    summary = {"exp": "exp3_self_repair", "harvested_rows": len(repair_rows), "before": before_ev, "after": after_ev}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[EXP3 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

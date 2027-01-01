#!/usr/bin/env python3
"""Bonus 2: Grand Synthesis — 32L Procrustes-Bridged Looped LFM3 + 3-Turn Execution-Feedback Self-Repair.

Combines the two biggest breakthroughs of the overnight run:
  1. Exp 1's 32L Procrustes-Bridged Looped LFM3 (50.91% pass@1, 78.83% pass@8)
  2. Exp 3's Execution-Feedback Self-Repair (+9.48 pp 1-turn repair lift)

Scaled up:
  - Harvests real failing attempts + exact /usr/bin/lua5.5 errors from 1,200 RL tasks ($0 API)
  - Trains 2-epoch Self-Repair SFT on the 32L Procrustes-Bridged model (keeping bridge + gate live!)
  - Evaluates Turn-1 -> Turn-2 -> Turn-3 execution-guided self-repair on all 137 unseen tasks,
    PLUS single-turn K=8 pass@1/pass@8 check to verify no regression on single-shot diversity.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_lfm3_lua import evaluate_tasks, format_prompt
from exp1_lfm3_procrustes_loop import attach_bridged_loop
from exp3_lfm3_self_repair import load_reference_solution
from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_solution


def make_repair_prompt(p1: str, code: str, err: str) -> str:
    err_msg = (err or "assertion failed").strip()[:260]
    return f"{p1}{code}\nUser: Your Lua 5.5 code failed the test with:\n{err_msg}\nFix the bug and return only the corrected ```lua code block.\nAssistant:\n"


@torch.no_grad()
def eval_three_turn(model, tok, tasks: list[dict], device, temp: float = 0.4, seed: int = 43) -> dict:
    model.eval()
    vcfg = VerifyConfig(restricted_lua=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    t1_pass = t2_pass = t3_pass = 0
    t1_comp = t2_comp = t3_comp = 0
    t0 = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        p1 = format_prompt(task)
        enc1 = tok(p1, return_tensors="pt").to(device)
        out1 = model.generate(
            **enc1, max_new_tokens=256, do_sample=True, temperature=temp, top_p=0.95,
            use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        )
        c1 = tok.decode(out1[0, enc1["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        r1 = verify_solution("lua", c1, task["test_code"], vcfg, False)
        t1_comp += int(r1.compiled)
        if r1.passed:
            t1_pass += 1
            t2_pass += 1
            t3_pass += 1
            t2_comp += 1
            t3_comp += 1
        else:
            p2 = make_repair_prompt(p1, c1, r1.stderr)
            enc2 = tok(p2, return_tensors="pt").to(device)
            out2 = model.generate(
                **enc2, max_new_tokens=256, do_sample=True, temperature=temp, top_p=0.95,
                use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            c2 = tok.decode(out2[0, enc2["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            r2 = verify_solution("lua", c2, task["test_code"], vcfg, False)
            t2_comp += int(r2.compiled)
            if r2.passed:
                t2_pass += 1
                t3_pass += 1
                t3_comp += 1
            else:
                p3 = make_repair_prompt(p1, c2, r2.stderr)
                enc3 = tok(p3, return_tensors="pt").to(device)
                out3 = model.generate(
                    **enc3, max_new_tokens=256, do_sample=True, temperature=0.55, top_p=0.95,
                    use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                )
                c3 = tok.decode(out3[0, enc3["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                r3 = verify_solution("lua", c3, task["test_code"], vcfg, False)
                t3_comp += int(r3.compiled)
                if r3.passed:
                    t3_pass += 1

        if idx % 35 == 0 or idx == len(tasks):
            print(
                f"[Bonus2 3-Turn {idx:3d}/{len(tasks)}] T1={100*t1_pass/idx:5.1f}% ({t1_pass}) "
                f"-> T2={100*t2_pass/idx:5.1f}% ({t2_pass}) -> T3={100*t3_pass/idx:5.1f}% ({t3_pass}) | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    n = len(tasks)
    return {
        "tasks": n,
        "turn1_pass_at_1": round(100 * t1_pass / n, 2),
        "turn2_pass_at_1": round(100 * t2_pass / n, 2),
        "turn3_pass_at_1": round(100 * t3_pass / n, 2),
        "turn1_solved": t1_pass,
        "turn2_solved": t2_pass,
        "turn3_solved": t3_pass,
        "repaired_t2": t2_pass - t1_pass,
        "repaired_t3": t3_pass - t2_pass,
        "turn1_compile": round(100 * t1_comp / n, 2),
        "turn2_compile": round(100 * t2_comp / n, 2),
        "turn3_compile": round(100 * t3_comp / n, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    preflight()
    device = torch.device("cuda")
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus2_procrustes_self_repair")
    out_dir.mkdir(parents=True, exist_ok=True)

    exp1_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp1_procrustes_loop/best_model")
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained(str(exp1_dir), dtype=torch.bfloat16).to(device)
    adapter = torch.load(exp1_dir / "bridge_adapter.pt", map_location=device)
    W_trained = adapter["loop_bridge"]["weight"].to(device)
    b_trained = adapter["loop_bridge"]["bias"].to(device)
    raw_gate = float(adapter["loop_gate"].item())
    attach_bridged_loop(model, W_trained, b_trained, 8, 16, init_gate=raw_gate)

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    print(f"[Bonus2] Loaded Exp1 32L Procrustes model (tanh(gate)={torch.tanh(model.model.loop_gate).item():.4f}). Running BEFORE 3-turn eval...", flush=True)
    before = eval_three_turn(model, tok, val_tasks, device)
    print("[Bonus2 BEFORE]", json.dumps(before), flush=True)

    # Harvest failing attempts from 1,200 RL tasks
    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(rl_tasks)
    vcfg = VerifyConfig(restricted_lua=True)
    harvest_rows = []
    t0 = time.perf_counter()
    model.eval()
    for i, task in enumerate(rl_tasks[:1200], 1):
        ref = load_reference_solution(task["id"])
        if not ref:
            continue
        p1 = format_prompt(task)
        enc = tok(p1, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=256, do_sample=True, temperature=0.75, top_p=0.95,
                use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
        code = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        res = verify_solution("lua", code, task["test_code"], vcfg, False)
        if not res.passed:
            harvest_rows.append((make_repair_prompt(p1, code, res.stderr), ref))
            if len(harvest_rows) % 2 == 0:
                harvest_rows.append((p1, ref))
        if i % 200 == 0:
            print(f"[Bonus2 Harvest {i}/1200] collected {len(harvest_rows)} rows | {time.perf_counter()-t0:.1f}s", flush=True)

    print(f"[Bonus2] Total repair+clean SFT rows: {len(harvest_rows)}", flush=True)
    encoded = []
    for p, target in harvest_rows:
        p_ids = tok.encode(p, add_special_tokens=True)
        c_ids = tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
        ids = (p_ids + c_ids)[:768]
        p_len = min(len(p_ids), len(ids))
        if len(ids) > p_len:
            encoded.append((ids, p_len))

    model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-6, betas=(0.9, 0.95), weight_decay=0.01)
    for ep in range(1, 3):
        rng.shuffle(encoded)
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, i in enumerate(range(0, len(encoded), 4), 1):
            batch = encoded[i : i + 4]
            ml = max(len(r[0]) for r in batch)
            x = torch.full((len(batch), ml), tok.eos_token_id, dtype=torch.long, device=device)
            y = torch.full((len(batch), ml), -100, dtype=torch.long, device=device)
            for b, (ids, pl) in enumerate(batch):
                x[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                y[b, pl : len(ids)] = torch.tensor(ids[pl:], dtype=torch.long, device=device)
            logits = model(input_ids=x, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=-100) / 4
            loss.backward()
            if step % 4 == 0 or i + 4 >= len(encoded):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"[Bonus2 SFT] ep {ep}/2 | tanh(gate)={torch.tanh(model.model.loop_gate).item():.4f}", flush=True)

    after_3t = eval_three_turn(model, tok, val_tasks, device)
    print("[Bonus2 AFTER 3-TURN]", json.dumps(after_3t), flush=True)

    after_k8 = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
    print("[Bonus2 AFTER K=8]", json.dumps({k: v for k, v in after_k8.items() if k != "per_task"}), flush=True)

    model.save_pretrained(out_dir / "best_model")
    torch.save({"loop_gate": model.model.loop_gate.detach().cpu(), "loop_bridge": model.model.loop_bridge.state_dict()}, out_dir / "best_model" / "bridge_adapter.pt")
    summary = {
        "exp": "bonus2_procrustes_32L_self_repair",
        "harvested_rows": len(harvest_rows),
        "final_tanh_gate": round(torch.tanh(model.model.loop_gate).item(), 4),
        "before_3turn": before,
        "after_3turn": after_3t,
        "after_single_turn_k8": {k: v for k, v in after_k8.items() if k != "per_task"},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[BONUS 2 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

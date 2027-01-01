#!/usr/bin/env python3
"""Bonus 4: Round-2 Ultra-Gentle Frontier DAPO RLVR on the Bonus 2 Champion.

Starts from `bonus2_procrustes_32L_self_repair/best_model` (already at 54.38% pass@1,
79.56% pass@8 = 109/137, and 67.15% 3-turn self-repair!) and runs 60 steps of
ultra-gentle DAPO RLVR (lr=6e-7 on backbone, 1e-5 on bridge+gate) to test whether
RLVR on top of on-policy Self-Repair SFT pushes a 1.7B Procrustes-Looped model
past 80%+ pass@8 (110+/137) and 70%+ 3-turn accuracy!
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

from bonus2_procrustes_self_repair import eval_three_turn
from eval_lfm3_lua import evaluate_tasks, format_prompt
from exp1_lfm3_procrustes_loop import attach_bridged_loop
from train_lfm3_lua import compute_token_logprobs_and_entropy, preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(1337)
    rng = random.Random(1337)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus4_r2_rlvr_champion")
    out_dir.mkdir(parents=True, exist_ok=True)

    b2_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus2_procrustes_self_repair/best_model")
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained(str(b2_dir), dtype=torch.bfloat16).to(device)
    adapter = torch.load(b2_dir / "bridge_adapter.pt", map_location=device)
    attach_bridged_loop(
        model,
        adapter["loop_bridge"]["weight"].to(device),
        adapter["loop_bridge"]["bias"].to(device),
        8,
        16,
        init_gate=float(adapter["loop_gate"].item()),
    )

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    vcfg = VerifyConfig(restricted_lua=True)

    bridge_names = {"model.loop_bridge.weight", "model.loop_bridge.bias", "model.loop_gate"}
    model.gradient_checkpointing_enable()
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    rl_opt = torch.optim.AdamW([{"params": base_p, "lr": 6e-7}, {"params": br_p, "lr": 1e-5}], betas=(0.9, 0.95), weight_decay=0.01)

    best_p1 = 54.38
    best_k8 = None
    best_step = 0
    evals = {}

    for step in range(1, 61):
        t0 = time.perf_counter()
        groups, attempted, all_passes = [], 0, []
        model.eval()
        while len(groups) < 4 and attempted < 32:
            task = rng.choice(rl_tasks)
            attempted += 1
            enc = tok(format_prompt(task), return_tensors="pt").to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                seq = model.generate(
                    input_ids=enc["input_ids"].expand(8, -1),
                    attention_mask=enc["attention_mask"].expand(8, -1),
                    max_new_tokens=256, do_sample=True, temperature=0.75, top_p=0.95,
                    use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                )
            gen_ids = seq[:, p_len:]
            comps = tok.batch_decode(gen_ids, skip_special_tokens=True)
            comp_lens, hit_max = [], []
            for i in range(8):
                row = gen_ids[i].tolist()
                if tok.eos_token_id in row:
                    comp_lens.append(row.index(tok.eos_token_id) + 1)
                    hit_max.append(False)
                else:
                    comp_lens.append(len(row))
                    hit_max.append(len(row) >= 256)
            v_res = verify_batch([(task["language"], comps[i], task["test_code"], hit_max[i]) for i in range(8)], vcfg, max_workers=8)
            rewards = torch.tensor([1.0 if r.passed else 0.0 for r in v_res], dtype=torch.float32, device=device)
            all_passes.extend(int(r.passed) for r in v_res)
            if rewards.min().item() == rewards.max().item():
                continue
            mask = torch.zeros_like(seq, dtype=torch.bool)
            for i in range(8):
                mask[i, p_len : p_len + comp_lens[i]] = True
            adv = rewards - rewards.mean()
            with torch.no_grad():
                old_lp = torch.cat([compute_token_logprobs_and_entropy(model, seq[j : j + 2], mask[j : j + 2])[0] for j in range(0, 8, 2)], dim=0)
            groups.append((seq, mask, old_lp.detach(), adv))
        if not groups:
            break
        model.train()
        rl_opt.zero_grad(set_to_none=True)
        total_toks = sum(int(g[1][:, 1:].sum().item()) for g in groups)
        for seq, mask, old_lp, adv in groups:
            for j in range(0, 8, 2):
                new_lp, _ = compute_token_logprobs_and_entropy(model, seq[j : j + 2], mask[j : j + 2])
                m = mask[j : j + 2, 1:]
                ratio = torch.exp((new_lp - old_lp[j : j + 2]).clamp(-10.0, 10.0))
                pg = torch.minimum(ratio * adv[j : j + 2].unsqueeze(1), torch.clamp(ratio, 0.80, 1.28) * adv[j : j + 2].unsqueeze(1))
                (-(pg * m).sum() / max(1, total_toks)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rl_opt.step()

        if step % 10 == 0 or step == 60:
            print(
                f"[Bonus4 RLVR] step {step:2d}/60 | p1={100*sum(all_passes)/max(1,len(all_passes)):5.1f}% "
                f"| tanh(gate)={torch.tanh(model.model.loop_gate).item():.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        if step in (30, 60):
            ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
            ev_clean = {k: v for k, v in ev.items() if k != "per_task"}
            evals[f"step_{step}"] = ev_clean
            print(f"[Bonus4 EVAL step {step}]", json.dumps(ev_clean), flush=True)
            if ev["pass_at_1"] > best_p1:
                best_p1 = ev["pass_at_1"]
                best_k8 = ev_clean
                best_step = step
                model.save_pretrained(out_dir / "best_model")
                torch.save({"loop_gate": model.model.loop_gate.detach().cpu(), "loop_bridge": model.model.loop_bridge.state_dict()}, out_dir / "best_model" / "bridge_adapter.pt")

    # Reload best_model (or current if no beat) and run 3-turn self-repair eval
    if (out_dir / "best_model").exists():
        model = AutoModelForCausalLM.from_pretrained(str(out_dir / "best_model"), dtype=torch.bfloat16).to(device)
        ad = torch.load(out_dir / "best_model" / "bridge_adapter.pt", map_location=device)
        attach_bridged_loop(model, ad["loop_bridge"]["weight"].to(device), ad["loop_bridge"]["bias"].to(device), 8, 16, init_gate=float(ad["loop_gate"].item()))
    after_3t = eval_three_turn(model, tok, val_tasks, device)
    print("[Bonus4 AFTER 3-TURN]", json.dumps(after_3t), flush=True)

    summary = {
        "exp": "bonus4_r2_rlvr_on_bonus2",
        "best_step": best_step,
        "evals": evals,
        "best_k8": best_k8,
        "after_3turn": after_3t,
        "final_tanh_gate": round(torch.tanh(model.model.loop_gate).item(), 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[BONUS 4 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

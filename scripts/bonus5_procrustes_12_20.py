#!/usr/bin/env python3
"""Bonus 5: Single Procrustes-Bridged 32L Loop on the #1 Heatmap Block `[12, 20)`.

Tests the direct prediction from Bonus 1A's zero-shot heatmap:
  - Exp 1 used `[8, 16)`  -> zero-shot delta = -0.0023 -> trained 50.91% pass@1 / 78.83% pass@8
  - `[12, 20)` was #1 overall -> zero-shot delta = -0.0053 (2.3x larger zero-shot gain!)

Runs the exact same 3-epoch Lua SFT + 60-step gentle DAPO RLVR (lr=1e-6) pipeline
on `[12, 20)` so we get a clean apples-to-apples test of whether zero-shot Procrustes
loopability predicts downstream RLVR performance!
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
from exp1_lfm3_procrustes_loop import attach_bridged_loop, fit_procrustes_ridge_bridge
from train_lfm3_lua import (
    build_sft_rows,
    collate_sft,
    compute_token_logprobs_and_entropy,
    eval_sft_loss,
    preflight,
)
from trans1.rlvr_verifier import VerifyConfig, verify_batch


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus5_procrustes_12_20")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B-Base", dtype=torch.bfloat16).to(device)
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    base_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    W, b, bridge_stats = fit_procrustes_ridge_bridge(model, sft_train, tok.eos_token_id, device, 12, 20, ridge=1e-2)

    d = model.config.hidden_size
    attach_bridged_loop(model, torch.eye(d, device=device), torch.zeros(d, device=device), 12, 20, init_gate=0.25)
    naive_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)

    attach_bridged_loop(model, W, b, 12, 20, init_gate=0.25)
    bridged_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    print(f"[Bonus5 Step-0 [12,20)] Base 24L={base_vloss:.4f} | Naive(g=0.25)={naive_vloss:.4f} | Procrustes(g=0.25)={bridged_vloss:.4f}", flush=True)

    model.gradient_checkpointing_enable()
    bridge_names = {"model.loop_bridge.weight", "model.loop_bridge.bias", "model.loop_gate"}
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    opt = torch.optim.AdamW([{"params": base_p, "lr": 1.5e-5}, {"params": br_p, "lr": 1e-4}], betas=(0.9, 0.95), weight_decay=0.01)

    best_vloss = 1e9
    best_sd = None
    for ep in range(1, 4):
        rng.shuffle(sft_train)
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, i in enumerate(range(0, len(sft_train), 4), 1):
            x, y = collate_sft(sft_train[i : i + 4], tok.eos_token_id, device)
            logits = model(input_ids=x, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100) / 4
            loss.backward()
            if step % 4 == 0 or i + 4 >= len(sft_train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        vl = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
        gval = torch.tanh(model.model.loop_gate).item()
        print(f"[Bonus5 SFT] ep {ep}/3 val_loss={vl:.4f} | tanh(gate)={gval:.4f}", flush=True)
        if vl < best_vloss:
            best_vloss = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    del best_sd, opt
    torch.cuda.empty_cache()

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    sft_eval = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
    print("[Bonus5 AFTER SFT]", json.dumps({k: v for k, v in sft_eval.items() if k != "per_task"}), flush=True)

    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    vcfg = VerifyConfig(restricted_lua=True)
    model.gradient_checkpointing_enable()
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    rl_opt = torch.optim.AdamW([{"params": base_p, "lr": 1e-6}, {"params": br_p, "lr": 2e-5}], betas=(0.9, 0.95), weight_decay=0.01)

    best_p1 = sft_eval["pass_at_1"]
    rlvr_eval = sft_eval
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
            print(f"[Bonus5 RLVR] step {step:2d}/60 | p1={100*sum(all_passes)/max(1,len(all_passes)):5.1f}% | tanh(gate)={torch.tanh(model.model.loop_gate).item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
        if step in (30, 60):
            ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
            print(f"[Bonus5 EVAL step {step}]", json.dumps({k: v for k, v in ev.items() if k != "per_task"}), flush=True)
            if ev["pass_at_1"] > best_p1:
                best_p1 = ev["pass_at_1"]
                rlvr_eval = ev
                model.save_pretrained(out_dir / "best_model")
                torch.save({"loop_gate": model.model.loop_gate.detach().cpu(), "loop_bridge": model.model.loop_bridge.state_dict()}, out_dir / "best_model" / "bridge_adapter.pt")

    summary = {
        "exp": "bonus5_procrustes_12_20_32L",
        "bridge_fit": bridge_stats,
        "step0_vloss": {"base_24L": round(base_vloss, 4), "naive_loop_g025": round(naive_vloss, 4), "procrustes_loop_g025": round(bridged_vloss, 4)},
        "after_sft": {k: v for k, v in sft_eval.items() if k != "per_task"},
        "best_rlvr": {k: v for k, v in rlvr_eval.items() if k != "per_task"},
        "final_tanh_gate": round(torch.tanh(model.model.loop_gate).item(), 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[BONUS 5 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

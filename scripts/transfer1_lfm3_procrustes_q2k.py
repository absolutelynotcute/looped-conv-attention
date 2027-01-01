#!/usr/bin/env python3
"""TRANSFER 1: Cross-Machine Grand Mashup — LFM3-1.7B + 32L Procrustes Loop + `q2k_half_lowfreq_post`.

Combines:
  - RTX 3090 Discovery: Closed-Form Procrustes-Bridged 32L Recurrence `[8,16)` (Exp 1: 50.91% / 78.83%)
  - RTX 3060 Ti Discovery (`black`): `q2k_half_lowfreq_post` 0-matmul single-layer induction heads
    (44 scalar floats across LFM3's 11 attention layers, zero-init `alpha=0.0`, weight_decay=0.0!)

Exact apples-to-apples pipeline as Exp 1 (3-epoch Lua SFT + 60-step gentle DAPO RLVR) on all
137 unseen reserved-topic Lua 5.5 tasks (K=8, temp=0.7, seed=43). Tracks whether `q2k_alpha`
wakes up on a 22T-token pretrained 1.7B model and beats Exp 1's 50.91% / 78.83%!
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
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
from trans1.q2k_retrofit import retrofit_q2k_lfm3
from trans1.rlvr_verifier import VerifyConfig, verify_batch


def alpha_stats(params: list[torch.nn.Parameter]) -> dict:
    vals = torch.cat([p.detach().float().view(-1) for p in params])
    return {
        "count": int(vals.numel()),
        "mean": round(vals.mean().item(), 4),
        "abs_mean": round(vals.abs().mean().item(), 4),
        "max_abs": round(vals.abs().max().item(), 4),
    }


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/transfer1_lfm3_procrustes_q2k")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B-Base", dtype=torch.bfloat16).to(device)
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    # 1. Fit closed-form Procrustes bridge on [8,16) & attach 32L loop
    W, b, bridge_stats = fit_procrustes_ridge_bridge(model, sft_train, tok.eos_token_id, device, 8, 16, ridge=1e-2)
    attach_bridged_loop(model, W, b, 8, 16, init_gate=0.25)

    # 2. Bolt zero-init `q2k_half_lowfreq_post` onto all 11 Attention layers (exact identity at step 0!)
    vl_before_q2k = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    q2k_params = retrofit_q2k_lfm3(model, init_alpha=0.0)
    vl_after_q2k = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    print(f"[Transfer1 Init] Procrustes 32L vloss={vl_before_q2k:.4f} | +Q2K(alpha=0) vloss={vl_after_q2k:.4f} | q2k_scalars={sum(p.numel() for p in q2k_params)}", flush=True)

    # 3. 3-epoch Lua SFT (exact Exp 1 schedule + dedicated weight_decay=0.0 group for q2k_alpha!)
    model.gradient_checkpointing_enable()
    bridge_names = {"model.loop_gate", "model.loop_bridge.weight", "model.loop_bridge.bias"}
    q2k_ids = {id(p) for p in q2k_params}
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names and id(p) not in q2k_ids]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    opt = torch.optim.AdamW(
        [
            {"params": base_p, "lr": 2e-5, "weight_decay": 0.01},
            {"params": br_p, "lr": 5e-4, "weight_decay": 0.01},
            {"params": q2k_params, "lr": 5e-3, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    mb, accum = 2, 4
    eff_bs = mb * accum
    steps_per_ep = len(sft_train) // eff_bs
    total_steps = steps_per_ep * 3
    best_vloss = float("inf")
    best_sd = None
    gstep = 0
    for ep in range(1, 4):
        rng.shuffle(sft_train)
        model.train()
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_steps)
            mult = min(1.0, gstep / 15.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.param_groups[0]["lr"] = 2e-5 * mult
            opt.param_groups[1]["lr"] = 5e-4 * mult
            opt.param_groups[2]["lr"] = 5e-3 * mult
            opt.zero_grad(set_to_none=True)
            for mi in range(accum):
                x, y = collate_sft(sft_train[s * eff_bs + mi * mb : s * eff_bs + (mi + 1) * mb], tok.eos_token_id, device)
                out = model(input_ids=x, use_cache=False)
                loss = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), y.view(-1), ignore_index=-100)
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vl = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
        gval = torch.tanh(model.model.loop_gate).item()
        ast = alpha_stats(q2k_params)
        print(f"[Transfer1 SFT] ep {ep}/3 val_loss={vl:.4f} | tanh(gate)={gval:.4f} | q2k_alpha={ast}", flush=True)
        if vl < best_vloss:
            best_vloss = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    del best_sd, opt
    torch.cuda.empty_cache()

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    sft_eval = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
    print("[Transfer1 AFTER SFT]", json.dumps({k: v for k, v in sft_eval.items() if k != "per_task"}), flush=True)

    # 4. 60-step gentle DAPO RLVR (exact Exp 1 hyperparams)
    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    vcfg = VerifyConfig(restricted_lua=True)
    model.gradient_checkpointing_enable()
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names and id(p) not in q2k_ids]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    rl_opt = torch.optim.AdamW(
        [
            {"params": base_p, "lr": 1e-6, "weight_decay": 0.01},
            {"params": br_p, "lr": 2e-5, "weight_decay": 0.01},
            {"params": q2k_params, "lr": 5e-4, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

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
            print(
                f"[Transfer1 RLVR] step {step:2d}/60 | p1={100*sum(all_passes)/max(1,len(all_passes)):5.1f}% "
                f"| gate={torch.tanh(model.model.loop_gate).item():.4f} | q2k={alpha_stats(q2k_params)} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        if step in (30, 60):
            ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
            print(f"[Transfer1 EVAL step {step}]", json.dumps({k: v for k, v in ev.items() if k != "per_task"}), flush=True)
            if ev["pass_at_1"] > best_p1:
                best_p1 = ev["pass_at_1"]
                rlvr_eval = ev
                model.save_pretrained(out_dir / "best_model")
                torch.save(
                    {
                        "loop_gate": model.model.loop_gate.detach().cpu(),
                        "loop_bridge": model.model.loop_bridge.state_dict(),
                        "q2k_alphas": [p.detach().cpu() for p in q2k_params],
                    },
                    out_dir / "best_model" / "procrustes_q2k_adapter.pt",
                )

    summary = {
        "exp": "transfer1_lfm3_procrustes_32L_plus_q2k",
        "bridge_fit": bridge_stats,
        "best_sft_vloss": round(best_vloss, 4),
        "after_sft": {k: v for k, v in sft_eval.items() if k != "per_task"},
        "best_rlvr": {k: v for k, v in rlvr_eval.items() if k != "per_task"},
        "final_tanh_gate": round(torch.tanh(model.model.loop_gate).item(), 4),
        "final_q2k_alpha_stats": alpha_stats(q2k_params),
        "final_q2k_per_layer": [[round(float(x), 4) for x in p.detach().view(-1).tolist()] for p in q2k_params],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[TRANSFER 1 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

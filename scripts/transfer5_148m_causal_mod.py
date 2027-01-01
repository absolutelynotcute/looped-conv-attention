#!/usr/bin/env python3
"""TRANSFER 5: 148M Pure Transformer Equal-Wall-Clock Test of `black`'s Causal Surprise-MoD.

Runs 3 arms at STRICT EQUAL GPU WALL-CLOCK (600s = 10 min each, ~30 min total) on
`small` 12L Pure Transformer (d=768, 12 heads, 148.07M params, unseen ClimbMix):
  1. dense_base_148m        : Dense 100% MLP baseline (eager, fair comparison)
  2. mid_causal_mod50_148m  : Middle-only Causal Surprise-MoD (layers 1..10 skip ~50% MLPs;
                              layers 0 and 11 stay 100% dense to protect Needle retrieval!)
  3. mid_causal_mod50_q2k   : Middle-only Causal Surprise-MoD + `q2k_half_lowfreq_post`

Verifies bitwise 0.0 causality pre- and post-training, real tok/s speedup at 148M scale,
val_loss at equal wall-clock, MQAR-8/16/32, and Needle-64/256.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from exp_causal_surprise_mod import CausalSurpriseMoDBlock
from overnight_p7_fix_needle import SurgicalQ2KAttention
from transfer3_300m_q2k_scaleup import eval_small
from trans1.config import get_model_config
from trans1.data import PackedShardLoader
from trans1.mixers import CausalSelfAttention
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier
from validate_causal_mod_50m import verify_causal_fp32


def run_arm(name: str, keep_ratio: float | None, use_q2k: bool, seconds: float, device: torch.device, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "small", mixer="attention", n_layer=12, n_loops=1, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 8, 8  # 65,536 tokens/step
    train_loader = PackedShardLoader("data/climbmix", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix", "val", bs, cfg.seq_len, seed=seed + 1)

    raw = NanoLM(cfg).to(device)
    if use_q2k:
        for blk in raw.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = SurgicalQ2KAttention(blk.mixer, "q2k_half_lowfreq_post").to(device)
    if keep_ratio is not None:
        # Keep layer 0 and layer 11 100% dense to protect long-range Needle retrieval!
        for i in range(1, len(raw.blocks) - 1):
            raw.blocks[i] = CausalSurpriseMoDBlock(raw.blocks[i], keep_ratio=keep_ratio).to(device)

    cd0 = verify_causal_fp32(raw, device)
    assert cd0 < 1e-4, f"PRE-TRAIN CAUSAL LEAK in {name}: {cd0}"

    optimizers = build_optimizers(
        raw, muon_lr=0.025, muon_momentum=0.85, emb_lr=0.015, head_lr=0.006, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    tok_per_step = bs * ga * cfg.seq_len

    # Warmup
    raw.train()
    for _ in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        x, y = train_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = raw(x, y)
        loss.backward()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_loader.rng = np.random.default_rng(seed)

    # Estimate step count for clean WSD schedule
    t_est = time.perf_counter()
    for _ in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for _ in range(ga):
            x, y = train_loader.next_batch(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = raw(x, y)
            (loss / ga).backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        for opt in optimizers:
            opt.step()
    torch.cuda.synchronize()
    sec_per_step = (time.perf_counter() - t_est) / 2.0
    est_steps = max(20, int(seconds / max(sec_per_step, 1e-3)))

    # Reset cleanly and run timed wall-clock training
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    train_loader.rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    step = 0
    while (time.perf_counter() - t0) < seconds:
        step += 1
        s_idx = min(step - 1, est_steps - 1)
        lr_mult = wsd_lr_multiplier(s_idx, est_steps, int(0.05 * est_steps), int(0.20 * est_steps), 0.05)
        mom = muon_momentum_schedule(s_idx, 0.85, 0.90, int(0.15 * est_steps))
        for opt, blrs in zip(optimizers, base_lrs):
            for g, blr in zip(opt.param_groups, blrs):
                g["lr"] = blr * lr_mult
            if isinstance(opt, Muon):
                for g in opt.param_groups:
                    g["momentum"] = mom
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for _ in range(ga):
            x, y = train_loader.next_batch(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = raw(x, y)
            (loss / ga).backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    cd1 = verify_causal_fp32(raw, device)
    assert cd1 < 1e-4, f"POST-TRAIN CAUSAL LEAK in {name}: {cd1}"

    # Reset active-frac counters before eval
    for blk in raw.blocks:
        if isinstance(blk, CausalSurpriseMoDBlock):
            blk.active_frac_sum = 0.0
            blk.active_frac_cnt = 0

    m = eval_small(raw, val_loader, device)
    fracs = [
        blk.active_frac_sum / max(1, blk.active_frac_cnt)
        for blk in raw.blocks if isinstance(blk, CausalSurpriseMoDBlock)
    ]
    # Overall effective MLP fraction across all 12 layers (layers 0 & 11 are 1.0)
    eff_mlp = (2.0 + sum(fracs)) / 12.0 if fracs else 1.0
    m.update({
        "name": name,
        "steps": step,
        "tokens_m": round((step * tok_per_step) / 1e6, 2),
        "elapsed_sec": round(elapsed, 1),
        "tok_per_sec": round((step * tok_per_step) / elapsed, 0),
        "mid_active_mlp_frac": round(sum(fracs) / len(fracs), 3) if fracs else 1.0,
        "overall_mlp_frac": round(eff_mlp, 3),
        "causal_diff": round(cd1, 6),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    })
    print(
        f"[Transfer5 {name:24s}] {m['tokens_m']:5.2f}M tok ({m['tok_per_sec']:6.0f} tok/s) | val={m['val_loss']:.4f} "
        f"| mlp={m['overall_mlp_frac']:.3f} | M8/16/32={m['mqar_8']:.1f}/{m['mqar_16']:.1f}/{m['mqar_32']:.1f}% "
        f"| N64={m['needle_64']:.1f}% | causal={m['causal_diff']}",
        flush=True,
    )
    del raw, optimizers
    torch.cuda.empty_cache()
    return m


def main() -> None:
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/transfer5_148m_causal_mod")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    results.append(run_arm("dense_base_148m", keep_ratio=None, use_q2k=False, seconds=600.0, device=device))
    results.append(run_arm("mid_causal_mod50_148m", keep_ratio=0.50, use_q2k=False, seconds=600.0, device=device))
    results.append(run_arm("mid_causal_mod50_q2k", keep_ratio=0.50, use_q2k=True, seconds=600.0, device=device))

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[TRANSFER 5 DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

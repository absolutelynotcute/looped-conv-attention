#!/usr/bin/env python3
"""TRANSFER 5B: 200M-Token Validation of `mid_causal_mod50` (+ `q2k_half_lowfreq_post`) on 148M Pure Transformer.

Tests whether Transfer 5's dramatic -0.122 / -0.166 nat lead at 22M tokens holds all the way
through 50M -> 100M -> 150M -> 200M unseen ClimbMix tokens and WSD cooldown, and whether
keeping layers 0 & 11 dense preserves Needle-64!

Exact same seed, data stream, batch size (65,536 tok/step), and 3,052-step WSD schedule as
Transfer 3's `baseline` (3.2856 @ 200M) and `q2k_half_lowfreq_post` (3.2615 @ 200M).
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


def run_200m(name: str, keep_ratio: float, use_q2k: bool, device: torch.device, max_steps: int = 3052, eval_every: int = 763, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "small", mixer="attention", n_layer=12, n_loops=1, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 8, 8  # 65,536 tokens/step -> 3,052 steps = 200.02M tokens
    train_loader = PackedShardLoader("data/climbmix", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix", "val", bs, cfg.seq_len, seed=seed + 1)

    raw = NanoLM(cfg).to(device)
    if use_q2k:
        for blk in raw.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = SurgicalQ2KAttention(blk.mixer, "q2k_half_lowfreq_post").to(device)
    for i in range(1, len(raw.blocks) - 1):
        raw.blocks[i] = CausalSurpriseMoDBlock(raw.blocks[i], keep_ratio=keep_ratio).to(device)

    cd0 = verify_causal_fp32(raw, device)
    assert cd0 < 1e-4, f"PRE-TRAIN CAUSAL LEAK: {cd0}"
    print(f"\n[Transfer5B {name}] params={sum(p.numel() for p in raw.parameters())/1e6:.2f}M | causal0={cd0:.2e}", flush=True)

    optimizers = build_optimizers(
        raw, muon_lr=0.025, muon_momentum=0.85, emb_lr=0.015, head_lr=0.006, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    curve = []
    t_total = 0.0
    t_seg = time.perf_counter()

    for step in range(1, max_steps + 1):
        lr_mult = wsd_lr_multiplier(step - 1, max_steps, int(0.04 * max_steps), int(0.18 * max_steps), 0.05)
        mom = muon_momentum_schedule(step - 1, 0.85, 0.90, int(0.15 * max_steps))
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

        if step % eval_every == 0 or step == max_steps:
            torch.cuda.synchronize()
            t_total += time.perf_counter() - t_seg
            tok_m = round((step * bs * ga * cfg.seq_len) / 1e6, 2)
            tps = round((step * bs * ga * cfg.seq_len) / max(t_total, 1e-3), 0)
            for blk in raw.blocks:
                if isinstance(blk, CausalSurpriseMoDBlock):
                    blk.active_frac_sum = 0.0
                    blk.active_frac_cnt = 0
            m = eval_small(raw, val_loader, device)
            fracs = [blk.active_frac_sum / max(1, blk.active_frac_cnt) for blk in raw.blocks if isinstance(blk, CausalSurpriseMoDBlock)]
            eff_mlp = (2.0 + sum(fracs)) / 12.0
            m.update({
                "step": step,
                "tokens_m": tok_m,
                "train_sec": round(t_total, 1),
                "tok_per_sec": tps,
                "mid_active_mlp_frac": round(sum(fracs) / len(fracs), 3),
                "overall_mlp_frac": round(eff_mlp, 3),
            })
            curve.append(m)
            print(
                f"  [Transfer5B {name:22s}] {tok_m:5.1f}M tok ({tps:6.0f} tok/s) | val={m['val_loss']:.4f} "
                f"| mlp={m['overall_mlp_frac']:.3f} | M8/16/32={m['mqar_8']:.1f}/{m['mqar_16']:.1f}/{m['mqar_32']:.1f}% "
                f"| N64={m['needle_64']:.1f}%",
                flush=True,
            )
            t_seg = time.perf_counter()

    cd1 = verify_causal_fp32(raw, device)
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del raw, optimizers
    torch.cuda.empty_cache()
    return {"name": name, "causal_diff": round(cd1, 6), "peak_gb": peak_gb, "curve": curve, "final": curve[-1]}


def main() -> None:
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/transfer5b_148m_mod_200m")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_200m("mid_causal_mod50_q2k", keep_ratio=0.50, use_q2k=True, device=device)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[TRANSFER 5B DONE]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

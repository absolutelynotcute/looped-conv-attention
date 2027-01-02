#!/usr/bin/env python3
"""Dream Stack Verification (RTX 3090):
  1. 4-Way Stack on `tiny 6x2` (100.0M unseen ClimbMix tokens, Seed 42):
     Looped 3:1 Hybrid + Pass-2-Only N-gram PLE + q2k_half_lowfreq_post + Latent JEPA (t+2)
     Compared apples-to-apples against:
       - 100m_A0_looped_base          : 3.5734 (M32=49.2%, N64/256/512=40.6/16.4/3.9%)
       - 100m_A4_pass2_ple            : 3.5427 (-0.0307, M32=56.2%, N64/256/512=46.1/25.0/14.1%)
       - 100m_A4_pass2_ple_plus_q2k   : 3.5336 (-0.0398, M32=57.0%, N64/256/512=43.8/22.7/6.2%)

  2. Scale-Up Check of `Latent JEPA (t+2) + q2k_half_lowfreq_post` on `148M` Pure Transformer
     (12L, d=768, 100.0M unseen ClimbMix tokens, Seed 42), compared apples-to-apples against
     Transfer 3's 100M checkpoints:
       - 148m_baseline                : 3.6009 (M32=21.9%, N64=0.8%)
       - 148m_q2k_half_lowfreq_post   : 3.5704 (-0.0305, M32=14.8%, N64=1.6%)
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
import torch.nn as nn
import torch.nn.functional as F

from exp_ngram_ple_h1_h7 import build_ple_optimizers, eval_arm
from overnight_p7_fix_needle import SurgicalQ2KAttention
from transfer3_300m_q2k_scaleup import eval_small
from trans1.config import get_model_config
from trans1.data import PackedShardLoader
from trans1.discovery_lab import check_strict_causality
from trans1.mixers import CausalSelfAttention
from trans1.model import NanoLM
from trans1.ngram_ple import NgramPLELM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


class LatentJEPAHead(nn.Module):
    """Train-time-only Latent JEPA (t+2) predictor (discarded at inference = 0 inference cost)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        nn.init.zeros_(self.net[2].weight)

    def loss(self, h: torch.Tensor) -> torch.Tensor:
        pred = h[:, :-2, :] + self.net(h[:, :-2, :])
        target = h[:, 2:, :].detach()
        return (1.0 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).mean()


def run_4way_tiny_100m(device: torch.device, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "tiny", mixer="hybrid_conv_3_1", n_layer=6, n_loops=2, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga, max_steps = 8, 4, 3052  # 100.01M unseen ClimbMix tokens
    train_loader = PackedShardLoader("data/climbmix", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix", "val", bs, cfg.seq_len, seed=seed + 1)

    bb = NanoLM(cfg)
    for blk in bb.blocks:
        if isinstance(blk.mixer, CausalSelfAttention):
            blk.mixer = SurgicalQ2KAttention(blk.mixer, "q2k_half_lowfreq_post")
    raw = NgramPLELM(bb, ple_mode="pass2_only", d1=32, d2=32, d3=32, n_hashes=2, m2=65537, m3=131071).to(device)
    jepa = LatentJEPAHead(cfg.d_model).to(device)

    ok, diff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in 4way_tiny: {diff}"

    # Capture post-norm_f hidden states cleanly via forward hook during training
    last_h = [None]
    def _cap_h(_m, _inp, out):
        last_h[0] = out
    hook = raw.backbone.norm_f.register_forward_hook(_cap_h)

    model = torch.compile(raw)
    optimizers = build_ple_optimizers(raw)
    # Add JEPA head to AdamW head group (zero inference cost, discarded after training)
    optimizers[1].add_param_group({"params": list(jepa.parameters()), "lr": 0.007, "weight_decay": 0.01})
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    raw.train()
    for _ in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        x, y = train_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, ce = model(x, y)
            loss = ce + 0.15 * jepa.loss(last_h[0])
        loss.backward()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_loader.rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        prog = (step - 1) / max_steps
        lr_mult = wsd_lr_multiplier(step - 1, max_steps, int(0.04 * max_steps), int(0.18 * max_steps), 0.05)
        mom = muon_momentum_schedule(step - 1, 0.85, 0.90, int(0.15 * max_steps))
        jepa_w = 0.15 * (1.0 - max(0.0, (prog - 0.80) / 0.20))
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
                _, ce = model(x, y)
                loss = ce + (jepa_w * jepa.loss(last_h[0]) if jepa_w > 0.0 else 0.0)
            (loss / ga).backward()
        torch.nn.utils.clip_grad_norm_(list(raw.parameters()) + list(jepa.parameters()), 1.0)
        for opt in optimizers:
            opt.step()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    hook.remove()
    tps = round((max_steps * bs * ga * cfg.seq_len) / elapsed, 0)
    raw.set_probe("native")
    ev = eval_arm(raw, val_loader, device, full=True)
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print(
        f"[DreamStack 4-Way tiny 6x2 @ 100M] ({tps:.0f} tok/s, {elapsed:.1f}s) val={ev['val_loss']:.4f} "
        f"| M8/16/32={ev['mqar_8']}/{ev['mqar_16']}/{ev['mqar_32']}% | N64/256/512={ev['needle_64']}/{ev['needle_256']}/{ev['needle_512']}%",
        flush=True,
    )
    del model, raw, jepa, optimizers
    torch.cuda.empty_cache()
    return {"name": "4way_tiny_6x2_100m", "tokens_m": 100.01, "elapsed_sec": round(elapsed, 1), "tok_per_sec": tps, "peak_gb": peak_gb, "native": ev}


def run_148m_q2k_jepa_100m(device: torch.device, seed: int = 42) -> dict:
    """148M Pure Transformer (12L, d=768) + Q2K-Shift + Latent JEPA (t+2) for 100.0M unseen tokens."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "small", mixer="attention", n_layer=12, n_loops=1, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga, max_steps = 16, 4, 1526  # 100.01M unseen tokens (exact match to Transfer 3's 100M checkpoint!)
    train_loader = PackedShardLoader("data/climbmix", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix", "val", bs, cfg.seq_len, seed=seed + 1)

    raw = NanoLM(cfg).to(device)
    for blk in raw.blocks:
        if isinstance(blk.mixer, CausalSelfAttention):
            blk.mixer = SurgicalQ2KAttention(blk.mixer, "q2k_half_lowfreq_post").to(device)
    jepa = LatentJEPAHead(cfg.d_model).to(device)

    ok, diff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in 148m_q2k_jepa: {diff}"

    last_h = [None]
    def _cap_h(_m, _inp, out):
        last_h[0] = out
    hook = raw.norm_f.register_forward_hook(_cap_h)

    model = torch.compile(raw)
    optimizers = build_optimizers(
        raw, muon_lr=0.025, muon_momentum=0.85, emb_lr=0.015, head_lr=0.006, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    optimizers[1].add_param_group({"params": list(jepa.parameters()), "lr": 0.006, "weight_decay": 0.01})
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    raw.train()
    for _ in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        x, y = train_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, ce = model(x, y)
            loss = ce + 0.15 * jepa.loss(last_h[0])
        loss.backward()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_loader.rng = np.random.default_rng(seed)

    # Use 3052-step WSD schedule up to step 1526 so LR at 50M and 100M is BIT-FOR-BIT identical to Transfer 3!
    full_steps = 3052
    curve = []
    t_total = 0.0
    t_seg = time.perf_counter()
    for step in range(1, max_steps + 1):
        lr_mult = wsd_lr_multiplier(step - 1, full_steps, int(0.04 * full_steps), int(0.18 * full_steps), 0.05)
        mom = muon_momentum_schedule(step - 1, 0.85, 0.90, int(0.15 * full_steps))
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
                _, ce = model(x, y)
                loss = ce + 0.15 * jepa.loss(last_h[0])
            (loss / ga).backward()
        torch.nn.utils.clip_grad_norm_(list(raw.parameters()) + list(jepa.parameters()), 1.0)
        for opt in optimizers:
            opt.step()

        if step in (763, 1526):
            torch.cuda.synchronize()
            t_total += time.perf_counter() - t_seg
            tok_m = round((step * bs * ga * cfg.seq_len) / 1e6, 2)
            tps = round((step * bs * ga * cfg.seq_len) / max(t_total, 1e-3), 0)
            m = eval_small(raw, val_loader, device)
            m.update({"step": step, "tokens_m": tok_m, "train_sec": round(t_total, 1), "tok_per_sec": tps})
            curve.append(m)
            print(
                f"[148M Q2K+JEPA] {tok_m:5.1f}M tok ({tps:6.0f} tok/s) | val={m['val_loss']:.4f} "
                f"| M8/16/32={m['mqar_8']}/{m['mqar_16']}/{m['mqar_32']}% | N64={m['needle_64']}%",
                flush=True,
            )
            t_seg = time.perf_counter()

    hook.remove()
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del model, raw, jepa, optimizers
    torch.cuda.empty_cache()
    return {"name": "148m_pure_attn_q2k_jepa_100m", "peak_gb": peak_gb, "curve": curve, "final": curve[-1]}


def main() -> None:
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/dream_stack_100m")
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {}
    res["test1_4way_tiny_100m"] = run_4way_tiny_100m(device)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["test2_148m_q2k_jepa_100m"] = run_148m_q2k_jepa_100m(device)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[DREAM STACK DONE]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

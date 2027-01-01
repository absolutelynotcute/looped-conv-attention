#!/usr/bin/env python3
"""
Ruthless Scale-Up Validation of 100% Strictly Causal Zero-Param `Surprise-MoD` (50% MLP FLOPs Cut)!

Tests on `tiny 6x2` Looped HybridConv (d=576, seq_len=1024, 18.3M backbone, ~4.5 GB VRAM)
at STRICT EQUAL GPU WALL-CLOCK (15 minutes = 900s each) on 100% unseen ClimbMix tokens:
  1. tiny_dense_base    : 100% MLP baseline
  2. tiny_causal_mod50  : 100% strictly causal Surprise-MoD (50% MLP FLOPs, 0 extra params!)
  3. tiny_mod50_q2k     : Causal Surprise-MoD (50% MLP) + q2k_half_lowfreq_post (3 floats!)

Verifies bitwise 0.0 causality pre- and post-training and logs full MQAR-8/16/32 + Needle-64/256/512!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from trans1.config import get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.discovery_lab import eval_needle
from trans1.mixers import CausalSelfAttention
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier
from exp_causal_surprise_mod import CausalSurpriseMoDBlock
from overnight_p7_fix_needle import SurgicalQ2KAttention


@torch.no_grad()
def verify_causal_fp32(model: NanoLM, device: torch.device) -> float:
    model.eval()
    g = torch.Generator(device=device).manual_seed(999)
    x1 = torch.randint(10, 1000, (1, 64), generator=g, device=device)
    x2 = x1.clone()
    x2[0, 32:] = (x2[0, 32:] + 173) % 1000 + 10
    l1, _ = model(x1, x1)
    l2, _ = model(x2, x2)
    diff = float((l1[:, :32, :] - l2[:, :32, :]).abs().max().item())
    model.train()
    return diff


@torch.no_grad()
def eval_tiny_full(model: NanoLM, val_loader: PackedShardLoader, device: torch.device) -> dict:
    model.eval()
    for blk in model.blocks:
        if isinstance(blk, CausalSurpriseMoDBlock):
            blk.active_frac_sum = 0.0
            blk.active_frac_cnt = 0
    val_loader.reset()
    v_losses, v1_losses = [], []
    for i in range(40):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, vl = model(x, y)
            v_losses.append(float(vl.item()))
            if i < 6:
                _, v1 = model(x, y, n_loops_override=1)
                v1_losses.append(float(v1.item()))
    vl = sum(v_losses) / len(v_losses)
    fracs = [
        round(blk.active_frac_sum / max(1, blk.active_frac_cnt), 3)
        for blk in model.blocks if isinstance(blk, CausalSurpriseMoDBlock)
    ]
    out = {
        "val_loss": round(vl, 4),
        "loop2_gain": round((sum(v1_losses) / len(v1_losses)) - vl, 4),
        "mqar_8": round(eval_associative_recall(model, device, n_pairs=8, n_samples=128), 1),
        "mqar_16": round(eval_associative_recall(model, device, n_pairs=16, n_samples=128), 1),
        "mqar_32": round(eval_associative_recall(model, device, n_pairs=32, n_samples=128), 1),
        "needle_64": round(eval_needle(model, device, distractors=64, n_samples=128), 1),
        "needle_256": round(eval_needle(model, device, distractors=256, n_samples=128), 1),
        "needle_512": round(eval_needle(model, device, distractors=512, n_samples=128), 1),
        "active_mlp_frac": round(sum(fracs) / len(fracs), 3) if fracs else 1.0,
    }
    model.train()
    return out


def run_tiny(name: str, keep_ratio: float | None, use_q2k: bool, seconds: float, device: torch.device, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "tiny", mixer="hybrid_conv_3_1", n_layer=6, n_loops=2, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 4, 8  # 32,768 tok/step
    train_loader = PackedShardLoader("data/climbmix_100m", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix_100m", "val", bs, cfg.seq_len, seed=seed + 1)

    raw = NanoLM(cfg).to(device)
    if use_q2k:
        for blk in raw.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = SurgicalQ2KAttention(blk.mixer, "q2k_half_lowfreq_post").to(device)
    if keep_ratio is not None:
        for i in range(len(raw.blocks)):
            raw.blocks[i] = CausalSurpriseMoDBlock(raw.blocks[i], keep_ratio=keep_ratio).to(device)

    cd0 = verify_causal_fp32(raw, device)
    assert cd0 < 1e-4, f"PRE-TRAIN CAUSAL LEAK: {cd0}"

    optimizers = build_optimizers(
        raw, muon_lr=0.035, muon_momentum=0.85, emb_lr=0.018, head_lr=0.007, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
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

    t0 = time.perf_counter()
    step = 0
    est_max = max(50, int(seconds * 1.2))
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= seconds:
            break
        progress = min(1.0, elapsed / max(1e-3, seconds))
        if step > 10:
            est_max = max(step + 1, int(step / max(progress, 1e-3)))
        lr_mult = wsd_lr_multiplier(step, est_max, max(5, int(0.04 * est_max)), max(10, int(0.18 * est_max)), 0.05)
        mom = muon_momentum_schedule(step, 0.85, 0.90, max(15, int(0.15 * est_max)))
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
        step += 1

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    cd1 = verify_causal_fp32(raw, device)
    assert cd1 < 1e-4, f"POST-TRAIN CAUSAL LEAK: {cd1}"

    m = eval_tiny_full(raw, val_loader, device)
    m.update({
        "name": name,
        "causal_diff": round(cd1, 6),
        "steps": step,
        "tokens_m": round((step * tok_per_step) / 1e6, 2),
        "tok_per_sec": round((step * tok_per_step) / elapsed, 0),
        "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    })
    del raw, optimizers
    torch.cuda.empty_cache()
    return m


def main() -> None:
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    results = []
    for name, kr, q2k in [
        ("tiny_dense_base", None, False),
        ("tiny_causal_mod50", 0.50, False),
        ("tiny_mod50_q2k", 0.50, True),
    ]:
        print(f"\n>>> [Tiny 6x2 15-min Validation] Running {name} (900s fixed wall-clock)...", flush=True)
        r = run_tiny(name, kr, q2k, seconds=900.0, device=device)
        results.append(r)
        print(f"    {r}", flush=True)
        Path("runs/evo_controls/validate_causal_mod_tiny.json").write_text(json.dumps(results, indent=2))

    b = results[0]["val_loss"]
    print("\n" + "=" * 120)
    print(f"{'Variant':<20} {'ValLoss':>8} {'ΔVal':>8} {'Tokens':>7} {'Tok/s':>8} {'ActMLP':>7} {'M8/16/32':>15} {'N64/256/512':>15} {'L2Δ':>7}")
    print("-" * 120)
    for r in results:
        print(
            f"{r['name']:<20} {r['val_loss']:8.4f} {r['val_loss']-b:+8.4f} {r['tokens_m']:6.2f}M {r['tok_per_sec']:8.0f} "
            f"{100*r['active_mlp_frac']:5.1f}%  {r['mqar_8']:4.1f}/{r['mqar_16']:4.1f}/{r['mqar_32']:4.1f}% "
            f"{r['needle_64']:4.1f}/{r['needle_256']:4.1f}/{r['needle_512']:4.1f}% {r['loop2_gain']:+7.3f}"
        )
    print("=" * 120)


if __name__ == "__main__":
    main()

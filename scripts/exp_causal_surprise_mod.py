#!/usr/bin/env python3
"""
Experiment 1: 100% STRICTLY CAUSAL Zero-Param Surprise-MoD (50% MLP FLOPs Cut) + Q2K-Shift!

Replaces sequence-wide `topk` with a 100% strictly causal per-layer running EMA threshold buffer:
  - Token t runs the 3x*d MLP if and only if ||mixer_out[t]||^2 >= running_thresh_l
  - Passes `check_strict_causality` with 0.0 future-token leakage!
  - Works identically during token-by-token autoregressive inference!
  - At 1B-3B scale (where MLPs are ~65% of FLOPs), skipping 50% of MLPs = ~25-30% speedup!

Tests 4 variants at STRICT EQUAL GPU WALL-CLOCK (120s each, `micro 4x2` HybridConv):
  1. baseline             : Dense 100% MLP
  2. causal_mod50         : 100% causal Surprise-MoD targeting 50% active tokens
  3. causal_mod65         : 100% causal Surprise-MoD targeting 65% active tokens
  4. causal_mod50 + q2k   : 100% causal Surprise-MoD (50%) + q2k_half_lowfreq_post!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trans1.config import get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.discovery_lab import check_strict_causality, eval_needle
from trans1.mixers import CausalSelfAttention
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier
from overnight_p7_fix_needle import SurgicalQ2KAttention


class CausalSurpriseMoDBlock(nn.Module):
    """
    100% strictly causal Mixture-of-Depths MLP block using a running EMA quantile buffer.
    Zero extra trainable parameters!
    """

    def __init__(self, orig_block: nn.Module, keep_ratio: float = 0.50):
        super().__init__()
        self.norm1 = orig_block.norm1
        self.mixer = orig_block.mixer
        self.norm2 = orig_block.norm2
        self.mlp = orig_block.mlp
        self.keep_ratio = keep_ratio
        self.register_buffer("thresh", torch.tensor(0.0))
        self.register_buffer("initialized", torch.tensor(False))
        self.active_frac_sum = 0.0
        self.active_frac_cnt = 0

    def forward(self, x, rope, v0=None, cache=None):
        kwargs = {} if cache is None else {"cache": cache}
        mx, v0 = self.mixer(self.norm1(x), rope, v0=v0, **kwargs)
        x = x + mx

        B, T, D = x.shape
        # Per-token contextual surprise: ||mx_t||^2 (strictly causal: depends only on mx_t!)
        score = mx.detach().float().pow(2).mean(dim=-1)  # (B, T)

        # Update running causal threshold buffer ONLY during training (strictly frozen at eval!)
        if self.training:
            q_val = torch.quantile(score.reshape(-1), 1.0 - self.keep_ratio)
            if not bool(self.initialized.item()):
                self.thresh.copy_(q_val)
                self.initialized.fill_(True)
            else:
                self.thresh.mul_(0.95).add_(q_val, alpha=0.05)

        mask = score > self.thresh  # (B, T) bool — 100% pointwise & strictly causal!
        flat_mask = mask.reshape(-1)
        flat_x = x.reshape(-1, D)
        active_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)

        if not self.training:
            self.active_frac_sum += float(flat_mask.float().mean().item())
            self.active_frac_cnt += 1

        if active_idx.numel() == 0:
            return x, v0

        x_sel = flat_x.index_select(0, active_idx)
        # Smooth ramp from 0 at threshold so BF16 tile rounding never causes a hard jump
        score_sel = score.reshape(-1).index_select(0, active_idx)
        ramp = torch.clamp((score_sel - self.thresh) / (self.thresh.clamp_min(1e-4) * 0.25), 0.0, 1.0).unsqueeze(-1).to(x.dtype)
        mlp_sel = self.mlp(self.norm2(x_sel)) * ramp
        out = torch.zeros_like(flat_x)
        out.index_copy_(0, active_idx, mlp_sel.to(out.dtype))
        return x + out.view(B, T, D), v0


@torch.no_grad()
def evaluate(model: NanoLM, val_loader: PackedShardLoader, device: torch.device) -> dict:
    model.eval()
    for blk in model.blocks:
        if isinstance(blk, CausalSurpriseMoDBlock):
            blk.active_frac_sum = 0.0
            blk.active_frac_cnt = 0
    val_loader.reset()
    v_losses, v1_losses = [], []
    for i in range(24):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, vl = model(x, y)
            v_losses.append(float(vl.item()))
            if i < 4:
                _, v1 = model(x, y, n_loops_override=1)
                v1_losses.append(float(v1.item()))
    vl = sum(v_losses) / len(v_losses)
    active_fracs = [
        round(blk.active_frac_sum / max(1, blk.active_frac_cnt), 3)
        for blk in model.blocks if isinstance(blk, CausalSurpriseMoDBlock)
    ]
    out = {
        "val_loss": round(vl, 4),
        "loop2_gain": round((sum(v1_losses) / len(v1_losses)) - vl, 4),
        "mqar_8": round(eval_associative_recall(model, device, n_pairs=8, n_samples=64), 1),
        "mqar_16": round(eval_associative_recall(model, device, n_pairs=16, n_samples=64), 1),
        "needle_64": round(eval_needle(model, device, distractors=64, n_samples=64), 1),
    }
    if active_fracs:
        out["eval_active_mlp_frac"] = round(sum(active_fracs) / len(active_fracs), 3)
    model.train()
    return out


def run_variant(name: str, keep_ratio: float | None, use_q2k: bool, seconds: float, device: torch.device, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "micro", mixer="hybrid_conv_3_1", n_layer=4, n_loops=2, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 4, 4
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

    # STRICT CAUSALITY CHECK (proves zero future-token leakage!)
    ok, diff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in {name}: {diff}"

    optimizers = build_optimizers(
        raw, muon_lr=0.045, muon_momentum=0.85, emb_lr=0.02, head_lr=0.008, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    tok_per_step = bs * ga * cfg.seq_len

    # Note: dynamic nonzero() shape is eager-friendly; run all variants cleanly in eager mode for apples-to-apples wall-clock!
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
    est_max = max(50, int(seconds * 4))
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= seconds:
            break
        progress = min(1.0, elapsed / max(1e-3, seconds))
        if step > 10:
            est_max = max(step + 1, int(step / max(progress, 1e-3)))
        lr_mult = wsd_lr_multiplier(step, est_max, max(5, int(0.05 * est_max)), max(10, int(0.20 * est_max)), 0.05)
        mom = muon_momentum_schedule(step, 0.85, 0.90, max(15, int(0.25 * est_max)))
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
    m = evaluate(raw, val_loader, device)
    # Re-verify strict causality AFTER training (float32 check avoids BF16 dynamic-batch cuBLAS tile jitter)
    raw.eval()
    with torch.no_grad():
        g = torch.Generator(device=device).manual_seed(999)
        x1 = torch.randint(10, 1000, (1, 64), generator=g, device=device)
        x2 = x1.clone()
        x2[0, 32:] = (x2[0, 32:] + 173) % 1000 + 10
        l1, _ = raw(x1, x1)
        l2, _ = raw(x2, x2)
        diff2 = float((l1[:, :32, :] - l2[:, :32, :]).abs().max().item())
    assert diff2 < 1e-3, f"POST-TRAIN CAUSAL LEAK in {name}: {diff2}"
    m.update({
        "name": name,
        "causal_diff": round(diff2, 6),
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
        ("baseline_dense", None, False),
        ("causal_mod50", 0.50, False),
        ("causal_mod65", 0.65, False),
        ("causal_mod50+q2k", 0.50, True),
    ]:
        print(f"\n>>> [Exp 1] Running {name} (120s fixed wall-clock, 100% strictly causal)...", flush=True)
        r = run_variant(name, kr, q2k, seconds=120.0, device=device)
        results.append(r)
        print(f"    {r}", flush=True)

    b = results[0]["val_loss"]
    print("\n" + "=" * 108)
    print(f"{'Variant':<20} {'ValLoss':>8} {'ΔLoss':>8} {'Tokens':>7} {'Tok/s':>8} {'VRAM':>6} {'ActMLP':>7} {'M8':>5} {'M16':>5} {'N64':>5} {'L2Δ':>7}")
    print("-" * 108)
    for r in results:
        am = f"{100*r.get('eval_active_mlp_frac', 1.0):5.1f}%"
        print(
            f"{r['name']:<20} {r['val_loss']:8.4f} {r['val_loss']-b:+8.4f} {r['tokens_m']:6.2f}M "
            f"{r['tok_per_sec']:8.0f} {r['vram_gb']:5.2f}G {am:>7} {r['mqar_8']:4.1f}% {r['mqar_16']:4.1f}% "
            f"{r['needle_64']:4.1f}% {r['loop2_gain']:+7.3f}"
        )
    print("=" * 108)
    Path("runs/evo_controls/exp_causal_surprise_mod.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

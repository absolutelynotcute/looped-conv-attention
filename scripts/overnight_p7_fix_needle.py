#!/usr/bin/env python3
"""
Overnight Phase 7 (~1.5 hrs): Solving the Q2K-Shift Long-Range Needle Mystery!

In Phase 4 (`tiny 6x2`, 50M-100M tokens), full-head Q2K-Shift crushed val_loss (-0.0143)
and MQAR-32 (58.6% vs 35.2%), BUT collapsed Needle-64/256/512 from 25.0/7.8/3.1% -> 0.0%!

Hypothesis: Two mechanisms cause Needle collapse:
  (A) Head starvation: All 6 heads in the single Attention layer of 6x2 latch onto short-range
      Q2K induction, leaving 0 pure long-range retrieval heads.
  (B) High-frequency RoPE destructive interference: Adding Q_{t-1} across high-frequency RoPE
      dimensions causes Q_T . Q_{t-1} to oscillate destructively at distance 64..512!

Tests 4 targeted surgical fixes on `tiny 6x2` (50M unseen ClimbMix tokens each, compiled):
  1. q2k_half_heads       : Q2K-Shift on heads 0..2 ONLY; heads 3..5 stay 100% pure Attention
  2. q2k_lowfreq_rope     : Q2K-Shift on the low-frequency RoPE half of head_dim ONLY (all heads)
  3. q2k_2of6_postnorm    : Post-QK-Norm Q2K-Shift on 2 of 6 heads ONLY (Phase 2 #1 + head reserve)
  4. q2k_half_lowfreq_post: Half heads + low-freq RoPE half + Post-QK-Norm (all 3 combined!)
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
from trans1.mixers import CausalSelfAttention, apply_rope
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


class SurgicalQ2KAttention(nn.Module):
    def __init__(self, orig: CausalSelfAttention, mode: str):
        super().__init__()
        self.orig = orig
        self.mode = mode
        H = orig.n_kv_head
        if mode == "q2k_half_heads":
            self.n_q2k_heads = H // 2
            self.lowfreq_only = False
            self.post_norm = False
        elif mode == "q2k_lowfreq_rope":
            self.n_q2k_heads = H
            self.lowfreq_only = True
            self.post_norm = False
        elif mode == "q2k_2of6_postnorm":
            self.n_q2k_heads = max(1, H // 3)
            self.lowfreq_only = False
            self.post_norm = True
        elif mode == "q2k_half_lowfreq_post":
            self.n_q2k_heads = H // 2
            self.lowfreq_only = True
            self.post_norm = True
        else:
            raise ValueError(mode)
        self.alpha_k = nn.Parameter(torch.full((1, self.n_q2k_heads, 1, 1), 0.10))

    def _apply_q2k(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        nh = self.n_q2k_heads
        q_sub = q[:, :nh, :, :]
        q_prev = F.pad(q_sub[:, :, :-1, :], (0, 0, 1, 0))
        a = self.alpha_k.to(k.dtype)
        k_out = k.clone()
        if self.lowfreq_only:
            # In apply_rope(x): x1 = x[..., :d], x2 = x[..., d:], freq index i in [0..d-1]
            # Higher index = LOWER RoPE frequency! Use the lowest-frequency half of pairs (d//2 .. d)
            d = k.shape[-1] // 2
            lo = d // 2
            k_out[:, :nh, :, lo:d] = k_out[:, :nh, :, lo:d] + a * q_prev[:, :, :, lo:d]
            k_out[:, :nh, :, d + lo :] = k_out[:, :nh, :, d + lo :] + a * q_prev[:, :, :, d + lo :]
        else:
            k_out[:, :nh, :, :] = k_out[:, :nh, :, :] + a * q_prev
        return k_out

    def forward(self, x, rope, v0=None, cache=None):
        o = self.orig
        B, T, C = x.shape
        q = o.q_proj(x).view(B, T, o.n_head, o.head_dim).transpose(1, 2)
        k = o.k_proj(x).view(B, T, o.n_kv_head, o.head_dim).transpose(1, 2)
        v = o.v_proj(x).view(B, T, o.n_kv_head, o.head_dim).transpose(1, 2)

        if not self.post_norm:
            k = self._apply_q2k(q, k)

        if o.use_value_residual:
            if v0 is None:
                v0 = v
                if o.v_mix is not None:
                    v = v + 0.0 * o.v_mix.to(v.dtype)
            elif o.v_mix is not None:
                alpha = torch.sigmoid(o.v_mix).to(v.dtype)
                v = (1.0 - alpha) * v + alpha * v0

        if o.qk_norm:
            q = F.rms_norm(q, (o.head_dim,), eps=o.norm_eps)
            k = F.rms_norm(k, (o.head_dim,), eps=o.norm_eps)

        if self.post_norm:
            k = F.rms_norm(self._apply_q2k(q, k), (o.head_dim,), eps=o.norm_eps)

        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=o.n_kv_head != o.n_head)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return o.o_proj(y), v0


@torch.no_grad()
def eval_tiny(model: NanoLM, val_loader: PackedShardLoader, device: torch.device) -> dict:
    model.eval()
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
    out = {
        "val_loss": round(vl, 4),
        "loop2_gain": round((sum(v1_losses) / len(v1_losses)) - vl, 4),
        "mqar_8": round(eval_associative_recall(model, device, n_pairs=8, n_samples=128), 1),
        "mqar_16": round(eval_associative_recall(model, device, n_pairs=16, n_samples=128), 1),
        "mqar_32": round(eval_associative_recall(model, device, n_pairs=32, n_samples=128), 1),
        "needle_64": round(eval_needle(model, device, distractors=64, n_samples=128), 1),
        "needle_256": round(eval_needle(model, device, distractors=256, n_samples=128), 1),
        "needle_512": round(eval_needle(model, device, distractors=512, n_samples=128), 1),
    }
    model.train()
    return out


def run_mode(mode: str, device: torch.device, max_steps: int = 1526, seed: int = 42) -> dict:
    """1526 steps * 32,768 tok/step = 50.0M unseen single-epoch ClimbMix tokens (~18m each)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "tiny", mixer="hybrid_conv_3_1", n_layer=6, n_loops=2, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 4, 8
    train_loader = PackedShardLoader("data/climbmix_100m", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix_100m", "val", bs, cfg.seq_len, seed=seed + 1)

    raw = NanoLM(cfg).to(device)
    if mode != "baseline":
        for blk in raw.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = SurgicalQ2KAttention(blk.mixer, mode).to(device)

    ok, diff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in {mode}: {diff}"

    model = torch.compile(raw)
    optimizers = build_optimizers(
        raw, muon_lr=0.035, muon_momentum=0.85, emb_lr=0.018, head_lr=0.007, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    raw.train()
    for _ in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        x, y = train_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_loader.rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    for step in range(max_steps):
        lr_mult = wsd_lr_multiplier(step, max_steps, int(0.04 * max_steps), int(0.18 * max_steps), 0.05)
        mom = muon_momentum_schedule(step, 0.85, 0.90, int(0.15 * max_steps))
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
                _, loss = model(x, y)
            (loss / ga).backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    m = eval_tiny(raw, val_loader, device)
    m.update({
        "mode": mode,
        "tokens_m": round((max_steps * bs * ga * cfg.seq_len) / 1e6, 2),
        "seconds": round(elapsed, 1),
        "tok_per_sec": round((max_steps * bs * ga * cfg.seq_len) / elapsed, 0),
        "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    })
    if mode != "baseline":
        m["alpha_k"] = [
            [round(float(v), 3) for v in blk.mixer.alpha_k.view(-1).tolist()]
            for blk in raw.blocks if isinstance(blk.mixer, SurgicalQ2KAttention)
        ]
    del model, raw, optimizers
    torch.cuda.empty_cache()
    return m


def main() -> None:
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path("runs/overnight_2027")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for mode in ("baseline", "q2k_half_heads", "q2k_lowfreq_rope", "q2k_2of6_postnorm", "q2k_half_lowfreq_post"):
        print(f"\n>>> [Phase 7] Running {mode} on tiny 6x2 (50M unseen tokens)...", flush=True)
        r = run_mode(mode, device)
        results.append(r)
        print(f"    {r}", flush=True)
        (out_dir / "phase7_fix_needle.json").write_text(json.dumps(results, indent=2))
    print("=== Phase 7 Complete ===", flush=True)


if __name__ == "__main__":
    main()

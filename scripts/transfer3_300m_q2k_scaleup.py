#!/usr/bin/env python3
"""TRANSFER 3: From-Scratch Scale-Up Validation of `q2k_half_lowfreq_post` on RTX 3090.

Scales `black`'s RTX 3060 Ti Discovery Lab winner (`q2k_half_lowfreq_post`) up to:
  - Model: `small` 12-layer Pure Attention (`d_model=768, n_head=12, n_kv_head=12, ~162M params`)
    (2.5x larger than `black`'s `tiny 6x2`, AND Pure Attention where Q2K-Shift showed -0.0369!)
  - Data: 200M completely unseen single-epoch ClimbMix tokens per arm (`data/climbmix`)
    (3,052 steps x 65,536 tok/step = 200.0M tokens, ~20-25 min/arm on RTX 3090)
  - Metrics at 50M, 100M, 150M, 200M tokens:
    `val_loss`, `MQAR-8/16/32`, `Needle-64/256/512`, `tok/s`, peak VRAM, and learned `alpha_k`.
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

from overnight_p7_fix_needle import SurgicalQ2KAttention
from trans1.config import get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.discovery_lab import check_strict_causality, eval_needle
from trans1.mixers import CausalSelfAttention
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


@torch.no_grad()
def eval_small(model: NanoLM, val_loader: PackedShardLoader, device: torch.device) -> dict:
    model.eval()
    val_loader.reset()
    v_losses = []
    for _ in range(40):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, vl = model(x, y)
            v_losses.append(float(vl.item()))
    vl = sum(v_losses) / len(v_losses)
    out = {
        "val_loss": round(vl, 4),
        "mqar_8": round(eval_associative_recall(model, device, n_pairs=8, n_samples=128), 1),
        "mqar_16": round(eval_associative_recall(model, device, n_pairs=16, n_samples=128), 1),
        "mqar_32": round(eval_associative_recall(model, device, n_pairs=32, n_samples=128), 1),
        "needle_64": round(eval_needle(model, device, distractors=64, n_samples=128), 1),
        "needle_256": round(eval_needle(model, device, distractors=256, n_samples=128), 1),
        "needle_512": round(eval_needle(model, device, distractors=512, n_samples=128), 1),
    }
    model.train()
    return out


def run_arm(mode: str, device: torch.device, max_steps: int = 3052, eval_every: int = 763, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "small", mixer="attention", n_layer=12, n_loops=1, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 16, 4  # 65,536 tokens/step -> 3052 steps = 200.0M tokens
    train_loader = PackedShardLoader("data/climbmix", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix", "val", bs, cfg.seq_len, seed=seed + 1)

    raw = NanoLM(cfg).to(device)
    if mode != "baseline":
        for blk in raw.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = SurgicalQ2KAttention(blk.mixer, mode).to(device)

    n_params = sum(p.numel() for p in raw.parameters())
    ok, diff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in {mode}: {diff}"
    print(f"\n[Transfer3 {mode}] params={n_params/1e6:.2f}M | causality_ok={ok} (diff={diff:.2e})", flush=True)

    model = torch.compile(raw)
    optimizers = build_optimizers(
        raw, muon_lr=0.025, muon_momentum=0.85, emb_lr=0.015, head_lr=0.006, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    # Compile warmup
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
                _, loss = model(x, y)
            (loss / ga).backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

        if step % eval_every == 0 or step == max_steps:
            torch.cuda.synchronize()
            t_total += time.perf_counter() - t_seg
            tok_m = round((step * bs * ga * cfg.seq_len) / 1e6, 2)
            tps = round((step * bs * ga * cfg.seq_len) / max(t_total, 1e-3), 0)
            m = eval_small(raw, val_loader, device)
            m.update({"step": step, "tokens_m": tok_m, "train_sec": round(t_total, 1), "tok_per_sec": tps})
            if mode != "baseline":
                alphas = [float(v) for blk in raw.blocks if isinstance(blk.mixer, SurgicalQ2KAttention) for v in blk.mixer.alpha_k.view(-1).tolist()]
                m["alpha_mean"] = round(sum(alphas) / len(alphas), 4)
                m["alpha_max"] = round(max(abs(a) for a in alphas), 4)
            curve.append(m)
            print(
                f"  [Transfer3 {mode:22s}] {tok_m:5.1f}M tok ({tps:6.0f} tok/s) | val={m['val_loss']:.4f} "
                f"| M8={m['mqar_8']:4.1f}% M16={m['mqar_16']:4.1f}% M32={m['mqar_32']:4.1f}% "
                f"| N64={m['needle_64']:4.1f}% N256={m['needle_256']:4.1f}% N512={m['needle_512']:4.1f}%",
                flush=True,
            )
            t_seg = time.perf_counter()

    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del model, raw, optimizers
    torch.cuda.empty_cache()
    return {"mode": mode, "params_m": round(n_params / 1e6, 2), "peak_gb": peak_gb, "curve": curve, "final": curve[-1]}


def main() -> None:
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/transfer3_small_162m_q2k_200m")
    out_dir.mkdir(parents=True, exist_ok=True)

    res_base = run_arm("baseline", device)
    res_q2k = run_arm("q2k_half_lowfreq_post", device)

    summary = {"exp": "transfer3_small_162m_pure_attn_200m_tok", "baseline": res_base, "q2k_half_lowfreq_post": res_q2k}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[TRANSFER 3 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

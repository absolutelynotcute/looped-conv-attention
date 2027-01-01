#!/usr/bin/env python3
"""
Overnight Phase 8 (~72 min): 100M-Token `tiny 6x2` Grand Finale!

Runs our two Phase-7 Pareto-dominating Needle-safe Q2K-Shift discoveries:
  1. `q2k_half_lowfreq_post` (3/6 heads, low-freq RoPE half, Post-QK-Norm — 3 floats total!)
  2. `q2k_2of6_postnorm`     (2/6 heads, full head_dim, Post-QK-Norm — 2 floats total!)
for 100M unseen single-epoch ClimbMix tokens on `tiny 6x2` (EXACT same seed, data, LR, and
schedule as Phase 4's `baseline`!), logging val_loss, MQAR-8/16/32, and Needle-64/256/512
at 25M, 50M, 75M, and 100M tokens — and compiles the final morning `OVERNIGHT_REPORT.md`!
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from trans1.config import get_model_config
from trans1.data import PackedShardLoader
from trans1.discovery_lab import check_strict_causality
from trans1.mixers import CausalSelfAttention
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier

from overnight_p7_fix_needle import SurgicalQ2KAttention, eval_tiny


def run_tiny_100m(mode: str, device: torch.device, max_steps: int = 3052, eval_every: int = 763, seed: int = 42) -> dict:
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
            m = eval_tiny(raw, val_loader, device)
            m.update({"step": step, "tokens_m": tok_m, "train_sec": round(t_total, 1), "tok_per_sec": tps})
            m["alpha_k"] = [
                [round(float(v), 3) for v in blk.mixer.alpha_k.view(-1).tolist()]
                for blk in raw.blocks if isinstance(blk.mixer, SurgicalQ2KAttention)
            ]
            curve.append(m)
            print(
                f"  [Phase 8 {mode}] step={step} ({tok_m:5.1f}M tok, {tps:6.0f} tok/s) "
                f"val={m['val_loss']:.4f} M8={m['mqar_8']:4.1f}% M16={m['mqar_16']:4.1f}% M32={m['mqar_32']:4.1f}% "
                f"N64={m['needle_64']:4.1f}% N256={m['needle_256']:4.1f}% N512={m['needle_512']:4.1f}% L2={m['loop2_gain']:+.3f}",
                flush=True,
            )
            t_seg = time.perf_counter()

    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del model, raw, optimizers
    torch.cuda.empty_cache()
    return {"mode": mode, "vram_gb": peak_gb, "curve": curve}


def append_final_sections() -> None:
    out_dir = Path("runs/overnight_2027")
    report_path = out_dir / "OVERNIGHT_REPORT.md"
    text = report_path.read_text() if report_path.exists() else "# Overnight Autonomous Research Report\n"
    extra = [f"\n---\n*Final Grand Finale sections appended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"]

    p7 = out_dir / "phase7_fix_needle.json"
    if p7.exists():
        arr = json.loads(p7.read_text())
        b0 = arr[0]["val_loss"]
        extra.append("## Phase 7 — Solving the Long-Range Needle Mystery (`tiny 6×2`, 50M Unseen Tokens, 128 Trials)")
        extra.append("| Mode | Val Loss | **ΔVal** | `M8/16/32` | **`N64/256/512`** | `L2Δ` | `alpha_k` |")
        extra.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for r in arr:
            extra.append(
                f"| `{r['mode']}` | `{r['val_loss']:.4f}` | **`{r['val_loss']-b0:+.4f}`** | "
                f"{r['mqar_8']}/{r['mqar_16']}/{r['mqar_32']}% | **{r['needle_64']}/{r['needle_256']}/{r['needle_512']}%** | "
                f"{r['loop2_gain']:+.3f} | `{r.get('alpha_k', '-')}` |"
            )
        extra.append("")

    p3 = out_dir / "phase3_conv_ast/summary.json"
    if p3.exists():
        d = json.loads(p3.read_text())
        extra.append("## Phase 3 (Fixed) — Blind `GatedConv` Internal AST Evolution (60 candidates + 180s Rung-2)")
        extra.append(f"- Baseline Rung-2: `val_loss = {d['rung2_base']['val_loss']:.4f}` (`M8 = {d['rung2_base']['mqar_8']}%`)")
        for s in d.get("survivors", []):
            r2 = s["rung2"]
            dl = r2["val_loss"] - d["rung2_base"]["val_loss"]
            extra.append(f"- TOP-{s['rank']} `[{s['verdict']}]`: `val={r2['val_loss']:.4f}` (`{dl:+.4f}`), `M8={r2['mqar_8']}%` — `{s['pretty']}`")
        extra.append("")

    p8 = out_dir / "phase8_grand_finale_100m.json"
    p4 = out_dir / "phase4_tiny_100m.json"
    if p8.exists() and p4.exists():
        d8 = json.loads(p8.read_text())
        d4 = json.loads(p4.read_text())
        base_end = d4["baseline"]["curve"][-1]
        full_end = d4["q2k_shift"]["curve"][-1]
        extra.append("## Phase 8 — 100M-Token `tiny 6×2` Grand Finale (All 4 Variants Compared @ 100M Unseen Tokens)")
        extra.append("| Variant (`tiny 6×2`, 100M tok) | Val Loss | **ΔVal** | `M8/16/32` | **`N64/256/512`** | `L2Δ` |")
        extra.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        extra.append(
            f"| `baseline` | `{base_end['val_loss']:.4f}` | `0.0000` | {base_end['mqar_8']}/{base_end['mqar_16']}/{base_end['mqar_32']}% | "
            f"{base_end['needle_64']}/{base_end['needle_256']}/{base_end['needle_512']}% | {base_end['loop2_gain']:+.3f} |"
        )
        extra.append(
            f"| `q2k_all6_prenorm` *(Phase 4)* | `{full_end['val_loss']:.4f}` | `{full_end['val_loss']-base_end['val_loss']:+.4f}` | "
            f"{full_end['mqar_8']}/{full_end['mqar_16']}/{full_end['mqar_32']}% | "
            f"{full_end['needle_64']}/{full_end['needle_256']}/{full_end['needle_512']}% | {full_end['loop2_gain']:+.3f} |"
        )
        for key, val in d8.items():
            end = val["curve"][-1]
            extra.append(
                f"| **`{key}`** | **`{end['val_loss']:.4f}`** | **`{end['val_loss']-base_end['val_loss']:+.4f}`** | "
                f"**{end['mqar_8']}/{end['mqar_16']}/{end['mqar_32']}%** | "
                f"**{end['needle_64']}/{end['needle_256']}/{end['needle_512']}%** | **{end['loop2_gain']:+.3f}** |"
            )
        extra.append("")

    report_path.write_text(text + "\n".join(extra))


def main() -> None:
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path("runs/overnight_2027")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for mode in ("q2k_half_lowfreq_post", "q2k_2of6_postnorm"):
        print(f"\n>>> [Phase 8 Grand Finale] Running {mode} on tiny 6x2 (100M unseen tokens)...", flush=True)
        out[mode] = run_tiny_100m(mode, device)
        (out_dir / "phase8_grand_finale_100m.json").write_text(json.dumps(out, indent=2))
    append_final_sections()
    print("=== Phase 8 Grand Finale Complete & OVERNIGHT_REPORT.md updated! ===", flush=True)


if __name__ == "__main__":
    main()

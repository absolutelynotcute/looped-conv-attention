#!/usr/bin/env python3
"""Overnight Follow-Up Controls for N-gram PLE (H1-H7):
  1. True Equal-Wall-Clock WSD Test (H7): A1 & A4 with WSD decay finishing at A0's exact 544.6s!
  2. Tarjan §5.2.3 Zero-Table / Active-Readout-Only Control: isolates table capacity vs 0.66M W_g/W_o.
  3. 2nd-Seed Replication (Seed 1337): A0, A1, A3, A4, A5, A6 (makes H1, H3, H4, H5 2-seed verified!).
  4. 100M-Token Horizon + Q2K-Shift Stacking: A0 (100M) vs A4_pass2_only (100M) vs A4_pass2_only + Q2K (100M).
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

from exp_ngram_ple_h1_h7 import build_ple_optimizers, eval_arm, run_arm
from overnight_p7_fix_needle import SurgicalQ2KAttention
from trans1.config import get_model_config
from trans1.data import PackedShardLoader
from trans1.discovery_lab import check_strict_causality
from trans1.mixers import CausalSelfAttention
from trans1.model import NanoLM
from trans1.ngram_ple import NgramPLELM
from trans1.optim import Muon, muon_momentum_schedule, wsd_lr_multiplier


class ZeroTableConstLookup(nn.Module):
    """Tarjan §5.2.3 control: replaces embedding tables with constant 1s so ONLY active W_g/W_o remain."""

    def __init__(self, num_sites: int, site_dim: int):
        super().__init__()
        self.num_sites = num_sites
        self.site_dim = site_dim

    def lookup_all_sites(self, idx: torch.Tensor) -> torch.Tensor:
        return torch.ones((idx.shape[0], idx.shape[1], self.num_sites, self.site_dim), device=idx.device, dtype=torch.bfloat16)

    def hashed_params(self):
        return []

    def unigram_params(self):
        return []

    def set_shuffle(self, enabled: bool, seed: int = 12345):
        pass


def run_custom(
    arm_id: str,
    n_layer: int,
    n_loops: int,
    ple_mode: str,
    max_steps: int,
    device: torch.device,
    seed: int = 42,
    zero_table_control: bool = False,
    use_q2k: bool = False,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "tiny", mixer="hybrid_conv_3_1", n_layer=n_layer, n_loops=n_loops, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 8, 4  # 32,768 tok/step
    train_loader = PackedShardLoader("data/climbmix", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix", "val", bs, cfg.seq_len, seed=seed + 1)

    d_ord = 32 if n_layer == 6 else 16
    bb = NanoLM(cfg)
    if use_q2k:
        for blk in bb.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = SurgicalQ2KAttention(blk.mixer, "q2k_half_lowfreq_post")
    raw = NgramPLELM(bb, ple_mode=ple_mode, d1=d_ord, d2=d_ord, d3=d_ord, n_hashes=2, m2=65537, m3=131071).to(device)
    if zero_table_control and raw.tables is not None:
        raw.tables = ZeroTableConstLookup(n_layer, 3 * d_ord).to(device)

    total_p = sum(p.numel() for p in raw.parameters())
    table_p = sum(p.numel() for p in raw.tables.parameters()) if raw.tables is not None else 0
    active_p = total_p - table_p
    ok, diff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in {arm_id}: {diff}"
    print(f"\n[{arm_id}] seed={seed} steps={max_steps} ({max_steps*32768/1e6:.2f}M tok) active={active_p/1e6:.2f}M table={table_p/1e6:.2f}M q2k={use_q2k}", flush=True)

    model = torch.compile(raw)
    optimizers = build_ple_optimizers(raw)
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

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    tps = round((max_steps * bs * ga * cfg.seq_len) / elapsed, 0)
    raw.set_probe("native")
    ev = eval_arm(raw, val_loader, device, full=True)
    print(
        f"  [{arm_id} DONE] ({tps:.0f} tok/s, {elapsed:.1f}s) val={ev['val_loss']:.4f} "
        f"| M8/16/32={ev['mqar_8']}/{ev['mqar_16']}/{ev['mqar_32']}% | N64/256={ev['needle_64']}/{ev['needle_256']}%",
        flush=True,
    )
    del model, raw, optimizers
    torch.cuda.empty_cache()
    return {
        "arm": arm_id,
        "seed": seed,
        "steps": max_steps,
        "tokens_m": round(max_steps * 32768 / 1e6, 2),
        "active_m": round(active_p / 1e6, 2),
        "table_m": round(table_p / 1e6, 2),
        "elapsed_sec": round(elapsed, 1),
        "tok_per_sec": tps,
        "native": ev,
    }


def main() -> None:
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/ngram_ple_followup")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}

    # 1. True Equal-Wall-Clock WSD Test for H7 (match A0's 544.6s with FULL WSD cooldown!)
    out["h7_equal_wc_A1_shared"] = run_custom("h7_equal_wc_A1_shared", 6, 2, "shared", max_steps=1408, device=device, seed=42)
    out["h7_equal_wc_A4_pass2"] = run_custom("h7_equal_wc_A4_pass2", 6, 2, "pass2_only", max_steps=1441, device=device, seed=42)

    # 2. Tarjan §5.2.3 Zero-Table / Active-Readout-Only Control on A4 (50M tok)
    out["ctrl_A4_zero_table_readout_only"] = run_custom("ctrl_A4_zero_table_readout_only", 6, 2, "pass2_only", max_steps=1526, device=device, seed=42, zero_table_control=True)

    # Save intermediate
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 3. 2nd-Seed Replication (Seed 1337) for H1, H3, H4, H5 (50M tok each)
    out["s1337_A0_looped_base"] = run_arm("s1337_A0_looped_base", 6, 2, "none", device, seed=1337)
    out["s1337_A1_looped_shared"] = run_arm("s1337_A1_looped_shared", 6, 2, "shared", device, seed=1337)
    out["s1337_A3_looped_pass1"] = run_arm("s1337_A3_looped_pass1", 6, 2, "pass1_only", device, seed=1337)
    out["s1337_A4_looped_pass2"] = run_arm("s1337_A4_looped_pass2", 6, 2, "pass2_only", device, seed=1337)
    out["s1337_A5_untied_base"] = run_arm("s1337_A5_untied_base", 12, 1, "none", device, seed=1337)
    out["s1337_A6_untied_ple"] = run_arm("s1337_A6_untied_ple", 12, 1, "untied", device, seed=1337)

    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 4. 100M-Token Horizon + Q2K-Shift Stacking (3,052 steps = 100.0M unseen tokens!)
    out["100m_A0_looped_base"] = run_custom("100m_A0_looped_base", 6, 2, "none", max_steps=3052, device=device, seed=42)
    out["100m_A4_pass2_ple"] = run_custom("100m_A4_pass2_ple", 6, 2, "pass2_only", max_steps=3052, device=device, seed=42)
    out["100m_A4_pass2_ple_plus_q2k"] = run_custom("100m_A4_pass2_ple_plus_q2k", 6, 2, "pass2_only", max_steps=3052, device=device, seed=42, use_q2k=True)

    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[NGRAM PLE FOLLOWUP DONE]", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()

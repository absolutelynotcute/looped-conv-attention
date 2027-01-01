#!/usr/bin/env python3
"""Controlled H1-H7 Research Suite: N-gram PLE in Weight-Shared Looped vs. Untied Hybrids.

Implements the exact Tarjan (2026) N-gram PLE + DeepSeek Engram hashing + Wang et al. (2026)
Shuffle / Mean-Only / Off mechanistic probes across 7 controlled arms on `tiny` 3:1 Gated Conv
+ Global Attention (d=576, 6 heads, seq=1024, 50.0M unseen single-epoch ClimbMix tokens/arm):

  A0: Looped 6x2  (no PLE)          — dense looped baseline
  A1: Looped 6x2  (shared PLE)      — H1, H2 baseline, H6, H7
  A2: Looped 6x2  (loop_gates PLE)  — H2 (independent W_g, W_o per pass)
  A3: Looped 6x2  (pass1_only PLE)  — H3 (retrieve pass 1, refine pass 2)
  A4: Looped 6x2  (pass2_only PLE)  — H4 (contextualize pass 1, memory pass 2)
  A5: Untied 12x1 (no PLE)          — H5 untied baseline
  A6: Untied 12x1 (untied PLE)      — H5 untied + matched total PLE table params!

For every PLE arm, evaluates:
  - Matched-token (50.0M) AND matched-wall-clock (at A0/A5's exact elapsed_sec!) val_loss (H7)
  - MQAR-8/16/32 and Needle-64/256/512 (H6)
  - Wang et al. probes: Native, Off, Shuffle, Mean-Only + Shared Energy % (H6)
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

from trans1.config import get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.discovery_lab import check_strict_causality, eval_needle
from trans1.model import NanoLM
from trans1.ngram_ple import NgramPLELM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


@torch.no_grad()
def eval_arm(model: NgramPLELM, val_loader: PackedShardLoader, device: torch.device, full: bool = True) -> dict:
    model.eval()
    val_loader.reset()
    v_losses, v1_losses = [], []
    n_eval = 40 if full else 20
    for i in range(n_eval):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, vl = model(x, y)
            v_losses.append(float(vl.item()))
            if full and model.cfg.n_loops > 1 and i < 6:
                _, v1 = model(x, y, n_loops_override=1)
                v1_losses.append(float(v1.item()))
    vl = sum(v_losses) / len(v_losses)
    out = {"val_loss": round(vl, 4)}
    if v1_losses:
        out["loop2_gain"] = round((sum(v1_losses) / len(v1_losses)) - vl, 4)
    if full:
        out.update({
            "mqar_8": round(eval_associative_recall(model, device, n_pairs=8, n_samples=128), 1),
            "mqar_16": round(eval_associative_recall(model, device, n_pairs=16, n_samples=128), 1),
            "mqar_32": round(eval_associative_recall(model, device, n_pairs=32, n_samples=128), 1),
            "needle_64": round(eval_needle(model, device, distractors=64, n_samples=128), 1),
            "needle_256": round(eval_needle(model, device, distractors=256, n_samples=128), 1),
            "needle_512": round(eval_needle(model, device, distractors=512, n_samples=128), 1),
        })
    model.train()
    return out


def build_ple_optimizers(model: NgramPLELM, muon_lr: float = 0.035, emb_lr: float = 0.018, head_lr: float = 0.007):
    """Muon on 2D backbone + PLE read-out matrices; AdamW 5x LR / 0 WD on hashed n-gram tables (Tarjan §2.4)."""
    muon_params, emb_params, head_params, hashed_params = [], [], [], []
    hashed_ids = set()
    uni_ids = set()
    if model.tables is not None:
        for p in model.tables.hashed_params():
            hashed_ids.add(id(p))
            hashed_params.append(p)
        for p in model.tables.unigram_params():
            uni_ids.add(id(p))
            emb_params.append(p)

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in hashed_ids or id(p) in uni_ids:
            continue
        if "tok_emb" in name:
            emb_params.append(p)
        elif "lm_head" in name or p.ndim != 2:
            head_params.append(p)
        else:
            muon_params.append(p)

    muon_opt = Muon(muon_params, lr=muon_lr, momentum=0.85, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral")
    adam_groups = [
        {"params": emb_params, "lr": emb_lr, "weight_decay": 0.01},
        {"params": head_params, "lr": head_lr, "weight_decay": 0.0},
    ]
    if hashed_params:
        # Tarjan §2.4 & DeepSeek §4.1: 5x LR, 0 weight decay on hashed n-gram tables
        adam_groups.append({"params": hashed_params, "lr": head_lr * 5.0, "weight_decay": 0.0})
    adam_opt = torch.optim.AdamW(adam_groups, betas=(0.9, 0.95))
    return [muon_opt, adam_opt]


def run_arm(
    arm_id: str,
    n_layer: int,
    n_loops: int,
    ple_mode: str,
    device: torch.device,
    max_steps: int = 1526,  # 1526 * 32,768 = 50.00M unseen ClimbMix tokens
    wall_clock_target_sec: float | None = None,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "tiny", mixer="hybrid_conv_3_1", n_layer=n_layer, n_loops=n_loops, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 8, 4  # 32,768 tokens/step -> 1,526 steps = 50.00M tokens
    train_loader = PackedShardLoader("data/climbmix", "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader("data/climbmix", "val", bs, cfg.seq_len, seed=seed + 1)

    # Match total table parameters between 6-layer looped and 12-layer untied!
    # At 6 sites: d1=32, d2=32, d3=32 (site_dim=96) -> total table params ~ (50304*32 + 65537*32 + 131071*32)*6 = 47.4M
    # At 12 sites (untied A6): d1=16, d2=16, d3=16 (site_dim=48) -> EXACT SAME 47.4M total table params!
    d_ord = 32 if n_layer == 6 else 16
    bb = NanoLM(cfg)
    raw = NgramPLELM(bb, ple_mode=ple_mode, d1=d_ord, d2=d_ord, d3=d_ord, n_hashes=2, m2=65537, m3=131071).to(device)

    total_p = sum(p.numel() for p in raw.parameters())
    table_p = sum(p.numel() for p in raw.tables.parameters()) if raw.tables is not None else 0
    active_p = total_p - table_p

    ok, diff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in {arm_id}: {diff}"
    print(f"\n[{arm_id}] {n_layer}x{n_loops} mode={ple_mode} | active={active_p/1e6:.2f}M table={table_p/1e6:.2f}M total={total_p/1e6:.2f}M | causal_ok={ok}", flush=True)

    model = torch.compile(raw)
    optimizers = build_ple_optimizers(raw)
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

    t0 = time.perf_counter()
    wall_snap = None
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

        # Matched wall-clock snapshot (H7)
        if wall_clock_target_sec is not None and wall_snap is None and (time.perf_counter() - t0) >= wall_clock_target_sec:
            torch.cuda.synchronize()
            el = time.perf_counter() - t0
            m_wc = eval_arm(raw, val_loader, device, full=False)
            wall_snap = {"step": step, "tokens_m": round(step * bs * ga * cfg.seq_len / 1e6, 2), "sec": round(el, 1), **m_wc}
            print(f"  [{arm_id} WALL-CLOCK @{el:.1f}s] tok={wall_snap['tokens_m']}M val={wall_snap['val_loss']:.4f}", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    tps = round((max_steps * bs * ga * cfg.seq_len) / elapsed, 0)

    # Full Native evaluation
    raw.set_probe("native")
    native_eval = eval_arm(raw, val_loader, device, full=True)
    print(
        f"  [{arm_id} FINAL 50M] ({tps:.0f} tok/s, {elapsed:.1f}s) val={native_eval['val_loss']:.4f} "
        f"| M8/16/32={native_eval['mqar_8']}/{native_eval['mqar_16']}/{native_eval['mqar_32']}% "
        f"| N64/256={native_eval['needle_64']}/{native_eval['needle_256']}%",
        flush=True,
    )

    # Wang et al. (2026) H6 Diagnostic Probes: Shared Energy, Off, Shuffle, Mean-Only
    probes = {}
    if raw.tables is not None:
        shared_energy = raw.compute_mean_and_shared_energy(val_loader, device, n_batches=16)
        probes["shared_energy_pct"] = shared_energy
        for pmode in ("off", "shuffle", "mean_only"):
            raw.set_probe(pmode)
            pm = eval_arm(raw, val_loader, device, full=True)
            probes[pmode] = pm
            print(
                f"  [{arm_id} PROBE {pmode:9s}] val={pm['val_loss']:.4f} (Δ={pm['val_loss']-native_eval['val_loss']:+.4f}) "
                f"| M8/16/32={pm['mqar_8']}/{pm['mqar_16']}/{pm['mqar_32']}% | N64={pm['needle_64']}%",
                flush=True,
            )
        raw.set_probe("native")

    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del model, raw, optimizers
    torch.cuda.empty_cache()

    return {
        "arm": arm_id,
        "arch": f"{n_layer}x{n_loops}",
        "ple_mode": ple_mode,
        "active_m": round(active_p / 1e6, 2),
        "table_m": round(table_p / 1e6, 2),
        "total_m": round(total_p / 1e6, 2),
        "elapsed_sec": round(elapsed, 1),
        "tok_per_sec": tps,
        "peak_gb": peak_gb,
        "matched_wall_clock": wall_snap,
        "native": native_eval,
        "probes": probes,
    }


def main() -> None:
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/ngram_ple_h1_h7")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    # A0: Looped 6x2 dense baseline
    results["A0_looped_base"] = run_arm("A0_looped_base", 6, 2, "none", device)
    t_loop_base = results["A0_looped_base"]["elapsed_sec"]

    # A1-A4: Looped 6x2 PLE variants (H1, H2, H3, H4, H6, H7)
    results["A1_looped_shared"] = run_arm("A1_looped_shared", 6, 2, "shared", device, wall_clock_target_sec=t_loop_base)
    results["A2_looped_indep_gates"] = run_arm("A2_looped_indep_gates", 6, 2, "loop_gates", device, wall_clock_target_sec=t_loop_base)
    results["A3_looped_pass1_only"] = run_arm("A3_looped_pass1_only", 6, 2, "pass1_only", device, wall_clock_target_sec=t_loop_base)
    results["A4_looped_pass2_only"] = run_arm("A4_looped_pass2_only", 6, 2, "pass2_only", device, wall_clock_target_sec=t_loop_base)

    # A5-A6: Untied 12x1 controls (H5)
    results["A5_untied_base"] = run_arm("A5_untied_base", 12, 1, "none", device)
    t_untied_base = results["A5_untied_base"]["elapsed_sec"]
    results["A6_untied_ple"] = run_arm("A6_untied_ple", 12, 1, "untied", device, wall_clock_target_sec=t_untied_base)

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[NGRAM PLE H1-H7 DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

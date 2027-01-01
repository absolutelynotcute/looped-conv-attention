#!/usr/bin/env python3
"""
Deep Scaling & Inference-Cache Validation of Blind-RNG Discovery `Q2K-Shift`:
    K_t <- K_t + alpha_h * Q_{t-1}

1. Proves exact equivalence between full-sequence forward and incremental KV-cache decoding
   with a 1-token `prev_q` buffer (0.02% cache overhead!).
2. Verifies strict causality (future token perturbation test).
3. Runs a 100% single-epoch 65.5M-token scaling curve (`micro 4x2` Looped HybridConv,
   d=384, seq_len=1024, compiled) comparing `baseline` vs pure `Q2K-Shift` (NO Diff-ReLU^2),
   logging val_loss, MQAR-8/16 (128 trials), Needle-64/256, loop2_gain, and alpha_k
   every 16.4M tokens so we can see whether the gain persists asymptotically!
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


class Q2KShiftAttention(nn.Module):
    """
    Production-clean Q2K-Shift wrapper with full incremental KV-cache + 1-token `prev_q` support.
    Supports both MHA and GQA (averages Q over query-group if n_head > n_kv_head).
    """

    def __init__(self, orig: CausalSelfAttention, init_alpha: float = 0.10):
        super().__init__()
        self.orig = orig
        self.alpha_k = nn.Parameter(torch.full((1, orig.n_kv_head, 1, 1), init_alpha))

    def forward(self, x, rope, v0=None, cache=None):
        o = self.orig
        B, T, C = x.shape
        q = o.q_proj(x).view(B, T, o.n_head, o.head_dim).transpose(1, 2)
        k = o.k_proj(x).view(B, T, o.n_kv_head, o.head_dim).transpose(1, 2)
        v = o.v_proj(x).view(B, T, o.n_kv_head, o.head_dim).transpose(1, 2)

        # Collapse Q groups if GQA so shape matches K: (B, n_kv_head, T, head_dim)
        if o.n_head != o.n_kv_head:
            q_for_k = q.view(B, o.n_kv_head, o.n_head // o.n_kv_head, T, o.head_dim).mean(dim=2)
        else:
            q_for_k = q

        incremental = cache is not None and "kv" in cache
        if incremental:
            prev_q = cache["prev_q"]  # (B, n_kv_head, 1, head_dim)
            q_prev = prev_q if T == 1 else torch.cat((prev_q, q_for_k[:, :, :-1, :]), dim=2)
        else:
            q_prev = F.pad(q_for_k[:, :, :-1, :], (0, 0, 1, 0))
        if cache is not None:
            cache["prev_q"] = q_for_k[:, :, -1:, :]

        k = k + self.alpha_k.to(k.dtype) * q_prev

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

        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if incremental:
            prev_k, prev_v = cache["kv"]
            k = torch.cat((prev_k, k), dim=2)
            v = torch.cat((prev_v, v), dim=2)
        if cache is not None:
            cache["kv"] = (k, v)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=not incremental, enable_gqa=o.n_kv_head != o.n_head
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return o.o_proj(y), v0


@torch.no_grad()
def verify_kv_cache_equivalence(device: torch.device) -> float:
    """Verify incremental decode with 1-token prev_q cache matches full-sequence forward."""
    cfg = get_model_config("micro", mixer="hybrid_conv_3_1", n_layer=4, n_loops=2, mlp_type="relu2", mlp_ratio=3.0, seq_len=128)
    model = NanoLM(cfg).to(device).eval()
    for blk in model.blocks:
        if isinstance(blk.mixer, CausalSelfAttention):
            blk.mixer = Q2KShiftAttention(blk.mixer, init_alpha=1.75).to(device)
    # Give lm_head non-zero weights so logits are non-trivial
    nn.init.normal_(model.lm_head.weight, std=0.02)

    idx = torch.randint(10, 1000, (1, 16), device=device)
    logits_full, _ = model(idx, full_logits=True)

    # Prefill first 10 tokens, then decode 6 tokens one-by-one with cache
    cache: dict = {}
    prefill_logits, _ = model(idx[:, :10], decode_cache=cache, full_logits=True)
    step_logits = [prefill_logits]
    for t in range(10, 16):
        lt, _ = model(idx[:, t : t + 1], decode_cache=cache, full_logits=True)
        step_logits.append(lt)
    logits_cached = torch.cat(step_logits, dim=1)
    max_diff = float((logits_full - logits_cached).abs().max().item())
    del model
    torch.cuda.empty_cache()
    return max_diff


@torch.no_grad()
def evaluate_checkpoint(model: NanoLM, val_loader: PackedShardLoader, device: torch.device, eval_steps: int = 32) -> dict:
    model.eval()
    val_loader.reset()
    v_losses, v1_losses = [], []
    for i in range(eval_steps):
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
        "needle_64": round(eval_needle(model, device, distractors=64, n_samples=64), 1),
        "needle_256": round(eval_needle(model, device, distractors=256, n_samples=64), 1),
    }
    model.train()
    return out


def run_scaling(label: str, use_q2k: bool, data_dir: str, max_steps: int, eval_every: int, seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = get_model_config(
        "micro", mixer="hybrid_conv_3_1", n_layer=4, n_loops=2, mlp_type="relu2", mlp_ratio=3.0, logit_softcap=30.0, seq_len=1024,
    )
    bs, ga = 4, 4  # 16,384 tok/step -> 4000 steps = 65.54M single-epoch tokens
    train_loader = PackedShardLoader(data_dir, "train", bs, cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader(data_dir, "val", bs, cfg.seq_len, seed=seed + 1)

    raw = NanoLM(cfg).to(device)
    if use_q2k:
        for blk in raw.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = Q2KShiftAttention(blk.mixer, init_alpha=0.10).to(device)

    ok, cdiff = check_strict_causality(raw, device)
    assert ok, f"CAUSAL LEAK in {label}: {cdiff}"

    model = torch.compile(raw)
    optimizers = build_optimizers(
        raw, muon_lr=0.045, muon_momentum=0.85, emb_lr=0.02, head_lr=0.008, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    # Compile warmup excluded from timer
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
    t_train_total = 0.0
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
            t_train_total += time.perf_counter() - t_seg
            tok_m = round((step * bs * ga * cfg.seq_len) / 1e6, 2)
            tps = round((step * bs * ga * cfg.seq_len) / max(t_train_total, 1e-3), 0)
            m = evaluate_checkpoint(raw, val_loader, device, eval_steps=32)
            m.update({"step": step, "tokens_m": tok_m, "train_sec": round(t_train_total, 1), "tok_per_sec": tps})
            if use_q2k:
                m["alpha_k"] = [
                    [round(float(v), 3) for v in blk.mixer.alpha_k.view(-1).tolist()]
                    for blk in raw.blocks if isinstance(blk.mixer, Q2KShiftAttention)
                ]
            curve.append(m)
            print(
                f"  [{label}] step={step:4d} ({tok_m:5.1f}M tok, {tps:6.0f} tok/s) "
                f"val={m['val_loss']:.4f} M8={m['mqar_8']:4.1f}% M16={m['mqar_16']:4.1f}% "
                f"N64={m['needle_64']:4.1f}% N256={m['needle_256']:4.1f}% L2={m['loop2_gain']:+.3f}",
                flush=True,
            )
            t_seg = time.perf_counter()

    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del model, raw, optimizers
    torch.cuda.empty_cache()
    return {"label": label, "use_q2k": use_q2k, "vram_gb": peak_gb, "curve": curve}


def main() -> None:
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("=== 1. Verifying Incremental KV-Cache + prev_q Equivalence ===", flush=True)
    cache_diff = verify_kv_cache_equivalence(device)
    print(f"    KV-Cache max |full - cached| logit diff = {cache_diff:.2e} ({'PASS' if cache_diff < 2e-3 else 'FAIL'})", flush=True)
    assert cache_diff < 2e-3, f"KV-cache mismatch: {cache_diff}"

    print("\n=== 2. Single-Epoch 65.5M-Token Scaling Curve (micro 4x2 Looped HybridConv) ===", flush=True)
    base = run_scaling("baseline", False, "data/climbmix_100m", max_steps=4000, eval_every=1000, seed=42, device=device)
    q2k = run_scaling("q2k_shift", True, "data/climbmix_100m", max_steps=4000, eval_every=1000, seed=42, device=device)

    print("\n" + "=" * 112)
    print(f"{'Tokens':>8} | {'Base Val':>8} {'Q2K Val':>8} {'ΔVal':>8} | {'Base M8/M16':>12} {'Q2K M8/M16':>12} | {'Base N64/256':>12} {'Q2K N64/256':>12}")
    print("-" * 112)
    for b, q in zip(base["curve"], q2k["curve"]):
        print(
            f"{b['tokens_m']:6.1f}M | {b['val_loss']:8.4f} {q['val_loss']:8.4f} {q['val_loss']-b['val_loss']:+8.4f} | "
            f"{b['mqar_8']:5.1f}/{b['mqar_16']:<5.1f}% {q['mqar_8']:5.1f}/{q['mqar_16']:<5.1f}% | "
            f"{b['needle_64']:5.1f}/{b['needle_256']:<5.1f}% {q['needle_64']:5.1f}/{q['needle_256']:<5.1f}%"
        )
    print("=" * 112)
    print(f"Final learned Q2K alpha_k per head: {q2k['curve'][-1]['alpha_k']}")

    out = {"kv_cache_max_diff": cache_diff, "baseline": base, "q2k_shift": q2k}
    Path("runs/evo_controls/validate_q2k_scaling_65m.json").write_text(json.dumps(out, indent=2))
    print("Saved runs/evo_controls/validate_q2k_scaling_65m.json", flush=True)


if __name__ == "__main__":
    main()

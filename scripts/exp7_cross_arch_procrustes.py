#!/usr/bin/env python3
"""WAVE 2 - EXP 7: Cross-Architecture Universality of Zero-Shot Procrustes Recurrence.

Tests whether our closed-form Ridge/Procrustes bridge alignment (which beat Base 24L
zero-shot on 10/10 non-embedding blocks in LiquidAI/LFM3-1.7B-Base) is a UNIVERSAL
geometric property of pretrained LLMs — or unique to Conv+Sliding+Global tri-hybrids!

Evaluates TWO pure-Transformer architectures already cached locally (0 download time):
  1. Qwen/Qwen3-1.7B (28 layers, pure GQA Transformer, same 1.7B scale as LFM3)
  2. HuggingFaceTB/SmolLM3-3B (36 layers, pure Transformer with NoPE/RoPE hybrid, 3B)

For each model, sweeps contiguous middle/late blocks [start, end) and measures:
  - cos(H_{end-1}, H_{start-1}) before -> after closed-form Ridge/Procrustes bridge
  - R^2 of linear alignment
  - Zero-shot SFT val loss: Base vs Naive Loop (g=0.25) vs Procrustes Loop (g=0.25)
    using forward-hook-free clean layer replay!
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutputWithPast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_lfm3_lua import build_sft_rows, collate_sft, eval_sft_loss


@torch.no_grad()
def fit_bridge_generic(model, rows, pad_id: int, device, start_layer: int, end_layer: int, ridge: float = 1e-2):
    core = model.model
    h_pre_list, h_mid_list = [], []

    def hook_pre(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        h_pre_list.append(t.detach().float().reshape(-1, t.size(-1)).cpu())

    def hook_mid(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        h_mid_list.append(t.detach().float().reshape(-1, t.size(-1)).cpu())

    h1 = core.layers[start_layer - 1].register_forward_hook(hook_pre)
    h2 = core.layers[end_layer - 1].register_forward_hook(hook_mid)

    model.eval()
    for i in range(0, min(160, len(rows)), 4):
        x, _ = collate_sft(rows[i : i + 4], pad_id, device)
        model(input_ids=x, use_cache=False)

    h1.remove()
    h2.remove()

    Y = torch.cat(h_pre_list, dim=0).to(device)
    X = torch.cat(h_mid_list, dim=0).to(device)
    if X.size(0) > 24000:
        idx = torch.randperm(X.size(0), device=device)[:24000]
        X, Y = X[idx], Y[idx]

    D = X.size(1)
    cos_before = F.cosine_similarity(X, Y, dim=-1).mean().item()
    ones = torch.ones((X.size(0), 1), device=device, dtype=torch.float32)
    Xb = torch.cat([X, ones], dim=1)
    XtX = Xb.T @ Xb
    reg = torch.eye(D + 1, device=device, dtype=torch.float32) * ridge * (X.size(0) / D)
    reg[-1, -1] = 0.0
    W_full = torch.linalg.solve(XtX + reg, Xb.T @ Y)
    W = W_full[:-1, :].T.contiguous()
    b = W_full[-1, :].contiguous()
    pred = X @ W.T + b
    cos_after = F.cosine_similarity(pred, Y, dim=-1).mean().item()
    r2 = 1.0 - ((Y - pred).pow(2).sum() / (Y - Y.mean(dim=0, keepdim=True)).pow(2).sum()).item()
    return W, b, {"cos_before": round(cos_before, 4), "cos_after": round(cos_after, 4), "r2": round(r2, 4)}


@torch.no_grad()
def eval_looped_generic_vloss(model, rows, pad_id: int, device, W: torch.Tensor, b: torch.Tensor, start_layer: int, end_layer: int, gate: float = 0.25) -> float:
    """Zero-dependency hook-based loop replay for ANY standard HF Transformer (Qwen3, SmolLM3, Llama, etc.).

    Uses a clean forward pre-hook on `layers[end_layer]` (or `norm` if end_layer == num_layers)
    WAIT: even simpler — we record the exact kwargs passed into `layers[start_layer]` during
    Pass 1 via a forward_pre_hook(with_kwargs=True), then when `layers[end_layer - 1]` finishes,
    a forward_hook replays `layers[start_layer..end_layer-1]` on `h1 @ W.T + b` using those exact
    captured kwargs (masks, RoPE cos/sin, etc.) and returns `h1 + gate * (h2 - h1)`!
    Works identically on Qwen3, SmolLM3, Llama, Gemma, Mistral with ZERO model-specific code!
    """
    core = model.model
    W_bf = W.to(device=device, dtype=next(core.parameters()).dtype)
    b_bf = b.to(device=device, dtype=next(core.parameters()).dtype)
    saved_kwargs = {}
    replaying = [False]

    def pre_hook(_mod, _args, kwargs):
        if not replaying[0]:
            saved_kwargs.clear()
            saved_kwargs.update(kwargs)

    def post_hook(_mod, _args, out):
        if replaying[0]:
            return out
        replaying[0] = True
        try:
            is_tup = isinstance(out, tuple)
            h1 = out[0] if is_tup else out
            h2 = F.linear(h1, W_bf, b_bf)
            for i in range(start_layer, end_layer):
                lo = core.layers[i](h2, **saved_kwargs)
                h2 = lo[0] if isinstance(lo, tuple) else lo
            h_new = h1 + gate * (h2 - h1)
            return (h_new,) + out[1:] if is_tup else h_new
        finally:
            replaying[0] = False

    h_pre = core.layers[start_layer].register_forward_pre_hook(pre_hook, with_kwargs=True)
    h_post = core.layers[end_layer - 1].register_forward_hook(post_hook)
    try:
        return eval_sft_loss(model, rows, pad_id, device)
    finally:
        h_pre.remove()
        h_post.remove()


def test_model(model_id: str, blocks: list[tuple[int, int]], device) -> dict:
    print(f"\n=== Testing Cross-Arch Procrustes Universality: {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    model.eval()
    base_vl = eval_sft_loss(model, sft_val, pad_id, device)
    n_layers = len(model.model.layers)
    d = model.config.hidden_size
    print(f"[{model_id}] layers={n_layers} hidden={d} | Base val_loss = {base_vl:.4f}", flush=True)

    eye = torch.eye(d, device=device, dtype=torch.float32)
    zeros = torch.zeros(d, device=device, dtype=torch.float32)
    rows_out = []
    for s, e in blocks:
        W, b, stats = fit_bridge_generic(model, sft_train, pad_id, device, s, e, ridge=1e-2)
        naive_vl = eval_looped_generic_vloss(model, sft_val, pad_id, device, eye, zeros, s, e, gate=0.25)
        proc_vl = eval_looped_generic_vloss(model, sft_val, pad_id, device, W, b, s, e, gate=0.25)
        row = {
            "block": f"[{s},{e})",
            "width": e - s,
            **stats,
            "naive_vloss": round(naive_vl, 4),
            "procrustes_vloss": round(proc_vl, 4),
            "delta_vs_base": round(proc_vl - base_vl, 4),
            "delta_vs_naive": round(proc_vl - naive_vl, 4),
        }
        rows_out.append(row)
        print(
            f"  [{s:2d},{e:2d}) | cos {stats['cos_before']:.3f}->{stats['cos_after']:.3f} R2={stats['r2']:.3f} "
            f"| naive={naive_vl:.4f} | procrustes={proc_vl:.4f} (vs_base={proc_vl - base_vl:+.4f}, vs_naive={proc_vl - naive_vl:+.4f})",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {"model_id": model_id, "num_layers": n_layers, "hidden_size": d, "base_vloss": round(base_vl, 4), "blocks": rows_out}


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp7_cross_arch_procrustes")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    # 1. Qwen3-1.7B (28 layers, pure GQA Transformer)
    results.append(test_model("Qwen/Qwen3-1.7B", [(4, 12), (8, 16), (10, 18), (12, 20), (16, 24), (8, 20)], device))
    # 2. SmolLM3-3B (36 layers, pure Transformer)
    results.append(test_model("HuggingFaceTB/SmolLM3-3B", [(6, 14), (10, 18), (14, 22), (18, 26), (22, 30), (12, 24)], device))

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[EXP7 DONE]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

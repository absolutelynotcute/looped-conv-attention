#!/usr/bin/env python3
"""Bonus 1A (Fixed): True Zero-Shot Procrustes Block-Placement Heatmap on LFM3-1.7B-Base.

Fixes the double-transpose bug (fit_procrustes_ridge_bridge already returns W in nn.Linear
(out, in) layout) and properly hooks embed_tokens when start_layer == 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exp1_lfm3_procrustes_loop import attach_bridged_loop
from train_lfm3_lua import build_sft_rows, collate_sft, eval_sft_loss, preflight


@torch.no_grad()
def fit_bridge_any_block(model, rows, pad_id: int, device, start_layer: int, end_layer: int, ridge: float = 1e-2):
    core = model.model
    h_pre_list, h_mid_list = [], []

    def hook_pre(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        h_pre_list.append(t.detach().float().reshape(-1, t.size(-1)).cpu())

    def hook_mid(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        h_mid_list.append(t.detach().float().reshape(-1, t.size(-1)).cpu())

    h1 = core.embed_tokens.register_forward_hook(hook_pre) if start_layer == 0 else core.layers[start_layer - 1].register_forward_hook(hook_pre)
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
    W = W_full[:-1, :].T.contiguous()  # (D, D) for nn.Linear
    b = W_full[-1, :].contiguous()
    pred = X @ W.T + b
    cos_after = F.cosine_similarity(pred, Y, dim=-1).mean().item()
    r2 = 1.0 - ((Y - pred).pow(2).sum() / (Y - Y.mean(dim=0, keepdim=True)).pow(2).sum()).item()
    return W, b, {"cos_before": round(cos_before, 4), "cos_after": round(cos_after, 4), "r2": round(r2, 4)}


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus1_procrustes_anatomy")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    base_model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B-Base", dtype=torch.bfloat16).to(device)
    orig_forward = base_model.model.forward
    base_vloss = eval_sft_loss(base_model, sft_val, tok.eos_token_id, device)
    print(f"[Heatmap] Base 24L val_loss = {base_vloss:.4f}", flush=True)

    blocks = [
        (0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24),
        (0, 8), (4, 12), (8, 16), (12, 20), (16, 24), (6, 18),
    ]
    d = base_model.config.hidden_size
    eye = torch.eye(d, device=device, dtype=torch.float32)
    zeros = torch.zeros(d, device=device, dtype=torch.float32)

    heatmap = []
    for s, e in blocks:
        base_model.model.forward = orig_forward
        W, b, stats = fit_bridge_any_block(base_model, sft_train, tok.eos_token_id, device, s, e, ridge=1e-2)
        pat = "".join(base_model.config.layer_types[i][0].upper() for i in range(s, e))

        attach_bridged_loop(base_model, eye, zeros, s, e, init_gate=0.25)
        naive_vl = eval_sft_loss(base_model, sft_val, tok.eos_token_id, device)

        attach_bridged_loop(base_model, W, b, s, e, init_gate=0.25)
        proc_vl = eval_sft_loss(base_model, sft_val, tok.eos_token_id, device)

        row = {
            "block": f"[{s},{e})",
            "width": e - s,
            "pattern": pat,
            "cos_before": stats["cos_before"],
            "cos_after": stats["cos_after"],
            "r2": stats["r2"],
            "naive_vloss": round(naive_vl, 4),
            "procrustes_vloss": round(proc_vl, 4),
            "delta_vs_base": round(proc_vl - base_vloss, 4),
            "delta_vs_naive": round(proc_vl - naive_vl, 4),
        }
        heatmap.append(row)
        print(
            f"  [{s:2d},{e:2d}) ({pat:12s}) | cos {stats['cos_before']:.3f}->{stats['cos_after']:.3f} R2={stats['r2']:.3f} "
            f"| naive={naive_vl:.4f} | procrustes={proc_vl:.4f} (vs_base={proc_vl - base_vloss:+.4f}, vs_naive={proc_vl - naive_vl:+.4f})",
            flush=True,
        )

    (out_dir / "heatmap_fixed.json").write_text(json.dumps({"base_24L_vloss": round(base_vloss, 4), "heatmap": heatmap}, indent=2), encoding="utf-8")
    print("[BONUS 1A FIXED DONE]", flush=True)


if __name__ == "__main__":
    main()

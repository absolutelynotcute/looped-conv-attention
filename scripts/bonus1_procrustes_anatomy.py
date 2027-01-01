#!/usr/bin/env python3
"""Bonus 1: Anatomy of Procrustes-Bridged Recurrence in LFM3-1.7B.

Part A (Zero-Shot Block-Placement Map):
  On raw LiquidAI/LFM3-1.7B-Base (ZERO gradient updates), sweep 11 contiguous
  loop blocks [start, end) across the 24-layer tri-hybrid. For each block:
    - Fit closed-form Ridge/Procrustes bridge H_{end-1} -> H_{start-1}
    - Measure cos(before -> after), R^2
    - Measure zero-shot SFT val loss for Naive Loop (g=0.25) vs Procrustes Loop (g=0.25)
      compared to Base 24L.

Part B (Causal Ablation & Test-Time Compute Extrapolation on Exp 1's Champion):
  Load exp1_procrustes_loop/best_model + bridge_adapter.pt and evaluate on all
  137 unseen Lua 5.5 tasks (K=8, temp=0.7, seed=43) with NO retraining across:
    - 0 loops (gate=0.0, 24L causal ablation)
    - 1 loop  (gate=trained 0.2333, 32L)
    - 1 loop  (gate=0.40, amplified 32L)
    - 2 loops (gate=trained, 40L test-time extrapolation)
    - 3 loops (gate=trained, 48L test-time extrapolation)
"""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import BaseModelOutputWithPast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_lfm3_lua import evaluate_tasks
from exp1_lfm3_procrustes_loop import fit_procrustes_ridge_bridge
from train_lfm3_lua import build_sft_rows, eval_sft_loss, preflight


def install_multi_loop_procrustes(
    causal_lm: nn.Module,
    W: torch.Tensor,
    b: torch.Tensor,
    loop_start: int = 8,
    loop_end: int = 16,
    num_extra_passes: int = 1,
    gate_val: float = 0.25,
) -> nn.Module:
    core = causal_lm.model
    d = core.config.hidden_size
    bridge = nn.Linear(d, d, bias=True, device=W.device, dtype=torch.float32)
    with torch.no_grad():
        bridge.weight.copy_(W.T)
        bridge.bias.copy_(b)
    core.loop_bridge = bridge
    core.loop_start = loop_start
    core.loop_end = loop_end
    core.num_extra_passes = num_extra_passes
    core.loop_gate = nn.Parameter(
        torch.tensor(float(torch.atanh(torch.tensor(max(-0.99, min(0.99, gate_val))))), dtype=torch.float32, device=W.device)
    )

    def _multi_loop_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None, cache_position=None, **kwargs):
        cache = past_key_values if past_key_values is not None else kwargs.pop("cache", None)
        kwargs.pop("cache", None)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        extra_caches = []
        if cache is not None:
            extra_caches = getattr(cache, "_extra_loop_caches", None)
            if extra_caches is None or len(extra_caches) < self.num_extra_passes:
                extra_caches = [DynamicCache(config=self.config) for _ in range(max(1, self.num_extra_passes))]
                cache._extra_loop_caches = extra_caches

        if position_ids is None:
            past_seen = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen).unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mk = dict(config=self.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask, cache=cache, position_ids=position_ids)
            fns = {
                "full_attention": lambda: create_causal_mask(**mk),
                "sliding_attention": lambda: create_sliding_window_causal_mask(**mk),
                "conv": lambda: create_recurrent_attention_mask(**mk),
            }
            causal_mask_mapping = {lt: fns[lt]() for lt in set(self.config.layer_types)}

        hidden_states = inputs_embeds
        pos_embs = {lt: self.rotary_emb(hidden_states, position_ids=position_ids, layer_type=lt) for lt in self.rotary_emb.layer_types}
        layers = self.layers[: self.config.num_hidden_layers]

        for i in range(0, self.loop_start):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)
        for i in range(self.loop_start, self.loop_end):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)

        gate = torch.tanh(self.loop_gate).to(hidden_states.dtype)
        for p in range(self.num_extra_passes):
            if float(gate.item()) == 0.0:
                break
            h_prev = hidden_states
            h_in = self.loop_bridge(h_prev.to(self.loop_bridge.weight.dtype)).to(h_prev.dtype)
            ec = extra_caches[p] if cache is not None else None
            for i in range(self.loop_start, self.loop_end):
                lt = self.config.layer_types[i]
                h_in = layers[i](h_in, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=ec, **kwargs)
            hidden_states = h_prev + gate * (h_in - h_prev)

        for i in range(self.loop_end, len(layers)):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)

        hidden_states = self.embedding_norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    core.forward = types.MethodType(_multi_loop_forward, core)
    return causal_lm


def main() -> None:
    preflight()
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus1_procrustes_anatomy")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    # ============================================================
    # PART A: Zero-shot block-placement map on Base LFM3-1.7B-Base
    # ============================================================
    print("=== PART A: Zero-Shot Procrustes Block-Placement Map ===", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B-Base", dtype=torch.bfloat16).to(device)
    orig_forward = base_model.model.forward
    base_vloss = eval_sft_loss(base_model, sft_val, tok.eos_token_id, device)
    print(f"[Part A] Base 24L val_loss = {base_vloss:.4f}", flush=True)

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
        W, b, stats = fit_procrustes_ridge_bridge(base_model, sft_train, tok.eos_token_id, device, s, e, ridge=1e-2)
        layer_pat = [base_model.config.layer_types[i][0].upper() for i in range(s, e)]

        # Naive loop (identity bridge, g=0.25)
        install_multi_loop_procrustes(base_model, eye, zeros, s, e, num_extra_passes=1, gate_val=0.25)
        naive_vl = eval_sft_loss(base_model, sft_val, tok.eos_token_id, device)

        # Procrustes-bridged loop (g=0.25)
        install_multi_loop_procrustes(base_model, W, b, s, e, num_extra_passes=1, gate_val=0.25)
        proc_vl = eval_sft_loss(base_model, sft_val, tok.eos_token_id, device)

        row = {
            "block": f"[{s},{e})",
            "width": e - s,
            "pattern": "".join(layer_pat),
            "cos_before": stats["cos_before"],
            "cos_after": stats["cos_after"],
            "r2": stats["r2"],
            "naive_vloss": round(naive_vl, 4),
            "procrustes_vloss": round(proc_vl, 4),
            "delta_vs_base": round(proc_vl - base_vloss, 4),
        }
        heatmap.append(row)
        print(
            f"  block [{s:2d},{e:2d}) ({''.join(layer_pat):12s}) | cos {stats['cos_before']:.3f}->{stats['cos_after']:.3f} (R2={stats['r2']:.3f}) "
            f"| naive={naive_vl:.4f} | procrustes={proc_vl:.4f} (delta={proc_vl - base_vloss:+.4f})",
            flush=True,
        )

    del base_model
    torch.cuda.empty_cache()

    # ============================================================
    # PART B: Causal Ablation & Test-Time Compute Depth Sweep on Exp 1
    # ============================================================
    print("\n=== PART B: Causal Ablation & Test-Time Depth Sweep (Exp 1 Checkpoint) ===", flush=True)
    exp1_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp1_procrustes_loop/best_model")
    model = AutoModelForCausalLM.from_pretrained(str(exp1_dir), dtype=torch.bfloat16).to(device)
    adapter = torch.load(exp1_dir / "bridge_adapter.pt", map_location=device)
    W_trained = adapter["loop_bridge"]["weight"].T.float().to(device)
    b_trained = adapter["loop_bridge"]["bias"].float().to(device)
    trained_gate = float(torch.tanh(adapter["loop_gate"]).item())

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]

    configs = [
        ("0_loops_24L_ablation", 0, 0.0),
        ("1_loop_32L_trained", 1, trained_gate),
        ("1_loop_32L_gate040", 1, 0.40),
        ("2_loops_40L_extrap", 2, trained_gate),
        ("3_loops_48L_extrap", 3, trained_gate),
    ]
    sweep_results = []
    for name, n_extra, gval in configs:
        install_multi_loop_procrustes(model, W_trained, b_trained, 8, 16, num_extra_passes=n_extra, gate_val=gval)
        ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
        rec = {"config": name, "extra_passes": n_extra, "exec_layers": 24 + 8 * n_extra, "gate": round(gval, 4), **{k: v for k, v in ev.items() if k != "per_task"}}
        sweep_results.append(rec)
        print(
            f"[Part B] {name:22s} ({24+8*n_extra}L, g={gval:.4f}) -> "
            f"compile={ev['compiled']:.2f}% pass@1={ev['pass_at_1']:.2f}% pass@8={ev['pass_at_k']:.2f}% ({ev['solved_tasks']}/137)",
            flush=True,
        )

    summary = {"base_24L_vloss": round(base_vloss, 4), "part_a_heatmap": heatmap, "part_b_depth_sweep": sweep_results}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[BONUS 1 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

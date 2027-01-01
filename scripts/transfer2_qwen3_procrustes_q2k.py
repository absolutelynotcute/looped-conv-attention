#!/usr/bin/env python3
"""TRANSFER 2: Pure-Transformer 1.7B Transfer — `Qwen/Qwen3-1.7B` Baseline (28L) vs.
`Qwen3-1.7B + Procrustes Loop [16,24) (36L) + q2k_half_lowfreq_post` (all 28 Attention layers).

Tests BOTH discoveries together on a pure GQA Transformer (where `black` saw 4x larger
Q2K-Shift gains and Exp 7 saw -0.0124 zero-shot Procrustes gain on [16,24)):
  - Arm A: Standard 28L Qwen/Qwen3-1.7B -> 3-epoch Lua SFT -> 137-task eval (K=8, temp=0.7)
  - Arm B: 36L Procrustes [16,24) + zero-init `q2k_half_lowfreq_post` (112 scalars)
           -> exact same 3-epoch Lua SFT -> 137-task eval (K=8, temp=0.7)
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_lfm3_lua import evaluate_tasks
from exp7_cross_arch_procrustes import fit_bridge_generic
from train_lfm3_lua import build_sft_rows, collate_sft, eval_sft_loss, preflight
from trans1.q2k_retrofit import retrofit_q2k_qwen3


def attach_qwen3_procrustes_loop(
    causal_lm: nn.Module,
    W: torch.Tensor,
    b: torch.Tensor,
    start_layer: int = 16,
    end_layer: int = 24,
    init_gate: float = 0.25,
) -> nn.Module:
    """Attach Procrustes-bridged Pass 2 to Qwen3Model with dedicated Pass-2 DynamicCache."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    core = causal_lm.model
    device = next(core.parameters()).device
    dtype = next(core.parameters()).dtype
    d = core.config.hidden_size

    core.loop_start = start_layer
    core.loop_end = end_layer
    core.loop_gate = nn.Parameter(torch.full((1,), float(init_gate), device=device, dtype=torch.float32))
    core.loop_bridge = nn.Linear(d, d, bias=True, device=device, dtype=dtype)
    with torch.no_grad():
        core.loop_bridge.weight.copy_(W.to(device=device, dtype=dtype))
        core.loop_bridge.bias.copy_(b.to(device=device, dtype=dtype))

    def _qwen3_bridged_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        cache = past_key_values if past_key_values is not None else kwargs.pop("cache", None)
        kwargs.pop("cache", None)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        loop2_cache = None
        if cache is not None:
            loop2_cache = getattr(cache, "_loop2_cache", None)
            if loop2_cache is None:
                loop2_cache = DynamicCache(config=self.config)
                cache._loop2_cache = loop2_cache

        if cache_position is None:
            past_seen = cache.get_seq_length() if cache is not None else 0
            cache_position = torch.arange(past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mk = dict(config=self.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask, cache=cache, position_ids=position_ids)
            causal_mask_mapping = {"full_attention": create_causal_mask(**mk)}
            if getattr(self, "has_sliding_layers", False):
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mk)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        layers = self.layers[: self.config.num_hidden_layers]

        def _run_layer(layer, hs, c):
            lt = getattr(layer, "attention_type", "full_attention")
            return layer(
                hs,
                attention_mask=causal_mask_mapping.get(lt, causal_mask_mapping["full_attention"]),
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=c,
                use_cache=use_cache,
                **kwargs,
            )

        for i in range(0, self.loop_start):
            hidden_states = _run_layer(layers[i], hidden_states, cache)
        for i in range(self.loop_start, self.loop_end):
            hidden_states = _run_layer(layers[i], hidden_states, cache)

        h1 = hidden_states
        h2 = self.loop_bridge(h1.to(self.loop_bridge.weight.dtype)).to(h1.dtype)
        for i in range(self.loop_start, self.loop_end):
            h2 = _run_layer(layers[i], h2, loop2_cache)
        gate = torch.tanh(self.loop_gate).to(h1.dtype)
        hidden_states = h1 + gate * (h2 - h1)

        for i in range(self.loop_end, len(layers)):
            hidden_states = _run_layer(layers[i], hidden_states, cache)

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    core.forward = types.MethodType(_qwen3_bridged_forward, core)
    return causal_lm


def train_and_eval_arm(arm: str, tok, sft_train, sft_val, val_tasks, device) -> dict:
    print(f"\n=== Transfer 2: Qwen3-1.7B Arm = {arm} ===", flush=True)
    torch.manual_seed(42)
    rng = random.Random(42)
    pad_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16).to(device)

    bridge_stats = None
    q2k_params: list[nn.Parameter] = []
    step0_vl = eval_sft_loss(model, sft_val, pad_id, device)
    step0_loop_vl = step0_vl

    if arm == "procrustes_q2k":
        W, b, bridge_stats = fit_bridge_generic(model, sft_train, pad_id, device, 16, 24, ridge=1e-2)
        attach_qwen3_procrustes_loop(model, W, b, 16, 24, init_gate=0.25)
        q2k_params = retrofit_q2k_qwen3(model, init_alpha=0.0)
        step0_loop_vl = eval_sft_loss(model, sft_val, pad_id, device)
        print(f"[Qwen3 {arm}] Step-0 Base={step0_vl:.4f} -> Procrustes+Q2K={step0_loop_vl:.4f} ({len(q2k_params)} attn layers patched)", flush=True)
    else:
        print(f"[Qwen3 {arm}] Step-0 Base={step0_vl:.4f}", flush=True)

    model.gradient_checkpointing_enable()
    bridge_names = {"model.loop_gate", "model.loop_bridge.weight", "model.loop_bridge.bias"}
    q2k_ids = {id(p) for p in q2k_params}
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names and id(p) not in q2k_ids]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]

    groups = [{"params": base_p, "lr": 2e-5, "weight_decay": 0.01}]
    if br_p:
        groups.append({"params": br_p, "lr": 5e-4, "weight_decay": 0.01})
    if q2k_params:
        groups.append({"params": q2k_params, "lr": 5e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    base_lrs = [g["lr"] for g in groups]

    mb, accum = 2, 4
    eff_bs = mb * accum
    steps_per_ep = len(sft_train) // eff_bs
    total_steps = steps_per_ep * 3
    best_vloss = float("inf")
    best_sd = None
    gstep = 0

    for ep in range(1, 4):
        rng.shuffle(sft_train)
        model.train()
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_steps)
            mult = min(1.0, gstep / 15.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * mult
            opt.zero_grad(set_to_none=True)
            for mi in range(accum):
                x, y = collate_sft(sft_train[s * eff_bs + mi * mb : s * eff_bs + (mi + 1) * mb], pad_id, device)
                out = model(input_ids=x, use_cache=False)
                loss = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), y.view(-1), ignore_index=-100)
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vl = eval_sft_loss(model, sft_val, pad_id, device)
        extra = ""
        if arm == "procrustes_q2k":
            gv = torch.tanh(model.model.loop_gate).item()
            av = torch.cat([p.detach().float().view(-1) for p in q2k_params])
            extra = f" | tanh(gate)={gv:.4f} | q2k_abs_mean={av.abs().mean().item():.4f} max={av.abs().max().item():.4f}"
        print(f"[Qwen3 {arm}] ep {ep}/3 val_loss={vl:.4f}{extra}", flush=True)
        if vl < best_vloss:
            best_vloss = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    del best_sd, opt
    torch.cuda.empty_cache()

    ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
    ev_clean = {k: v for k, v in ev.items() if k != "per_task"}
    print(f"[Qwen3 {arm} EVAL]", json.dumps(ev_clean), flush=True)

    rec = {
        "arm": arm,
        "step0_base_vloss": round(step0_vl, 4),
        "step0_patched_vloss": round(step0_loop_vl, 4),
        "best_sft_vloss": round(best_vloss, 4),
        "bridge_fit": bridge_stats,
        "eval_137": ev_clean,
    }
    if q2k_params:
        av = torch.cat([p.detach().float().view(-1) for p in q2k_params])
        rec["final_tanh_gate"] = round(torch.tanh(model.model.loop_gate).item(), 4)
        rec["final_q2k_stats"] = {
            "count": int(av.numel()),
            "mean": round(av.mean().item(), 4),
            "abs_mean": round(av.abs().mean().item(), 4),
            "max_abs": round(av.abs().max().item(), 4),
        }
    del model
    torch.cuda.empty_cache()
    return rec


def main() -> None:
    preflight()
    device = torch.device("cuda")
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/transfer2_qwen3_procrustes_q2k")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)
    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]

    res_base = train_and_eval_arm("baseline_28L", tok, sft_train, sft_val, val_tasks, device)
    res_proc = train_and_eval_arm("procrustes_q2k", tok, sft_train, sft_val, val_tasks, device)

    summary = {"exp": "transfer2_qwen3_1.7B_procrustes_q2k", "baseline_28L": res_base, "procrustes_36L_q2k": res_proc}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[TRANSFER 2 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

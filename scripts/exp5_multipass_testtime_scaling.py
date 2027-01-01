#!/usr/bin/env python3
"""WAVE 2 - EXP 5: Stochastic-Depth Multi-Pass Procrustes Recurrence (24L -> 32L -> 40L -> 48L).

Bonus 1B showed that Exp 1 (trained only with 1 extra pass = 32L) degraded at 40L/48L
because the model never saw multi-pass hidden states during training.

Here we start from our Bonus 2 champion (`bonus2_procrustes_self_repair/best_model`,
54.38% pass@1 / 79.56% pass@8) and unlock TRUE variable test-time compute:
  1. Add a tiny per-pass step embedding `pass_emb` (4 x 2048 = 8,192 params, zero-init)
     and per-pass learnable gates `pass_gates` (initialized to 0.233 for pass 1, 0.15 for
     pass 2, 0.10 for pass 3) so layers 8..15 know WHICH thinking pass they are executing.
  2. Train 2 epochs of gentle multi-pass SFT on clean Lua SFT rows (data/flash-short/sft.jsonl)
     sampling K ~ Uniform({0, 1, 2, 3}) extra passes per micro-batch!
  3. Evaluate the EXACT SAME checkpoint at K=0 (24L), K=1 (32L), K=2 (40L), K=3 (48L)
     on all 137 unseen Lua 5.5 tasks (K=8, temp=0.7, seed=43) to test whether accuracy
     scales monotonically with test-time latent compute!
"""
from __future__ import annotations

import json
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
from train_lfm3_lua import build_sft_rows, collate_sft, eval_sft_loss, preflight


def install_variable_multipass_procrustes(
    causal_lm: nn.Module,
    W: torch.Tensor,
    b: torch.Tensor,
    loop_start: int = 8,
    loop_end: int = 16,
    max_extra_passes: int = 3,
    init_gates: tuple[float, ...] = (0.233, 0.15, 0.10),
) -> nn.Module:
    core = causal_lm.model
    device = next(core.parameters()).device
    dtype = next(core.parameters()).dtype
    d = core.config.hidden_size

    bridge = nn.Linear(d, d, bias=True, device=device, dtype=dtype)
    with torch.no_grad():
        bridge.weight.copy_(W.to(device=device, dtype=dtype))
        bridge.bias.copy_(b.to(device=device, dtype=dtype))
    core.loop_bridge = bridge
    core.loop_start = loop_start
    core.loop_end = loop_end
    core.active_extra_passes = 1

    # Tiny zero-init per-pass step embedding so layers 8..15 know which pass they're on
    core.pass_emb = nn.Parameter(torch.zeros((max_extra_passes, d), device=device, dtype=torch.float32))
    raw_gates = [float(torch.atanh(torch.tensor(g))) for g in init_gates]
    core.pass_gates = nn.Parameter(torch.tensor(raw_gates, device=device, dtype=torch.float32))

    def _var_multipass_forward(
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

        n_extra = int(self.active_extra_passes)
        extra_caches = []
        if cache is not None and n_extra > 0:
            extra_caches = getattr(cache, "_extra_loop_caches", None)
            if extra_caches is None or len(extra_caches) < n_extra:
                extra_caches = [DynamicCache(config=self.config) for _ in range(n_extra)]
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

        for p in range(n_extra):
            h_prev = hidden_states
            h_in = self.loop_bridge(h_prev.to(self.loop_bridge.weight.dtype)).to(h_prev.dtype)
            h_in = h_in + self.pass_emb[p].to(h_prev.dtype)
            ec = extra_caches[p] if cache is not None else None
            for i in range(self.loop_start, self.loop_end):
                lt = self.config.layer_types[i]
                h_in = layers[i](h_in, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=ec, **kwargs)
            g = torch.tanh(self.pass_gates[p]).to(h_prev.dtype)
            hidden_states = h_prev + g * (h_in - h_prev)

        for i in range(self.loop_end, len(layers)):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)

        hidden_states = self.embedding_norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    core.forward = types.MethodType(_var_multipass_forward, core)
    return causal_lm


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp5_multipass_scaling")
    out_dir.mkdir(parents=True, exist_ok=True)

    b2_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus2_procrustes_self_repair/best_model")
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained(str(b2_dir), dtype=torch.bfloat16).to(device)
    adapter = torch.load(b2_dir / "bridge_adapter.pt", map_location=device)
    install_variable_multipass_procrustes(
        model,
        adapter["loop_bridge"]["weight"].to(device),
        adapter["loop_bridge"]["bias"].to(device),
        loop_start=8,
        loop_end=16,
        max_extra_passes=3,
        init_gates=(float(torch.tanh(adapter["loop_gate"]).item()), 0.15, 0.10),
    )

    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    print("[Exp5] Zero-shot val_loss across K=0..3 BEFORE multi-pass training:", flush=True)
    vloss_before = {}
    for k in range(4):
        model.model.active_extra_passes = k
        vl = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
        vloss_before[f"K{k}_{24+8*k}L"] = round(vl, 4)
        print(f"  K={k} ({24+8*k}L): val_loss={vl:.4f}", flush=True)

    # 3-epoch stochastic-depth multi-pass SFT (sample K in {0, 1, 2, 3} per micro-batch)
    model.gradient_checkpointing_enable()
    adapter_names = {"model.loop_bridge.weight", "model.loop_bridge.bias", "model.pass_emb", "model.pass_gates"}
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in adapter_names]
    ad_p = [p for n, p in model.named_parameters() if p.requires_grad and n in adapter_names]
    opt = torch.optim.AdamW([{"params": base_p, "lr": 5e-6}, {"params": ad_p, "lr": 8e-5}], betas=(0.9, 0.95), weight_decay=0.01)

    for ep in range(1, 4):
        rng.shuffle(sft_train)
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, i in enumerate(range(0, len(sft_train), 2), 1):
            # Cycle K cleanly across accumulation steps (0, 1, 2, 3) so every optimizer step sees ALL 4 depths!
            model.model.active_extra_passes = (step - 1) % 4
            x, y = collate_sft(sft_train[i : i + 2], tok.eos_token_id, device)
            logits = model(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100) / 4
            loss.backward()
            if step % 4 == 0 or i + 2 >= len(sft_train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        gates = [round(torch.tanh(g).item(), 4) for g in model.model.pass_gates]
        vls = []
        for k in range(4):
            model.model.active_extra_passes = k
            vls.append(round(eval_sft_loss(model, sft_val, tok.eos_token_id, device), 4))
        print(f"[Exp5 SFT] ep {ep}/3 | val_loss(K=0..3)={vls} | gates={gates}", flush=True)

    # Save checkpoint
    model.save_pretrained(out_dir / "best_model")
    torch.save(
        {
            "loop_bridge": model.model.loop_bridge.state_dict(),
            "pass_emb": model.model.pass_emb.detach().cpu(),
            "pass_gates": model.model.pass_gates.detach().cpu(),
        },
        out_dir / "best_model" / "multipass_adapter.pt",
    )

    # Evaluate the EXACT SAME checkpoint at K=0 (24L), K=1 (32L), K=2 (40L), K=3 (48L) on all 137 unseen tasks!
    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    results = []
    for k in range(4):
        model.model.active_extra_passes = k
        ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
        rec = {"extra_passes": k, "exec_layers": 24 + 8 * k, **{key: val for key, val in ev.items() if key != "per_task"}}
        results.append(rec)
        print(
            f"[Exp5 EVAL] K={k} ({24+8*k}L) -> compile={ev['compiled']:.2f}% pass@1={ev['pass_at_1']:.2f}% "
            f"pass@8={ev['pass_at_k']:.2f}% ({ev['solved_tasks']}/137) | {ev['elapsed_sec']:.1f}s",
            flush=True,
        )

    summary = {
        "exp": "exp5_stochastic_multipass_testtime_scaling",
        "vloss_before": vloss_before,
        "final_pass_gates_tanh": [round(torch.tanh(g).item(), 4) for g in model.model.pass_gates],
        "pass_emb_norms": [round(model.model.pass_emb[p].norm().item(), 4) for p in range(3)],
        "depth_scaling_137": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[EXP5 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

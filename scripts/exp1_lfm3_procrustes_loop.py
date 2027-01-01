#!/usr/bin/env python3
"""CRAZY EXP 1: Closed-Form Procrustes / Ridge Bridge-Aligned Retrofitted Recurrence on LFM3-1.7B.

Why Arm B failed: Layer 15's output manifold H_15 is rotated/scaled relative to Layer 7's
output manifold H_7, so feeding H_15 directly into Layer 8 produces OOD noise and SGD slams
tanh(loop_gate) -> 0.0004.

Fix:
  1. Collect paired (H_7, H_15) hidden states from frozen LFM3-1.7B-Base on 150 Lua prompts.
  2. Solve exact closed-form ridge alignment W_bridge: H_15 -> H_7 in FP32 on GPU (~1s):
       W = (X^T X + lambda I)^{-1} X^T Y
  3. Measure Step-0 zero-shot Lua val_loss of: Base 24L vs Naive Loop vs Procrustes-Bridged Loop!
  4. Attach learnable Linear(2048, 2048) initialized to W_bridge + loop_gate initialized to 0.25
     (actively engaged from step 0!), run 3-epoch Lua SFT + 60-step gentle DAPO RLVR (lr=1e-6),
     and evaluate on all 137 unseen reserved-topic Lua 5.5 tasks!
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from eval_lfm3_lua import evaluate_tasks, format_prompt
from train_lfm3_lua import build_sft_rows, collate_sft, compute_token_logprobs_and_entropy, eval_sft_loss
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import BaseModelOutputWithPast

from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch


@torch.no_grad()
def fit_procrustes_ridge_bridge(model, rows, pad_id: int, device: torch.device, start_layer: int = 8, end_layer: int = 16, ridge: float = 1e-2):
    """Collect paired (H_{start-1}, H_{end-1}) activations and solve closed-form ridge W: H_end -> H_start."""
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

    Y = torch.cat(h_pre_list, dim=0).to(device)  # target: layer 7 output (N, D)
    X = torch.cat(h_mid_list, dim=0).to(device)  # source: layer 15 output (N, D)
    # Subsample to 24,000 tokens for fast exact solve
    if X.size(0) > 24000:
        idx = torch.randperm(X.size(0), device=device)[:24000]
        X, Y = X[idx], Y[idx]

    D = X.size(1)
    cos_before = F.cosine_similarity(X, Y, dim=-1).mean().item()

    # Add bias column
    ones = torch.ones((X.size(0), 1), device=device, dtype=torch.float32)
    Xb = torch.cat([X, ones], dim=1)  # (N, D+1)
    XtX = Xb.T @ Xb
    reg = torch.eye(D + 1, device=device, dtype=torch.float32) * ridge * (X.size(0) / D)
    reg[-1, -1] = 0.0
    W_full = torch.linalg.solve(XtX + reg, Xb.T @ Y)  # (D+1, D)
    W = W_full[:-1, :].T.contiguous()  # (D, D) for nn.Linear
    b = W_full[-1, :].contiguous()     # (D,)

    pred = X @ W.T + b
    cos_after = F.cosine_similarity(pred, Y, dim=-1).mean().item()
    r2 = 1.0 - ((Y - pred).pow(2).sum() / (Y - Y.mean(dim=0, keepdim=True)).pow(2).sum()).item()
    print(f"[Bridge Fit] N={X.size(0)} toks | cos(H15, H7): {cos_before:.4f} -> {cos_after:.4f} | R^2={r2:.4f}", flush=True)
    return W, b, {"cos_before": round(cos_before, 4), "cos_after": round(cos_after, 4), "r2": round(r2, 4)}


def attach_bridged_loop(causal_lm: nn.Module, W: torch.Tensor, b: torch.Tensor, start_layer: int = 8, end_layer: int = 16, init_gate: float = 0.25):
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

    def _bridged_loop_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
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

        # Pass 2: align H_15 -> H_7 coordinate system via Procrustes/Ridge bridge, then re-run layers 8..15!
        h1 = hidden_states
        h2 = self.loop_bridge(h1.to(self.loop_bridge.weight.dtype)).to(h1.dtype)
        for i in range(self.loop_start, self.loop_end):
            lt = self.config.layer_types[i]
            h2 = layers[i](h2, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=loop2_cache, **kwargs)
        gate = torch.tanh(self.loop_gate).to(h1.dtype)
        hidden_states = h1 + gate * (h2 - h1)

        for i in range(self.loop_end, len(layers)):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)

        hidden_states = self.embedding_norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    core.forward = types.MethodType(_bridged_loop_forward, core)
    return causal_lm


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp1_procrustes_loop")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B-Base", dtype=torch.bfloat16).to(device)
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    # 1. Measure Base 24L step-0 val loss
    base_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    W, b, bridge_stats = fit_procrustes_ridge_bridge(model, sft_train, tok.eos_token_id, device, 8, 16, ridge=1e-2)

    # 2. Measure Step-0 loss of Naive Loop (identity bridge, gate=0.25) vs Procrustes-Bridged Loop (gate=0.25)!
    I_W = torch.eye(W.size(0), device=device, dtype=torch.float32)
    Z_b = torch.zeros(b.size(0), device=device, dtype=torch.float32)
    attach_bridged_loop(model, I_W, Z_b, 8, 16, init_gate=0.25)
    naive_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)

    attach_bridged_loop(model, W, b, 8, 16, init_gate=0.25)
    bridged_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    print(f"[Step-0 Zero-Shot SFT Val Loss] Base 24L={base_vloss:.4f} | Naive Loop(g=0.25)={naive_vloss:.4f} | Procrustes Loop(g=0.25)={bridged_vloss:.4f}", flush=True)

    # 3. 3-epoch Lua SFT (with bridge + gate jointly tuned!)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    bridge_names = {"model.loop_gate", "model.loop_bridge.weight", "model.loop_bridge.bias"}
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    opt = torch.optim.AdamW([{"params": base_p, "lr": 2e-5}, {"params": br_p, "lr": 5e-4}], betas=(0.9, 0.95), weight_decay=0.01)

    mb, accum = 2, 4
    eff_bs = mb * accum
    steps_per_ep = len(sft_train) // eff_bs
    total_steps = steps_per_ep * 3
    best_vloss = float("inf")
    best_sd = None
    gstep = 0
    for ep in range(1, 4):
        rng.shuffle(sft_train)
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_steps)
            mult = min(1.0, gstep / 15.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.param_groups[0]["lr"] = 2e-5 * mult
            opt.param_groups[1]["lr"] = 5e-4 * mult
            opt.zero_grad(set_to_none=True)
            for mi in range(accum):
                x, y = collate_sft(sft_train[s * eff_bs + mi * mb : s * eff_bs + (mi + 1) * mb], tok.eos_token_id, device)
                out = model(input_ids=x, use_cache=False)
                loss = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), y.view(-1), ignore_index=-100)
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vl = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
        gval = torch.tanh(model.model.loop_gate).item()
        print(f"[Exp1 SFT] ep {ep}/3 val_loss={vl:.4f} | tanh(gate)={gval:.4f}", flush=True)
        if vl < best_vloss:
            best_vloss = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    del best_sd, opt
    torch.cuda.empty_cache()

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    sft_eval = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
    print("[Exp1 AFTER SFT]", json.dumps({k: v for k, v in sft_eval.items() if k != "per_task"}), flush=True)

    # 4. 60-step gentle DAPO RLVR (lr=1e-6)
    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    vcfg = VerifyConfig(restricted_lua=True)
    model.gradient_checkpointing_enable()
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    rl_opt = torch.optim.AdamW([{"params": base_p, "lr": 1e-6}, {"params": br_p, "lr": 2e-5}], betas=(0.9, 0.95), weight_decay=0.01)

    best_p1 = sft_eval["pass_at_1"]
    rlvr_eval = sft_eval
    for step in range(1, 61):
        t0 = time.perf_counter()
        groups, attempted, all_passes = [], 0, []
        model.eval()
        while len(groups) < 4 and attempted < 32:
            task = rng.choice(rl_tasks)
            attempted += 1
            enc = tok(format_prompt(task), return_tensors="pt").to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                seq = model.generate(
                    input_ids=enc["input_ids"].expand(8, -1),
                    attention_mask=enc["attention_mask"].expand(8, -1),
                    max_new_tokens=256, do_sample=True, temperature=0.75, top_p=0.95,
                    use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                )
            gen_ids = seq[:, p_len:]
            comps = tok.batch_decode(gen_ids, skip_special_tokens=True)
            comp_lens, hit_max = [], []
            for i in range(8):
                row = gen_ids[i].tolist()
                if tok.eos_token_id in row:
                    comp_lens.append(row.index(tok.eos_token_id) + 1)
                    hit_max.append(False)
                else:
                    comp_lens.append(len(row))
                    hit_max.append(len(row) >= 256)
            v_res = verify_batch([(task["language"], comps[i], task["test_code"], hit_max[i]) for i in range(8)], vcfg, max_workers=8)
            rewards = torch.tensor([1.0 if r.passed else 0.0 for r in v_res], dtype=torch.float32, device=device)
            all_passes.extend(int(r.passed) for r in v_res)
            if rewards.min().item() == rewards.max().item():
                continue
            mask = torch.zeros_like(seq, dtype=torch.bool)
            for i in range(8):
                mask[i, p_len : p_len + comp_lens[i]] = True
            adv = rewards - rewards.mean()
            with torch.no_grad():
                old_lp = torch.cat([compute_token_logprobs_and_entropy(model, seq[j : j + 2], mask[j : j + 2])[0] for j in range(0, 8, 2)], dim=0)
            groups.append((seq, mask, old_lp.detach(), adv))
        if not groups:
            break
        model.train()
        rl_opt.zero_grad(set_to_none=True)
        total_toks = sum(int(g[1][:, 1:].sum().item()) for g in groups)
        for seq, mask, old_lp, adv in groups:
            for j in range(0, 8, 2):
                new_lp, _ = compute_token_logprobs_and_entropy(model, seq[j : j + 2], mask[j : j + 2])
                m = mask[j : j + 2, 1:]
                ratio = torch.exp((new_lp - old_lp[j : j + 2]).clamp(-10.0, 10.0))
                pg = torch.minimum(ratio * adv[j : j + 2].unsqueeze(1), torch.clamp(ratio, 0.80, 1.28) * adv[j : j + 2].unsqueeze(1))
                (-(pg * m).sum() / max(1, total_toks)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rl_opt.step()
        if step % 10 == 0 or step == 60:
            print(f"[Exp1 RLVR] step {step:2d}/60 | p1={100*sum(all_passes)/max(1,len(all_passes)):5.1f}% | tanh(gate)={torch.tanh(model.model.loop_gate).item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
        if step in (30, 60):
            ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
            print(f"[Exp1 EVAL step {step}]", json.dumps({k: v for k, v in ev.items() if k != "per_task"}), flush=True)
            if ev["pass_at_1"] > best_p1:
                best_p1 = ev["pass_at_1"]
                rlvr_eval = ev
                model.save_pretrained(out_dir / "best_model")
                torch.save({"loop_gate": model.model.loop_gate.detach().cpu(), "loop_bridge": model.model.loop_bridge.state_dict()}, out_dir / "best_model" / "bridge_adapter.pt")

    summary = {
        "exp": "exp1_procrustes_bridge_loop_32L",
        "bridge_fit": bridge_stats,
        "step0_vloss": {"base_24L": round(base_vloss, 4), "naive_loop_g025": round(naive_vloss, 4), "procrustes_loop_g025": round(bridged_vloss, 4)},
        "after_sft": {k: v for k, v in sft_eval.items() if k != "per_task"},
        "best_rlvr": {k: v for k, v in rlvr_eval.items() if k != "per_task"},
        "final_tanh_gate": round(torch.tanh(model.model.loop_gate).item(), 4),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[EXP1 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

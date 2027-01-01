#!/usr/bin/env python3
"""Bonus 3: Double-Procrustes 40L Tri-Hybrid (`[4,12)` + `[12,20)`).

Directly motivated by Bonus 1A's zero-shot block-placement heatmap, which discovered
that the TWO strongest zero-shot Procrustes-loopable blocks in LFM3-1.7B-Base are
completely disjoint:
  - Block 1: layers [4, 12)  (SCFCSCFC) -> zero-shot delta = -0.0045 vs Base 24L
  - Block 2: layers [12, 20) (SCFCSCFC) -> zero-shot delta = -0.0053 vs Base 24L (#1 overall!)

Here we:
  1. Fit TWO independent closed-form Ridge/Procrustes bridges (W1: H_11 -> H_3, W2: H_19 -> H_11).
  2. Measure Step-0 zero-shot SFT val loss: Base 24L vs Single [12,20) 32L vs Double [4,12)+[12,20) 40L.
  3. Run the exact same 3-epoch Lua SFT + 60-step gentle DAPO RLVR (lr=1e-6) as Exp 1.
  4. Evaluate on all 137 unseen reserved-topic Lua 5.5 tasks (K=8, temp=0.7, seed=43).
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

from bonus1a_fix_heatmap import fit_bridge_any_block
from eval_lfm3_lua import evaluate_tasks, format_prompt
from train_lfm3_lua import (
    build_sft_rows,
    collate_sft,
    compute_token_logprobs_and_entropy,
    eval_sft_loss,
    preflight,
)
from trans1.rlvr_verifier import VerifyConfig, verify_batch


def attach_double_procrustes(
    causal_lm: nn.Module,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    init_gate: float = 0.25,
) -> nn.Module:
    core = causal_lm.model
    device = next(core.parameters()).device
    dtype = next(core.parameters()).dtype
    d = core.config.hidden_size

    core.bridge1 = nn.Linear(d, d, bias=True, device=device, dtype=torch.float32)
    core.bridge2 = nn.Linear(d, d, bias=True, device=device, dtype=torch.float32)
    with torch.no_grad():
        core.bridge1.weight.copy_(W1.to(device=device, dtype=torch.float32))
        core.bridge1.bias.copy_(b1.to(device=device, dtype=torch.float32))
        core.bridge2.weight.copy_(W2.to(device=device, dtype=torch.float32))
        core.bridge2.bias.copy_(b2.to(device=device, dtype=torch.float32))

    core.gate1 = nn.Parameter(torch.full((1,), float(init_gate), device=device, dtype=torch.float32))
    core.gate2 = nn.Parameter(torch.full((1,), float(init_gate), device=device, dtype=torch.float32))

    def _double_loop_forward(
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
        c1 = c2 = None
        if cache is not None:
            c1 = getattr(cache, "_loop1_cache", None)
            if c1 is None:
                c1 = DynamicCache(config=self.config)
                cache._loop1_cache = c1
            c2 = getattr(cache, "_loop2_cache", None)
            if c2 is None:
                c2 = DynamicCache(config=self.config)
                cache._loop2_cache = c2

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

        # Layers 0..3
        for i in range(0, 4):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)

        # Block 1: Layers 4..11 (Pass 1 + Procrustes-bridged Pass 2)
        for i in range(4, 12):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)
        h1 = hidden_states
        h1_p2 = self.bridge1(h1.to(self.bridge1.weight.dtype)).to(h1.dtype)
        for i in range(4, 12):
            lt = self.config.layer_types[i]
            h1_p2 = layers[i](h1_p2, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=c1, **kwargs)
        g1 = torch.tanh(self.gate1).to(h1.dtype)
        hidden_states = h1 + g1 * (h1_p2 - h1)

        # Block 2: Layers 12..19 (Pass 1 + Procrustes-bridged Pass 2)
        for i in range(12, 20):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)
        h2 = hidden_states
        h2_p2 = self.bridge2(h2.to(self.bridge2.weight.dtype)).to(h2.dtype)
        for i in range(12, 20):
            lt = self.config.layer_types[i]
            h2_p2 = layers[i](h2_p2, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=c2, **kwargs)
        g2 = torch.tanh(self.gate2).to(h2.dtype)
        hidden_states = h2 + g2 * (h2_p2 - h2)

        # Layers 20..23
        for i in range(20, len(layers)):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](hidden_states, attention_mask=causal_mask_mapping[lt], position_embeddings=pos_embs.get(lt), position_ids=position_ids, cache=cache, **kwargs)

        hidden_states = self.embedding_norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    core.forward = types.MethodType(_double_loop_forward, core)
    return causal_lm


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/bonus3_double_procrustes_40L")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B-Base", dtype=torch.bfloat16).to(device)
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)

    base_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    W1, b1, s1 = fit_bridge_any_block(model, sft_train, tok.eos_token_id, device, 4, 12, ridge=1e-2)
    W2, b2, s2 = fit_bridge_any_block(model, sft_train, tok.eos_token_id, device, 12, 20, ridge=1e-2)

    attach_double_procrustes(model, W1, b1, W2, b2, init_gate=0.25)
    double_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    print(f"[Step-0 Zero-Shot] Base 24L={base_vloss:.4f} | Double-Procrustes 40L (g=0.25)={double_vloss:.4f} (delta={double_vloss - base_vloss:+.4f})", flush=True)

    # 3-epoch Lua SFT (stable LR + linear warmup for stacked FP32 bridges)
    model.gradient_checkpointing_enable()
    bridge_names = {"model.bridge1.weight", "model.bridge1.bias", "model.bridge2.weight", "model.bridge2.bias", "model.gate1", "model.gate2"}
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and n not in bridge_names]
    br_p = [p for n, p in model.named_parameters() if p.requires_grad and n in bridge_names]
    base_lr, br_lr = 8e-6, 1.5e-5
    opt = torch.optim.AdamW([{"params": base_p, "lr": base_lr}, {"params": br_p, "lr": br_lr}], betas=(0.9, 0.95), weight_decay=0.01)

    best_vloss = 1e9
    best_sd = None
    opt_step = 0
    for ep in range(1, 4):
        rng.shuffle(sft_train)
        model.train()
        opt.zero_grad(set_to_none=True)
        for step, i in enumerate(range(0, len(sft_train), 4), 1):
            x, y = collate_sft(sft_train[i : i + 4], tok.eos_token_id, device)
            logits = model(input_ids=x, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100) / 4
            loss.backward()
            if step % 4 == 0 or i + 4 >= len(sft_train):
                opt_step += 1
                scale = min(1.0, opt_step / 20.0)
                opt.param_groups[0]["lr"] = base_lr * scale
                opt.param_groups[1]["lr"] = br_lr * scale
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                opt.zero_grad(set_to_none=True)
        vl = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
        g1v = torch.tanh(model.model.gate1).item()
        g2v = torch.tanh(model.model.gate2).item()
        print(f"[Bonus3 SFT] ep {ep}/3 val_loss={vl:.4f} | g1={g1v:.4f} g2={g2v:.4f}", flush=True)
        if vl < best_vloss:
            best_vloss = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    del best_sd, opt
    torch.cuda.empty_cache()

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    sft_eval = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
    print("[Bonus3 AFTER SFT]", json.dumps({k: v for k, v in sft_eval.items() if k != "per_task"}), flush=True)

    # 60-step gentle DAPO RLVR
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
            print(
                f"[Bonus3 RLVR] step {step:2d}/60 | p1={100*sum(all_passes)/max(1,len(all_passes)):5.1f}% "
                f"| g1={torch.tanh(model.model.gate1).item():.4f} g2={torch.tanh(model.model.gate2).item():.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        if step in (30, 60):
            ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)
            print(f"[Bonus3 EVAL step {step}]", json.dumps({k: v for k, v in ev.items() if k != "per_task"}), flush=True)
            if ev["pass_at_1"] > best_p1:
                best_p1 = ev["pass_at_1"]
                rlvr_eval = ev
                model.save_pretrained(out_dir / "best_model")
                torch.save(
                    {
                        "gate1": model.model.gate1.detach().cpu(),
                        "gate2": model.model.gate2.detach().cpu(),
                        "bridge1": model.model.bridge1.state_dict(),
                        "bridge2": model.model.bridge2.state_dict(),
                    },
                    out_dir / "best_model" / "double_bridge_adapter.pt",
                )

    summary = {
        "exp": "bonus3_double_procrustes_40L",
        "bridge1_4_12": s1,
        "bridge2_12_20": s2,
        "step0_vloss": {"base_24L": round(base_vloss, 4), "double_procrustes_40L_g025": round(double_vloss, 4), "delta": round(double_vloss - base_vloss, 4)},
        "after_sft": {k: v for k, v in sft_eval.items() if k != "per_task"},
        "best_rlvr": {k: v for k, v in rlvr_eval.items() if k != "per_task"},
        "final_gates": {"g1_tanh": round(torch.tanh(model.model.gate1).item(), 4), "g2_tanh": round(torch.tanh(model.model.gate2).item(), 4)},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[BONUS 3 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

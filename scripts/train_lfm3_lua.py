#!/usr/bin/env python3
"""Controlled A/B trainer for LiquidAI/LFM3-1.7B-Base on Lua 5.5:
  - Arm A (Standard 24L):        scripts/train_lfm3_lua.py --out-dir runs/lfm3_armA_std
  - Arm B (Looped-Core 32L):     scripts/train_lfm3_lua.py --loop-core --out-dir runs/lfm3_armB_looped

Phase 1: Assistant-masked Lua 5.5 SFT (`data/flash-short/sft.jsonl`, 3 epochs)
Phase 2: Binary-reward Frontier DAPO RLVR (`data/flash-short/rl_expanded.jsonl`, 60 steps)
Eval:    Exact apples-to-apples 137-task unseen reserved-topic Lua 5.5 benchmark (`K=8`, `seed=43`)
         after SFT and after RLVR.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from eval_lfm3_lua import evaluate_tasks, format_prompt
from transformers import AutoModelForCausalLM, AutoTokenizer

from trans1.lfm3_looped import retrofit_lfm3_loop, save_lfm3_checkpoint
from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch


def build_sft_rows(path: str, tok, max_len: int = 768) -> list[tuple[list[int], list[int]]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        msgs = r["messages"]
        user_txt = msgs[0]["content"]
        asst_txt = msgs[1]["content"]
        p_ids = tok.encode(f"User: {user_txt}\nAssistant:\n", add_special_tokens=True)
        a_ids = tok.encode(asst_txt, add_special_tokens=False) + [tok.eos_token_id]
        ids = p_ids + a_ids
        if len(ids) > max_len + 1:
            continue
        x = ids[:-1]
        y = [-100] * (len(p_ids) - 1) + a_ids
        rows.append((x, y))
    return rows


def collate_sft(batch: list[tuple[list[int], list[int]]], pad_id: int, device: torch.device):
    max_t = max(len(x) for x, _ in batch)
    xs = torch.full((len(batch), max_t), pad_id, dtype=torch.long)
    ys = torch.full((len(batch), max_t), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        xs[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        ys[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return xs.to(device), ys.to(device)


@torch.no_grad()
def eval_sft_loss(model, val_rows, pad_id: int, device: torch.device) -> float:
    model.eval()
    losses = []
    for i in range(0, len(val_rows), 2):
        x, y = collate_sft(val_rows[i : i + 2], pad_id, device)
        out = model(input_ids=x, use_cache=False)
        loss = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), y.view(-1), ignore_index=-100)
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def compute_token_logprobs_and_entropy(model, seq: torch.Tensor, mask: torch.Tensor):
    """Memory-lean per-token logprobs & entropy (avoids full-vocab FP32 temp copies for 128k vocab)."""
    x = seq[:, :-1].contiguous()
    y = seq[:, 1:].contiguous()
    m = mask[:, 1:]
    out = model(input_ids=x, use_cache=False)
    logits = out.logits.float()
    lse = torch.logsumexp(logits, dim=-1)
    tok_lp = logits.gather(-1, y.unsqueeze(-1)).squeeze(-1) - lse
    with torch.no_grad():
        probs = torch.exp(logits - lse.unsqueeze(-1))
        ent = -(probs * (logits - lse.unsqueeze(-1))).sum(dim=-1)
        ent_mean = (ent * m).sum() / m.sum().clamp(min=1)
    return tok_lp * m, ent_mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="LiquidAI/LFM3-1.7B-Base")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--loop-core", action="store_true", help="Enable zero-init mid-block recurrence (layers 8..15)")
    ap.add_argument("--loop-start", type=int, default=8)
    ap.add_argument("--loop-end", type=int, default=16)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=2e-5)
    ap.add_argument("--gate-lr", type=float, default=2e-2)
    ap.add_argument("--rlvr-steps", type=int, default=60)
    ap.add_argument("--rlvr-lr", type=float, default=2e-6)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    preflight()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16).to(device)
    if args.loop_core:
        retrofit_lfm3_loop(model, start_layer=args.loop_start, end_layer=args.loop_end, init_gate=0.0)
        print(f"[Arm B] Retrofitted zero-init loop core over layers {args.loop_start}..{args.loop_end-1} (32 executed layers)")
    else:
        print("[Arm A] Standard 24-layer LFM3-1.7B-Base")

    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # ================= PHASE 1: ASSISTANT-MASKED LUA 5.5 SFT =================
    sft_train = build_sft_rows("data/flash-short/sft.jsonl", tok)
    sft_val = build_sft_rows("data/flash-short/sft-val.jsonl", tok)
    print(f"[SFT] train={len(sft_train)} val={len(sft_val)}", flush=True)

    adapter_names = {"model.loop_gate", "model.loop_emb", "model.loop_norm.weight"}
    base_params = [p for n, p in model.named_parameters() if p.requires_grad and n not in adapter_names]
    gate_params = [p for n, p in model.named_parameters() if p.requires_grad and n in adapter_names]
    param_groups = [{"params": base_params, "lr": args.sft_lr}]
    if gate_params:
        param_groups.append({"params": gate_params, "lr": args.gate_lr})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)
    mb, accum = 2, 4
    eff_bs = mb * accum
    steps_per_ep = len(sft_train) // eff_bs
    total_sft_steps = steps_per_ep * args.sft_epochs

    init_vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
    print(f"[SFT] initial val_loss={init_vloss:.4f}", flush=True)
    best_vloss = init_vloss
    gstep = 0
    t0 = time.perf_counter()

    for ep in range(1, args.sft_epochs + 1):
        rng.shuffle(sft_train)
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_sft_steps)
            lr_mult = min(1.0, gstep / 15.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.param_groups[0]["lr"] = args.sft_lr * lr_mult
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = args.gate_lr * lr_mult

            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            base_i = s * eff_bs
            for m_i in range(accum):
                chunk = sft_train[base_i + m_i * mb : base_i + (m_i + 1) * mb]
                x, y = collate_sft(chunk, tok.eos_token_id, device)
                out = model(input_ids=x, use_cache=False)
                loss = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), y.view(-1), ignore_index=-100)
                (loss / accum).backward()
                loss_acc += loss.item() / accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if gstep == 1 or gstep % 25 == 0 or gstep == total_sft_steps:
                ginfo = f" | tanh(gate)={torch.tanh(model.model.loop_gate).item():.4f}" if args.loop_core else ""
                vram = torch.cuda.max_memory_allocated() / 1e9
                print(f"[SFT] ep {ep}/{args.sft_epochs} step {gstep:3d}/{total_sft_steps} | loss {loss_acc:.4f}{ginfo} | VRAM {vram:.2f}GB | {time.perf_counter()-t0:.1f}s", flush=True)
                t0 = time.perf_counter()

        vloss = eval_sft_loss(model, sft_val, tok.eos_token_id, device)
        print(f"[SFT eval] ep {ep} val_loss={vloss:.4f}", flush=True)
        if vloss < best_vloss:
            best_vloss = vloss
            save_lfm3_checkpoint(model, str(out_dir / "sft_best"), {"sft_val_loss": vloss, "loop_core": args.loop_core})

    # Reload best SFT weights before eval & RLVR
    from trans1.lfm3_looped import load_lfm3_checkpoint

    del opt, model
    torch.cuda.empty_cache()
    model = load_lfm3_checkpoint(str(out_dir / "sft_best"), device="cuda", dtype=torch.bfloat16)

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"\n[EVAL AFTER SFT] Evaluating all {len(val_tasks)} unseen reserved-topic Lua 5.5 tasks...", flush=True)
    sft_eval = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=args.max_new_tokens, temperature=0.7, seed=43)
    (out_dir / "eval_after_sft.json").write_text(json.dumps(sft_eval, indent=2), encoding="utf-8")
    print("[AFTER SFT SUMMARY]", json.dumps({k: v for k, v in sft_eval.items() if k != "per_task"}, indent=2), flush=True)

    # ================= PHASE 2: FRONTIER DAPO RLVR =================
    if args.rlvr_steps <= 0:
        return

    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    vcfg = VerifyConfig(restricted_lua=True)
    model.gradient_checkpointing_enable()

    base_params = [p for n, p in model.named_parameters() if p.requires_grad and n not in adapter_names]
    gate_params = [p for n, p in model.named_parameters() if p.requires_grad and n in adapter_names]
    rl_groups = [{"params": base_params, "lr": args.rlvr_lr}]
    if gate_params:
        rl_groups.append({"params": gate_params, "lr": args.rlvr_lr * 20.0})
    rl_opt = torch.optim.AdamW(rl_groups, betas=(0.9, 0.95), weight_decay=0.01)

    metrics_path = out_dir / "rlvr_metrics.jsonl"
    best_val_p1 = sft_eval["pass_at_1"]
    print(f"\n[RLVR] Starting {args.rlvr_steps} DAPO steps on {len(rl_tasks)} tasks (baseline pass@1={best_val_p1:.2f}%)...", flush=True)

    for step in range(1, args.rlvr_steps + 1):
        t0 = time.perf_counter()
        groups = []
        attempted = 0
        all_passes = []
        max_attempts = args.prompts_per_step * 8

        model.eval()
        while len(groups) < args.prompts_per_step and attempted < max_attempts:
            task = rng.choice(rl_tasks)
            attempted += 1
            enc = tok(format_prompt(task), return_tensors="pt").to(device)
            p_len = enc["input_ids"].shape[1]
            in_ids = enc["input_ids"].expand(args.group_size, -1)
            attn_mask = enc["attention_mask"].expand(args.group_size, -1)

            with torch.no_grad():
                seq = model.generate(
                    input_ids=in_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    use_cache=True,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                )

            gen_ids = seq[:, p_len:]
            comps = tok.batch_decode(gen_ids, skip_special_tokens=True)
            comp_lens = []
            hit_max = []
            for i in range(args.group_size):
                row = gen_ids[i].tolist()
                if tok.eos_token_id in row:
                    ln = row.index(tok.eos_token_id) + 1
                    comp_lens.append(ln)
                    hit_max.append(False)
                else:
                    comp_lens.append(len(row))
                    hit_max.append(len(row) >= args.max_new_tokens)

            v_items = [(task["language"], comps[i], task["test_code"], hit_max[i]) for i in range(args.group_size)]
            v_res = verify_batch(v_items, vcfg, max_workers=8)
            rewards = torch.tensor([1.0 if r.passed else 0.0 for r in v_res], dtype=torch.float32, device=device)
            all_passes.extend(int(r.passed) for r in v_res)

            # DAPO Dynamic Sampling: ONLY mixed groups (both passing & failing) update weights
            if rewards.min().item() == rewards.max().item():
                continue

            mask = torch.zeros_like(seq, dtype=torch.bool)
            for i in range(args.group_size):
                mask[i, p_len : p_len + comp_lens[i]] = True

            adv = rewards - rewards.mean()
            with torch.no_grad():
                old_lps = []
                for mb_s in range(0, args.group_size, 2):
                    lp_c, _ = compute_token_logprobs_and_entropy(model, seq[mb_s : mb_s + 2], mask[mb_s : mb_s + 2])
                    old_lps.append(lp_c)
                old_lp = torch.cat(old_lps, dim=0)
            groups.append((seq, mask, old_lp.detach(), adv))

        if not groups:
            print(f"[RLVR] step {step:3d} | no mixed groups in {attempted} prompts; stopping early.", flush=True)
            break

        model.train()
        rl_opt.zero_grad(set_to_none=True)
        total_toks = sum(int(g[1][:, 1:].sum().item()) for g in groups)
        ent_acc = 0.0
        n_chunks = 0
        for seq, mask, old_lp, adv in groups:
            for mb_s in range(0, seq.size(0), 2):
                s_c = seq[mb_s : mb_s + 2]
                m_c = mask[mb_s : mb_s + 2]
                olp_c = old_lp[mb_s : mb_s + 2]
                adv_c = adv[mb_s : mb_s + 2]
                new_lp, ent = compute_token_logprobs_and_entropy(model, s_c, m_c)
                m = m_c[:, 1:]
                ratio = torch.exp((new_lp - olp_c).clamp(-10.0, 10.0))
                clipped = torch.clamp(ratio, 0.80, 1.28)
                pg = torch.minimum(ratio * adv_c.unsqueeze(1), clipped * adv_c.unsqueeze(1))
                loss = -(pg * m).sum() / max(1, total_toks)
                loss.backward()
                ent_acc += ent.item()
                n_chunks += 1
        ent_acc /= max(1, n_chunks)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rl_opt.step()

        dt = time.perf_counter() - t0
        p1 = 100.0 * sum(all_passes) / max(1, len(all_passes))
        ginfo = f" | tanh(gate)={torch.tanh(model.model.loop_gate).item():.4f}" if args.loop_core else ""
        rec = dict(step=step, pass_at_1=round(p1, 2), groups=len(groups), attempted=attempted, ent=round(ent_acc, 4), sec=round(dt, 1))
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[RLVR] step {step:3d}/{args.rlvr_steps} | pass@1={p1:5.1f}% | groups={len(groups)}/{attempted} | ent={ent_acc:.3f}{ginfo} | {dt:.1f}s", flush=True)

        if step % 30 == 0 or step == args.rlvr_steps:
            ev = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=args.max_new_tokens, temperature=0.7, seed=43)
            esum = {k: v for k, v in ev.items() if k != "per_task"}
            print(f"[RLVR EVAL step {step}] {json.dumps(esum)}", flush=True)
            (out_dir / f"eval_rlvr_step{step}.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
            if ev["pass_at_1"] > best_val_p1:
                best_val_p1 = ev["pass_at_1"]
                save_lfm3_checkpoint(model, str(out_dir / "rlvr_best"), {"step": step, **esum, "loop_core": args.loop_core})

    print(f"DONE! Best held-out pass@1 = {best_val_p1:.2f}% in {out_dir}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Native PyTorch DAPO (Decoupled Clip & Dynamic Sampling Policy Optimization)
RLVR trainer for `trans1` NanoLM coding models.

Implements late-2026 RLVR best practices:
  - Critic-free group rollouts (K completions per prompt)
  - Dynamic Sampling (drops zero-variance all-pass / all-fail groups)
  - Dr. GRPO group advantage (r_i - mean(r), no noisy std division)
  - Token-level policy gradient loss (eliminates GRPO length bias)
  - Clip-Higher (eps_low=0.20, eps_high=0.28) to prevent entropy collapse
  - Sandboxed bwrap multi-language verification (Python, Rust, C, Lua)
  - Binary test rewards and optional held-out checkpoint selection
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F

from trans1.config import ModelConfig
from trans1.model import NanoLM
from trans1.rlvr_verifier import VerifyConfig, verify_batch
from trans1.tokenizer import load_tokenizer


def format_prompt(task: dict[str, Any]) -> str:
    return f"User: {task['prompt']}\nAssistant:"


@torch.no_grad()
def sample_rollouts(
    model: NanoLM,
    prompt_ids: list[int],
    k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eot_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[bool]]:
    """Sample K rollouts in parallel for one prompt.

    Returns:
      full_seqs:    (K, P + L_max) padded token IDs
      comp_mask:    (K, P + L_max) bool mask of valid generated completion tokens
      comp_lens:    list of generated lengths per rollout
      hit_max_list: list of bools indicating whether rollout hit max_new_tokens
    """
    model.eval()
    max_ctx = model.cfg.seq_len
    p_ids = prompt_ids[-(max_ctx - max_new_tokens) :]
    p_len = len(p_ids)
    seq = (
        torch.tensor(p_ids, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(k, -1)
        .clone()
    )
    finished = torch.zeros(k, dtype=torch.bool, device=device)
    lengths = torch.zeros_like(finished, dtype=torch.long)

    cache = (
        {}
        if model.cfg.mixer == "hybrid_conv_3_1" and not model.cfg.mixer_spec
        else None
    )
    with torch.amp.autocast(
        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        for _ in range(max_new_tokens):
            logits, _ = model(seq[:, -1:] if cache else seq, decode_cache=cache)
            next_logits = logits[:, -1, :].float() / max(temperature, 1e-5)

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(
                    next_logits, descending=True, dim=-1
                )
                probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(probs, dim=-1)
                remove = cumprobs - probs > top_p
                sorted_logits[remove] = float("-inf")
                next_logits = torch.zeros_like(next_logits).scatter(
                    -1, sorted_idx, sorted_logits
                )

            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            next_tok = torch.where(
                finished, torch.full_like(next_tok, eot_id), next_tok
            )
            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)

            lengths += (~finished).long()
            finished |= next_tok.eq(eot_id)
            if finished.all():
                break

    comp_lens = lengths.tolist()
    total_len = seq.size(1)
    comp_mask = torch.zeros((k, total_len), dtype=torch.bool, device=device)
    hit_max = []
    for i in range(k):
        end = min(total_len, p_len + comp_lens[i])
        comp_mask[i, p_len:end] = True
        hit_max.append(not bool(finished[i].item()))
    return seq, comp_mask, comp_lens, hit_max


def compute_token_logprobs_and_entropy(
    model: NanoLM, seq: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log p(x_{t+1} | x_{<=t}) and policy entropy over masked positions."""
    x = seq[:, :-1].contiguous()
    y = seq[:, 1:].contiguous()
    m = mask[:, 1:]
    with torch.amp.autocast(
        "cuda", dtype=torch.bfloat16, enabled=seq.device.type == "cuda"
    ):
        logits, _ = model(x, full_logits=True)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    # Entropy = -sum p log p
    with torch.no_grad():
        ent = -(log_probs.exp() * log_probs).sum(dim=-1)
    return tok_lp * m, (ent * m).sum() / m.sum().clamp(min=1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="DAPO RLVR trainer for trans1 coding models."
    )
    ap.add_argument(
        "--init-from", required=True, help="SFT/pretrained trans1 checkpoint (best.pt)"
    )
    ap.add_argument(
        "--tokenizer-path", default="", help="Optional custom HF tokenizers JSON path"
    )
    ap.add_argument(
        "--tasks",
        default="/run/media/tim/New Volume/training-data/rlvr_tasks/rlvr_train.jsonl",
    )
    ap.add_argument("--out-dir", default="runs/rlvr_dapo")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument(
        "--prompts-per-step",
        type=int,
        default=4,
        help="Non-zero-variance prompt groups per update",
    )
    ap.add_argument("--group-size", type=int, default=8, help="K rollouts per prompt")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip-low", type=float, default=0.20)
    ap.add_argument(
        "--clip-high", type=float, default=0.28, help="DAPO Clip-Higher bound"
    )
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--verify-workers", type=int, default=8)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--lua-prefix",
        action="store_true",
        help="Supply boilerplate and public signature outside the loss",
    )
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--restricted-lua", action="store_true")
    ap.add_argument(
        "--val-tasks", help="Disjoint fixed evaluation JSONL for checkpoint selection"
    )
    ap.add_argument(
        "--eval-interval",
        type=int,
        default=1,
        help="Validate every N updates and at the end",
    )
    ap.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="0 evaluates all supplied evaluation tasks",
    )
    args = ap.parse_args()
    if args.eval_interval < 1 or args.eval_limit < 0:
        ap.error("Invalid evaluation interval or limit")
    if (
        args.group_size < 2
        or min(args.steps, args.ppo_epochs, args.prompts_per_step, args.max_new_tokens)
        < 1
    ):
        ap.error("Need K >= 2 and positive training and generation lengths")
    if args.restricted_lua:
        from trans1.restricted_lua import preflight

        preflight()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
    mcfg = ModelConfig(**ckpt["mcfg"])
    if args.max_new_tokens >= mcfg.seq_len:
        ap.error("Generation must fit within context")
    model = NanoLM(mcfg)
    if args.eval_only and device.type == "cuda":
        model.bfloat16()
    model.to(device)
    model.load_state_dict(ckpt["model"])
    model.grad_checkpoint = bool(args.grad_checkpoint)

    tasks = [
        json.loads(line)
        for line in Path(args.tasks).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not tasks:
        raise RuntimeError(f"No tasks found in {args.tasks}")

    enc = load_tokenizer(args.tokenizer_path, ckpt=ckpt)
    eot_id = enc.eot_id
    del ckpt
    vcfg = VerifyConfig(restricted_lua=args.restricted_lua)
    validation = []
    if args.val_tasks:
        validation = [
            json.loads(line)
            for line in Path(args.val_tasks).read_text().splitlines()
            if line.strip()
        ]
        for field in ("id", "prompt"):
            if {t[field] for t in tasks if field in t} & {
                t[field] for t in validation if field in t
            }:
                ap.error("Training and validation overlap")
        if not validation:
            ap.error("No validation tasks")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        foreach=False,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "rlvr_metrics.jsonl"
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    print(
        f"RLVR-DAPO | model={mcfg.mixer} {mcfg.n_layer}x{mcfg.n_loops} | tasks={len(tasks)} | K={args.group_size}"
    )

    def rollout(task):
        prefix = ""
        if args.lua_prefix:
            if task["language"] != "lua":
                raise ValueError("--lua-prefix requires Lua tasks")
            prefix = " ```lua\nlocal M = {}\n\n"
            signature = re.search(r"M\.\w+\([a-zA-Z_0-9, ]*\)", task["prompt"])
            if signature:
                prefix += "function " + signature[0] + "\n"
        ids = enc.encode(format_prompt(task)) + enc.encode(prefix)
        seq, mask, lens, hits = sample_rollouts(
            model,
            ids,
            args.group_size,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
            eot_id,
            device,
        )
        start = seq.size(1) - max(lens)
        texts = [
            prefix + enc.decode(row[:n])
            for row, n in zip(seq[:, start:].tolist(), lens)
        ]
        items = [
            (task["language"], t, task["test_code"], h) for t, h in zip(texts, hits)
        ]
        results = verify_batch(items, vcfg, max_workers=args.verify_workers)
        return seq, mask, lens, hits, results

    def evaluate(bank, step):
        rows = []
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(args.seed + 1)
            for task in bank[: args.eval_limit or None]:
                _, _, lens, hits, results = rollout(task)
                row = {
                    "step": step,
                    "id": task.get("id", task["prompt"]),
                    "k": len(lens),
                    "passes": sum(r.passed for r in results),
                    "compiled": sum(r.compiled for r in results),
                    "truncated": sum(hits),
                    "tokens": sum(lens),
                }
                rows.append(row)
                print(row, flush=True)
                with (out_dir / "evaluation.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
        n = len(rows) * args.group_size
        summary = {
            k: 100 * sum(r[k] for r in rows) / n
            for k in ("passes", "compiled", "truncated")
        }
        summary["pass_at_1"] = summary.pop("passes")
        summary[f"pass_at_{args.group_size}"] = (
            100 * sum(r["passes"] > 0 for r in rows) / len(rows)
        )
        summary["mixed_groups"] = sum(0 < r["passes"] < args.group_size for r in rows)
        print(summary, flush=True)
        with (out_dir / "summary.jsonl").open("a") as f:
            print(json.dumps(dict(step=step, tasks=len(rows), **summary)), file=f)
        return summary["pass_at_1"]

    if args.eval_only:
        evaluate(tasks, 0)
        return
    best_pass = evaluate(validation, 0) if validation else None

    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        groups = []
        attempted_prompts = 0
        truncated = compiled = solved = 0
        all_rewards: list[float] = []
        all_passes: list[int] = []
        all_lens: list[int] = []

        # Dynamic Sampling (DAPO): keep sampling until we collect `prompts_per_step` informative groups
        max_attempts = args.prompts_per_step * 6
        while len(groups) < args.prompts_per_step and attempted_prompts < max_attempts:
            task = rng.choice(tasks)
            attempted_prompts += 1
            seq, mask, lens, hit_max, v_res = rollout(task)
            truncated += sum(hit_max)
            compiled += sum(r.compiled for r in v_res)
            passes = [int(r.passed) for r in v_res]
            solved += int(any(passes))
            rewards = torch.tensor(passes, dtype=torch.float32, device=device)
            all_rewards.extend(rewards.tolist())
            all_passes.extend(1 if r.passed else 0 for r in v_res)
            all_lens.extend(lens)

            # Skip zero-variance groups (DAPO Dynamic Sampling)
            if not any(passes) or all(passes):
                continue

            # Dr. GRPO unnormalized group advantage: r_i - mean(r)
            adv = rewards - rewards.mean()
            with torch.no_grad():
                old_lp, _ = compute_token_logprobs_and_entropy(model, seq, mask)
            groups.append((seq, mask, old_lp.detach(), adv))

        if not groups:
            with metrics_path.open("a") as f:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "stopped": "no_mixed_groups",
                            "kept_groups": 0,
                            "attempted_prompts": attempted_prompts,
                            "passes": sum(all_passes),
                            "compiled_count": compiled,
                            "truncated_count": truncated,
                        }
                    ),
                    file=f,
                )
            print(
                f"Stopping: no mixed groups in {attempted_prompts} attempts, "
                f"{sum(all_passes)} passes, {compiled} compiled, {truncated} truncated"
            )
            break

        # DAPO token-level clipped policy gradient update
        model.train()
        total_loss_val = 0.0
        total_ent_val = 0.0
        total_clip_val = 0.0

        for _ in range(args.ppo_epochs):
            opt.zero_grad(set_to_none=True)
            total_toks = sum(int(g[1][:, 1:].sum().item()) for g in groups)
            for seq, mask, old_lp, adv in groups:
                new_lp, ent = compute_token_logprobs_and_entropy(model, seq, mask)
                m = mask[:, 1:]
                ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                clipped = torch.clamp(ratio, 1.0 - args.clip_low, 1.0 + args.clip_high)
                adv_exp = adv.unsqueeze(1)
                pg = torch.minimum(ratio * adv_exp, clipped * adv_exp)
                # Token-level normalization across the full batch
                loss = -(pg * m).sum() / max(1, total_toks)
                loss.backward()

                total_loss_val += loss.item()
                total_ent_val += ent.item() / len(groups)
                is_clip = (
                    (ratio < 1.0 - args.clip_low) | (ratio > 1.0 + args.clip_high)
                ) & m
                total_clip_val += is_clip.float().sum().item() / max(1, total_toks)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()

        dt = time.perf_counter() - t0
        mean_r = sum(all_rewards) / max(1, len(all_rewards))
        pass1 = 100.0 * sum(all_passes) / max(1, len(all_passes))
        mean_len = sum(all_lens) / max(1, len(all_lens))
        ent_avg = total_ent_val / args.ppo_epochs
        rec = dict(
            step=step,
            mean_reward=round(mean_r, 4),
            pass_at_1=round(pass1, 2),
            compiled=100 * compiled / len(all_lens),
            truncated=100 * truncated / len(all_lens),
            **{f"pass_at_{args.group_size}": 100 * solved / attempted_prompts},
            kept_groups=len(groups),
            attempted_prompts=attempted_prompts,
            entropy=round(ent_avg, 4),
            clip_frac=round(total_clip_val / args.ppo_epochs, 4),
            mean_len=round(mean_len, 1),
            sec=round(dt, 1),
        )
        print(
            f"step {step:4d}/{args.steps} | r={mean_r:.3f} | pass@1={pass1:5.1f}% "
            f"| groups={len(groups)}/{attempted_prompts} | ent={ent_avg:.3f} | len={mean_len:.0f} | {dt:.1f}s",
            flush=True,
        )
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        if validation and step % args.eval_interval and step != args.steps:
            continue
        score = evaluate(validation, step) if validation else None
        if score is None or score > best_pass:
            best_pass = score
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "mcfg": asdict(mcfg),
                    "validation_pass_at_1": score,
                    "tokenizer_path": enc.tokenizer_path,
                },
                out_dir / ("best_rlvr.pt" if validation else "latest_rlvr.pt"),
            )


if __name__ == "__main__":
    main()

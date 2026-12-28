#!/usr/bin/env python3
"""
Fixed-wall-clock benchmark harness for Stage 2 (architecture bake-offs) and Stage 3 (evolutionary search).

Key properties:
  1. Causal-leakage check BEFORE training: verifies mutating future tokens never changes past logits.
  2. Fixed wall-clock budget (--seconds 120) AFTER compile warmup, so cheap/fast tricks win naturally.
  3. Emits a single-line JSON fitness record at the end for subprocess consumption by scripts/evolve.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from trans1.config import get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.mixers import AVAILABLE_MIXERS
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


@torch.no_grad()
def check_causal_masking(model: NanoLM, device: torch.device) -> tuple[bool, float]:
    """Verify strictly causal behavior: changing token T//2+1 must NOT affect logits at positions <= T//2."""
    model.eval()
    T = min(64, model.cfg.seq_len)
    pivot = T // 2
    x1 = torch.randint(10, 1000, (1, T), device=device)
    x2 = x1.clone()
    x2[0, pivot:] = (x2[0, pivot:] + 137) % 1000 + 10

    # Temporarily compute full-sequence logits via forward with dummy targets
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits1, _ = model(x1, x1)
        logits2, _ = model(x2, x2)

    max_diff = (logits1[:, :pivot, :] - logits2[:, :pivot, :]).abs().max().item()
    model.train()
    return max_diff < 1e-3, max_diff


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_loader: PackedShardLoader, eval_steps: int, device: torch.device) -> float:
    model.eval()
    val_loader.reset()
    losses = []
    for _ in range(eval_steps):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    p = argparse.ArgumentParser(description="Fixed wall-clock benchmark for trans1 mixers & genomes.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--preset", choices=["micro", "tiny", "small"], default="micro")
    p.add_argument("--mixer", choices=list(AVAILABLE_MIXERS), default="attention")
    p.add_argument("--mlp-type", choices=["relu2", "swiglu", "moe"], default="relu2")
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--parallel-block", action="store_true")
    p.add_argument("--mtp-weight", type=float, default=0.0)
    p.add_argument("--logit-softcap", type=float, default=15.0)
    p.add_argument("--no-x0-skip", action="store_true")
    p.add_argument("--no-unet-skips", action="store_true")
    p.add_argument("--no-value-residual", action="store_true")
    p.add_argument("--n-loops", type=int, default=1)
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--mixer-spec", type=str, default="")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--seconds", type=float, default=120.0, help="Wall-clock training budget after warmup step")
    p.add_argument("--muon-lr", type=float, default=0.025)
    p.add_argument("--muon-mom-end", type=float, default=0.95)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--cautious", action="store_true")
    p.add_argument("--normuon", action="store_true")
    p.add_argument("--no-nesterov", action="store_true")
    p.add_argument("--scale-mode", choices=["moonlight", "spectral", "rms"], default="moonlight")
    p.add_argument("--emb-lr", type=float, default=0.01)
    p.add_argument("--head-lr", type=float, default=0.004)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--eval-steps", type=int, default=20)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    result: dict = dict(
        status="ok",
        preset=args.preset,
        mixer=args.mixer,
        mlp_type=args.mlp_type,
        seconds_budget=args.seconds,
    )

    try:
        overrides = dict(
            mixer=args.mixer,
            mlp_type=args.mlp_type,
            mlp_ratio=args.mlp_ratio,
            logit_softcap=args.logit_softcap,
            use_x0_skip=not args.no_x0_skip,
            use_unet_skips=not args.no_unet_skips,
            use_value_residual=not args.no_value_residual,
            n_loops=args.n_loops,
            mixer_spec=args.mixer_spec,
            parallel_block=args.parallel_block,
            mtp_weight=args.mtp_weight,
            seq_len=args.seq_len,
        )
        if args.n_layer is not None:
            overrides["n_layer"] = args.n_layer
        mcfg = get_model_config(args.preset, **overrides)
        raw_model = NanoLM(mcfg).to(device)
        result["params_m"] = round(raw_model.num_parameters() / 1e6, 2)

        # 1. Strict causal-leakage guard (essential for Stage-3 evolutionary candidates)
        is_causal, max_diff = check_causal_masking(raw_model, device)
        if not is_causal:
            result["status"] = "causal_leak"
            result["max_causal_diff"] = max_diff
            result["fitness"] = float("inf")
            print("BENCH_RESULT:" + json.dumps(result))
            return

        model: torch.nn.Module = torch.compile(raw_model) if (not args.no_compile and device.type == "cuda") else raw_model
        train_loader = PackedShardLoader(args.data_dir, "train", args.micro_batch_size, args.seq_len, seed=args.seed)
        val_loader = PackedShardLoader(args.data_dir, "val", args.micro_batch_size, args.seq_len, seed=args.seed + 1)

        optimizers = build_optimizers(
            raw_model,
            muon_lr=args.muon_lr,
            muon_momentum=0.85,
            emb_lr=args.emb_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            ns_steps=args.ns_steps,
            nesterov=not args.no_nesterov,
            cautious=args.cautious,
            normuon=args.normuon,
            scale_mode=args.scale_mode,
        )
        base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
        tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.seq_len

        # 2. Run 1 un-timed compile/warmup step so Triton compile time doesn't penalize speed
        def train_one_step(step_idx: int, est_total_steps: int) -> float:
            lr_mult = wsd_lr_multiplier(step_idx, est_total_steps, warmup_steps=20, decay_steps=max(20, est_total_steps // 6))
            mom = muon_momentum_schedule(step_idx, 0.85, args.muon_mom_end, warmup_steps=100)
            for opt, group_lrs in zip(optimizers, base_lrs):
                for g, base_lr in zip(opt.param_groups, group_lrs):
                    g["lr"] = base_lr * lr_mult
                    if isinstance(opt, Muon):
                        g["momentum"] = mom
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(args.grad_accum_steps):
                x, y = train_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, loss = model(x, y)
                    (loss / args.grad_accum_steps).backward()
                loss_accum += loss.item() / args.grad_accum_steps
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            for opt in optimizers:
                opt.step()
            return loss_accum

        warmup_loss = train_one_step(0, 500)
        if not math.isfinite(warmup_loss):
            raise RuntimeError("NaN/Inf during warmup step")
        if device.type == "cuda":
            torch.cuda.synchronize()

        # 3. Timed wall-clock loop
        t_start = time.perf_counter()
        step = 1
        est_steps = 500
        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed >= args.seconds:
                break
            if step > 5 and elapsed > 1.0:
                est_steps = max(step + 1, int(args.seconds / (elapsed / step)))
            loss_val = train_one_step(step, est_steps)
            if not math.isfinite(loss_val):
                result["status"] = "nan"
                result["steps"] = step
                result["fitness"] = float("inf")
                print("BENCH_RESULT:" + json.dumps(result))
                return
            step += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_elapsed = time.perf_counter() - t_start
        tokens_seen = (step - 1) * tokens_per_step
        tok_s = tokens_seen / max(total_elapsed, 1e-6)

        val_loss = evaluate(model, val_loader, args.eval_steps, device)
        mqar = eval_associative_recall(raw_model, device)
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

        # Composite fitness (lower is better): val_loss with a small bonus for exact associative recall
        fitness = val_loss - 0.002 * mqar

        result.update(
            steps=step - 1,
            tokens_m=round(tokens_seen / 1e6, 2),
            elapsed_s=round(total_elapsed, 2),
            tok_s=round(tok_s, 1),
            mfu=round(raw_model.estimate_mfu(tok_s), 1),
            vram_gb=round(vram_gb, 2),
            val_loss=round(val_loss, 4),
            val_ppl=round(math.exp(min(val_loss, 20)), 2),
            mqar_8=round(mqar, 1),
            fitness=round(fitness, 4),
        )
    except torch.cuda.OutOfMemoryError:
        result["status"] = "oom"
        result["fitness"] = float("inf")
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        result["fitness"] = float("inf")

    print("BENCH_RESULT:" + json.dumps(result))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
AutoML-Zero Symbolic Optimizer Discovery on RTX 3090.

Searches over purely random mathematical register-machine programs for 2D weight
update rules using a fast in-process 2-stage funnel (zero Python restart overhead!):
  - Stage A (5-second death filter, 30 steps): kills NaN / exploding / useless random math instantly
  - Stage B (35-second survival run, 200 steps): full val_loss + mqar_8 evaluation on survivors

Every generation injects 25% brand-new 100% random alien programs + 75% mutations/crossovers.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.optim import AdamW

from trans1.config import get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.model import NanoLM
from trans1.optim import wsd_lr_multiplier
from trans1.symbolic_optim import (
    SymbolicMatrixOptimizer,
    crossover_symbolic_programs,
    format_program,
    mutate_symbolic_program,
    random_symbolic_program,
    seed_lion_program,
    seed_spectral_muon_program,
)


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_loader: PackedShardLoader, eval_steps: int, device: torch.device) -> float:
    model.eval()
    val_loader.reset()
    losses = []
    for _ in range(eval_steps):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def split_params(model: torch.nn.Module):
    mat_params, emb_params, head_params, scalar_params = [], [], [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if "tok_emb" in name:
            emb_params.append(p)
        elif "lm_head" in name:
            head_params.append(p)
        elif p.ndim == 2:
            mat_params.append(p)
        else:
            scalar_params.append(p)
    return mat_params, emb_params, head_params, scalar_params


def run_candidate(
    prog: dict,
    raw_model: NanoLM,
    compiled_model: torch.nn.Module,
    init_state: dict,
    data_dir: str,
    device: torch.device,
    filter_steps: int,
    full_steps: int,
    filter_cutoff: float,
    micro_bs: int,
    grad_accum: int,
    seed: int,
) -> dict:
    # Fast in-process weight reset (~2ms!)
    raw_model.load_state_dict(init_state)
    compiled_model.train()

    mat_params, emb_params, head_params, scalar_params = split_params(raw_model)
    sym_opt = SymbolicMatrixOptimizer(mat_params, prog)
    adam_opt = AdamW(
        [
            {"params": emb_params, "lr": 0.01, "weight_decay": 0.0},
            {"params": head_params, "lr": 0.008, "weight_decay": 0.01},
            {"params": scalar_params, "lr": 0.008, "weight_decay": 0.0},
        ],
        betas=(0.8, 0.95),
        eps=1e-10,
        fused=True,
    )
    base_sym_lr = prog["lr"]
    base_adam_lrs = [g["lr"] for g in adam_opt.param_groups]

    train_loader = PackedShardLoader(data_dir, "train", micro_bs, raw_model.cfg.seq_len, seed=seed)
    val_loader = PackedShardLoader(data_dir, "val", micro_bs, raw_model.cfg.seq_len, seed=seed + 1)

    t0 = time.perf_counter()
    last_loss = float("inf")

    try:
        for step in range(full_steps):
            lr_mult = wsd_lr_multiplier(step, full_steps, warmup_steps=15, decay_steps=max(20, full_steps // 5))
            sym_opt.progress = step / max(1, full_steps - 1)
            sym_opt.param_groups[0]["lr"] = base_sym_lr * lr_mult
            for g, blr in zip(adam_opt.param_groups, base_adam_lrs):
                g["lr"] = blr * lr_mult

            sym_opt.zero_grad(set_to_none=True)
            adam_opt.zero_grad(set_to_none=True)

            loss_accum = 0.0
            for _ in range(grad_accum):
                x, y = train_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = compiled_model(x, y)
                    (loss / grad_accum).backward()
                loss_accum += loss.item() / grad_accum

            if not math.isfinite(loss_accum) or loss_accum > 25.0:
                return dict(status="nan", steps=step + 1, elapsed_s=round(time.perf_counter() - t0, 2), fitness=float("inf"))

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            sym_opt.step()
            adam_opt.step()
            last_loss = loss_accum

            # Stage A: 5-second death filter!
            if step + 1 == filter_steps and last_loss > filter_cutoff:
                return dict(
                    status="filtered",
                    steps=step + 1,
                    filter_loss=round(last_loss, 4),
                    elapsed_s=round(time.perf_counter() - t0, 2),
                    fitness=round(last_loss + 10.0, 4),
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        val_loss = evaluate(compiled_model, val_loader, eval_steps=15, device=device)
        if not math.isfinite(val_loss):
            return dict(status="nan", steps=full_steps, elapsed_s=round(elapsed, 2), fitness=float("inf"))
        mqar = eval_associative_recall(raw_model, device)
        tokens = full_steps * micro_bs * grad_accum * raw_model.cfg.seq_len
        tok_s = tokens / max(elapsed, 1e-6)
        return dict(
            status="ok",
            steps=full_steps,
            elapsed_s=round(elapsed, 2),
            tok_s=round(tok_s, 0),
            val_loss=round(val_loss, 4),
            val_ppl=round(math.exp(min(val_loss, 20)), 2),
            mqar_8=round(mqar, 1),
            fitness=round(val_loss - 0.002 * mqar, 4),
        )
    except Exception as exc:
        return dict(status="error", error=str(exc)[:120], fitness=float("inf"))


def main() -> None:
    p = argparse.ArgumentParser(description="AutoML-Zero Symbolic Optimizer Evolution.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--out-dir", type=str, default="runs/evolve_symbolic_optim")
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--pop-size", type=int, default=12)
    p.add_argument("--filter-steps", type=int, default=30, help="Fast death-filter steps (~5s)")
    p.add_argument("--full-steps", type=int, default=200, help="Full survival steps (~35s)")
    p.add_argument("--filter-cutoff", type=float, default=6.9, help="Kill random programs above this loss at filter-steps")
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl"
    leaderboard_path = out_dir / "leaderboard.json"

    # Single persistent compiled model in GPU memory (ZERO restart overhead!)
    mcfg = get_model_config(
        "micro",
        mixer="hybrid_conv_3_1",
        n_layer=4,
        n_loops=2,
        mlp_type="relu2",
        mlp_ratio=3.0,
        logit_softcap=30.0,
        seq_len=1024,
    )
    raw_model = NanoLM(mcfg).to(device)
    init_state = copy.deepcopy(raw_model.state_dict())
    compiled_model = torch.compile(raw_model)

    # Warm up torch.compile once
    print("Warming up compiled model once...")
    _ = run_candidate(
        seed_spectral_muon_program(),
        raw_model,
        compiled_model,
        init_state,
        args.data_dir,
        device,
        filter_steps=2,
        full_steps=2,
        filter_cutoff=99.0,
        micro_bs=args.micro_batch_size,
        grad_accum=args.grad_accum_steps,
        seed=args.seed,
    )

    rng = random.Random(args.seed)
    population = [random_symbolic_program(rng) for _ in range(args.pop_size)]
    # Seed 2 slots with known references (Spectral-Muon & Lion) + 10 purely random alien programs!
    population[0] = seed_spectral_muon_program()
    population[1] = seed_lion_program()

    all_records: list[dict] = []
    best_ever = float("inf")
    t_start_all = time.perf_counter()

    for gen in range(1, args.generations + 1):
        print(f"\n=== AutoML-Zero Gen {gen}/{args.generations} (elapsed {(time.perf_counter()-t_start_all)/60:.1f}m) ===", flush=True)
        scored = []
        for idx, prog in enumerate(population):
            res = run_candidate(
                prog,
                raw_model,
                compiled_model,
                init_state,
                args.data_dir,
                device,
                args.filter_steps,
                args.full_steps,
                args.filter_cutoff,
                args.micro_batch_size,
                args.grad_accum_steps,
                args.seed,
            )
            fit = float(res.get("fitness", float("inf")))
            desc = format_program(prog)
            rec = dict(gen=gen, idx=idx, desc=desc, program=prog, result=res)
            all_records.append(rec)
            scored.append((fit, prog, res))
            with history_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

            tag = " ★NEW BEST★" if (res.get("status") == "ok" and fit < best_ever) else ""
            if res.get("status") == "ok" and fit < best_ever:
                best_ever = fit

            print(
                f"  [G{gen:02d}.{idx:02d}] {res.get('status'):8s} fit={fit:7.4f} "
                f"t={res.get('elapsed_s', 0):4.1f}s | {desc}{tag}",
                flush=True,
            )

        scored.sort(key=lambda x: x[0])
        ok_records = [r for r in all_records if r["result"].get("status") == "ok"]
        ok_records.sort(key=lambda r: float(r["result"]["fitness"]))
        leaderboard_path.write_text(json.dumps(ok_records[:15], indent=2))

        # Keep top 3 elites + 3 purely random alien immigrants + 6 mutations/crossovers
        elites = [g for f, g, r in scored if r.get("status") == "ok"][:3]
        if not elites:
            elites = [seed_spectral_muon_program()]
        next_pop = copy.deepcopy(elites)
        # 25% brand-new 100% random alien programs every generation!
        for _ in range(max(2, args.pop_size // 4)):
            next_pop.append(random_symbolic_program(rng))
        while len(next_pop) < args.pop_size:
            if len(elites) >= 2 and rng.random() < 0.4:
                p1, p2 = rng.sample(elites, k=2)
                child = mutate_symbolic_program(crossover_symbolic_programs(p1, p2, rng), rng)
            else:
                child = mutate_symbolic_program(rng.choice(elites), rng)
            next_pop.append(child)
        population = next_pop

    print(f"\nAutoML-Zero complete! Tested {len(all_records)} programs, best={best_ever:.4f}. Saved to {leaderboard_path}")


if __name__ == "__main__":
    main()

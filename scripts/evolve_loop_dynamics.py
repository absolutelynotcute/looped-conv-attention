#!/usr/bin/env python3
"""
MAP-Elites / Quality-Diversity Evolution for Alien Cross-Loop Dynamics & Fast-Weights.

Unexplored niche: evolving symbolic inter-loop state transition operators
T(X, X0, H, DX) -> (X', H') inside a 4x3 looped `hybrid_conv_3_1` model,
including causal Hebbian fast-weight memory (`fast_hebb`), temporal shifts,
and surprise/residual-change (`DX = X - prev_X`) gating.

Maintains 3 diverse niches every generation (preventing clone collapse):
  1. Lowest val_loss
  2. Highest mqar_8 associative recall
  3. Best non-trivial alien program (3+ ops)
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from trans1.config import get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.loop_dynamics import (
    SymbolicLoopTransition,
    format_loop_program,
    mutate_loop_program,
    random_loop_program,
    seed_nesterov_depth_program,
    seed_vanilla_loop_program,
)
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier
from scripts.bench import check_causal_masking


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


def run_loop_candidate(
    prog: dict,
    mcfg,
    base_state: dict,
    data_dir: str,
    device: torch.device,
    filter_steps: int,
    full_steps: int,
    filter_cutoff: float,
    micro_bs: int,
    grad_accum: int,
    seed: int,
) -> dict:
    model = NanoLM(mcfg).to(device)
    model.load_state_dict(base_state, strict=False)
    model.loop_transition = SymbolicLoopTransition(mcfg.d_model, prog).to(device)

    # Strict causal-leak guard
    ok_causal, max_diff = check_causal_masking(model, device)
    if not ok_causal:
        return dict(status="causal_leak", max_diff=max_diff, fitness=float("inf"))

    optimizers = build_optimizers(
        model,
        muon_lr=0.045,
        muon_momentum=0.85,
        emb_lr=0.01,
        head_lr=0.008,
        weight_decay=0.01,
        scale_mode="spectral",
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    train_loader = PackedShardLoader(data_dir, "train", micro_bs, mcfg.seq_len, seed=seed)
    val_loader = PackedShardLoader(data_dir, "val", micro_bs, mcfg.seq_len, seed=seed + 1)

    t0 = time.perf_counter()
    model.train()
    try:
        for step in range(full_steps):
            lr_mult = wsd_lr_multiplier(step, full_steps, warmup_steps=20, decay_steps=max(30, full_steps // 5))
            mom = muon_momentum_schedule(step, 0.85, 0.90, warmup_steps=80)
            for opt, glrs in zip(optimizers, base_lrs):
                for g, blr in zip(opt.param_groups, glrs):
                    g["lr"] = blr * lr_mult
                    if isinstance(opt, Muon):
                        g["momentum"] = mom
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            loss_accum = 0.0
            for _ in range(grad_accum):
                x, y = train_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    (loss / grad_accum).backward()
                loss_accum += loss.item() / grad_accum

            if not math.isfinite(loss_accum) or loss_accum > 25.0:
                return dict(status="nan", steps=step + 1, elapsed_s=round(time.perf_counter() - t0, 1), fitness=float("inf"))

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in optimizers:
                opt.step()

            if step + 1 == filter_steps and loss_accum > filter_cutoff:
                return dict(
                    status="filtered",
                    steps=step + 1,
                    filter_loss=round(loss_accum, 4),
                    elapsed_s=round(time.perf_counter() - t0, 1),
                    fitness=round(loss_accum + 10.0, 4),
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        val_loss = evaluate(model, val_loader, eval_steps=15, device=device)
        if not math.isfinite(val_loss):
            return dict(status="nan", steps=full_steps, elapsed_s=round(elapsed, 1), fitness=float("inf"))
        mqar = eval_associative_recall(model, device)
        tokens = full_steps * micro_bs * grad_accum * mcfg.seq_len
        return dict(
            status="ok",
            steps=full_steps,
            elapsed_s=round(elapsed, 1),
            tok_s=round(tokens / max(elapsed, 1e-6), 0),
            val_loss=round(val_loss, 4),
            val_ppl=round(math.exp(min(val_loss, 20)), 2),
            mqar_8=round(mqar, 1),
            fitness=round(val_loss - 0.005 * mqar, 4),
        )
    except Exception as exc:
        return dict(status="error", error=str(exc)[:120], fitness=float("inf"))


def main() -> None:
    p = argparse.ArgumentParser(description="MAP-Elites evolution of alien cross-loop dynamics.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--out-dir", type=str, default="runs/evolve_loop_dynamics")
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--pop-size", type=int, default=9)
    p.add_argument("--filter-steps", type=int, default=35)
    p.add_argument("--full-steps", type=int, default=220)
    p.add_argument("--filter-cutoff", type=float, default=5.85)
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

    mcfg = get_model_config(
        "micro",
        mixer="hybrid_conv_3_1",
        n_layer=4,
        n_loops=3,  # 12 effective layers via 3 loops -> 2 inter-loop transitions!
        mlp_type="relu2",
        mlp_ratio=3.0,
        logit_softcap=30.0,
        seq_len=1024,
    )
    base_model = NanoLM(mcfg).to(device)
    base_state = copy.deepcopy(base_model.state_dict())
    del base_model

    rng = random.Random(args.seed)
    population = [random_loop_program(rng) for _ in range(args.pop_size)]
    population[0] = seed_vanilla_loop_program()
    population[1] = seed_nesterov_depth_program()

    all_records: list[dict] = []
    best_val = float("inf")
    best_mqar = -1.0
    t_all = time.perf_counter()

    for gen in range(1, args.generations + 1):
        print(f"\n=== Cross-Loop MAP-Elites Gen {gen}/{args.generations} (elapsed {(time.perf_counter()-t_all)/60:.1f}m) ===", flush=True)
        gen_ok = []
        for idx, prog in enumerate(population):
            res = run_loop_candidate(
                prog, mcfg, base_state, args.data_dir, device,
                args.filter_steps, args.full_steps, args.filter_cutoff,
                args.micro_batch_size, args.grad_accum_steps, args.seed,
            )
            desc = format_loop_program(prog)
            rec = dict(gen=gen, idx=idx, desc=desc, program=prog, result=res)
            all_records.append(rec)
            with history_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

            tags = []
            if res.get("status") == "ok":
                gen_ok.append((prog, res))
                if res["val_loss"] < best_val:
                    best_val = res["val_loss"]
                    tags.append("★BEST_LOSS")
                if res["mqar_8"] > best_mqar:
                    best_mqar = res["mqar_8"]
                    tags.append("★BEST_RECALL")

            print(
                f"  [G{gen}.{idx}] {res.get('status'):8s} val={str(res.get('val_loss', '-')):6s} "
                f"mqar={res.get('mqar_8', 0):4.1f}% t={res.get('elapsed_s', 0):4.1f}s | {desc} {' '.join(tags)}",
                flush=True,
            )

        ok_all = [r for r in all_records if r["result"].get("status") == "ok"]
        ok_all.sort(key=lambda r: r["result"]["fitness"])
        leaderboard_path.write_text(json.dumps(ok_all[:15], indent=2))

        # MAP-Elites selection across 3 distinct niches:
        #   1) best val_loss, 2) best mqar_8 recall, 3) best alien program (>=3 ops)
        parents: list[dict] = []
        if ok_all:
            by_loss = min(ok_all, key=lambda r: r["result"]["val_loss"])["program"]
            by_recall = max(ok_all, key=lambda r: (r["result"]["mqar_8"], -r["result"]["val_loss"]))["program"]
            aliens = [r for r in ok_all if len(r["program"]["insts"]) >= 3 and r["program"]["blend"] > 0]
            parents = [by_loss, by_recall]
            if aliens:
                parents.append(min(aliens, key=lambda r: r["result"]["fitness"])["program"])
        else:
            parents = [seed_vanilla_loop_program(), seed_nesterov_depth_program()]

        next_pop = copy.deepcopy(parents)
        # 33% brand-new 100% random alien programs every generation!
        for _ in range(3):
            next_pop.append(random_loop_program(rng))
        while len(next_pop) < args.pop_size:
            next_pop.append(mutate_loop_program(rng.choice(parents), rng))
        population = next_pop

    print(f"\nDone! Tested {len(all_records)} cross-loop programs. Best val={best_val:.4f}, best mqar_8={best_mqar:.1f}%.")


if __name__ == "__main__":
    main()

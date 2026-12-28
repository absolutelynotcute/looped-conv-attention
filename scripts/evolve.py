#!/usr/bin/env python3
"""
Stage-3 Evolutionary Search Harness for trans1.

Evolves architecture & optimizer genomes against a fixed wall-clock budget
by spawning isolated `scripts/bench.py` subprocesses (NaN/OOM/crash-safe).

Usage (after Stage 1 finishes):
  uv run python scripts/evolve.py --generations 8 --pop-size 6 --seconds 90
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
from pathlib import Path


SEARCH_SPACE = {
    "mixer": ["attention", "gated_conv", "hybrid_conv_3_1"],
    "mlp_type": ["relu2", "swiglu"],
    "mlp_ratio": [2.5, 3.0, 4.0, 4.5],
    "logit_softcap": [0.0, 10.0, 15.0, 30.0],
    "use_x0_skip": [True, False],
    "use_unet_skips": [True, False],
    "use_value_residual": [True, False],
    "muon_lr": [0.015, 0.025, 0.035, 0.05],
    "emb_lr": [0.005, 0.01, 0.02],
    "head_lr": [0.002, 0.004, 0.008],
}


def random_genome(rng: random.Random, include_fla: bool = False) -> dict:
    space = copy.deepcopy(SEARCH_SPACE)
    if include_fla:
        space["mixer"].extend(["gla", "gated_deltanet", "hybrid_gla_3_1", "hybrid_deltanet_3_1"])
    return {k: rng.choice(v) for k, v in space.items()}


def mutate(genome: dict, rng: random.Random, include_fla: bool = False, rate: float = 0.25) -> dict:
    space = copy.deepcopy(SEARCH_SPACE)
    if include_fla:
        space["mixer"].extend(["gla", "gated_deltanet", "hybrid_gla_3_1", "hybrid_deltanet_3_1"])
    child = copy.deepcopy(genome)
    keys = list(space.keys())
    # Guarantee at least 1 gene mutates
    forced = rng.choice(keys)
    for k in keys:
        if k == forced or rng.random() < rate:
            child[k] = rng.choice(space[k])
    return child


def crossover(p1: dict, p2: dict, rng: random.Random) -> dict:
    return {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in p1}


def evaluate_genome(genome: dict, data_dir: str, preset: str, seconds: float, seed: int) -> dict:
    cmd = [
        sys.executable,
        "scripts/bench.py",
        "--data-dir", data_dir,
        "--preset", preset,
        "--seconds", str(seconds),
        "--seed", str(seed),
        "--mixer", str(genome["mixer"]),
        "--mlp-type", str(genome["mlp_type"]),
        "--mlp-ratio", str(genome["mlp_ratio"]),
        "--logit-softcap", str(genome["logit_softcap"]),
        "--muon-lr", str(genome["muon_lr"]),
        "--emb-lr", str(genome["emb_lr"]),
        "--head-lr", str(genome["head_lr"]),
    ]
    if not genome["use_x0_skip"]:
        cmd.append("--no-x0-skip")
    if not genome["use_unet_skips"]:
        cmd.append("--no-unet-skips")
    if not genome["use_value_residual"]:
        cmd.append("--no-value-residual")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("BENCH_RESULT:"):
            return json.loads(line[len("BENCH_RESULT:") :])
    return dict(status="crash", fitness=float("inf"), stderr=proc.stderr[-300:])


def main() -> None:
    p = argparse.ArgumentParser(description="Evolutionary search over trans1 genomes.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--out-dir", type=str, default="runs/evolve")
    p.add_argument("--preset", choices=["micro", "tiny"], default="micro")
    p.add_argument("--seconds", type=float, default=90.0, help="Wall-clock budget per candidate")
    p.add_argument("--pop-size", type=int, default=6)
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--include-fla", action="store_true", help="Include GatedDeltaNet/Mamba2 mixers (requires flash-linear-attention)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl"
    leaderboard_path = out_dir / "leaderboard.json"

    rng = random.Random(args.seed)
    population: list[dict] = [random_genome(rng, args.include_fla) for _ in range(args.pop_size)]
    # Always seed slot 0 with the known SOTA attention baseline for reference
    population[0] = dict(
        mixer="attention",
        mlp_type="relu2",
        mlp_ratio=4.0,
        logit_softcap=15.0,
        use_x0_skip=True,
        use_unet_skips=True,
        use_value_residual=True,
        muon_lr=0.025,
        emb_lr=0.01,
        head_lr=0.004,
    )

    all_records: list[dict] = []

    for gen in range(1, args.generations + 1):
        print(f"\n=== Generation {gen}/{args.generations} (budget={args.seconds:.0f}s/candidate) ===")
        scored: list[tuple[float, dict, dict]] = []

        for idx, genome in enumerate(population):
            res = evaluate_genome(genome, args.data_dir, args.preset, args.seconds, seed=args.seed)
            fit = float(res.get("fitness", float("inf")))
            rec = dict(gen=gen, idx=idx, genome=genome, result=res)
            all_records.append(rec)
            scored.append((fit, genome, res))

            with history_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

            print(
                f"  [G{gen}.{idx}] status={res.get('status'):10s} fit={fit:7.4f} "
                f"val={res.get('val_loss', 'nan')} mqar={res.get('mqar_8', 0)}% "
                f"tok/s={res.get('tok_s', 0)} mixer={genome['mixer']} mlp={genome['mlp_type']}x{genome['mlp_ratio']}"
            )

        scored.sort(key=lambda item: item[0])
        top_records = sorted(all_records, key=lambda r: float(r["result"].get("fitness", float("inf"))))[:10]
        leaderboard_path.write_text(json.dumps(top_records, indent=2))

        # Elitism (top 2) + crossover + mutation for next generation
        elites = [g for _, g, _ in scored[: max(2, args.pop_size // 3)]]
        next_pop = copy.deepcopy(elites)
        while len(next_pop) < args.pop_size:
            p1, p2 = rng.sample(elites, k=min(2, len(elites))) if len(elites) >= 2 else (elites[0], elites[0])
            child = mutate(crossover(p1, p2, rng), rng, args.include_fla)
            next_pop.append(child)
        population = next_pop

    print(f"\nEvolution complete! Top 10 saved to {leaderboard_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 2 — Optimizer Evolution ("Mini-NorMuon / Cautious Muon Search").

Evolves Muon + AdamW update rules (zero inference cost!) on our champion architecture:
  - ns_steps (3, 4, 5)
  - cautious masking (True/False)
  - NorMuon row-variance normalization (True/False)
  - Nesterov momentum (True/False)
  - Aspect-ratio scale_mode ("moonlight", "spectral", "rms")
  - muon_lr, muon_mom_end, emb_lr, head_lr, weight_decay
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
from pathlib import Path


OPTIM_SPACE = {
    "ns_steps": [3, 4, 5],
    "cautious": [False, True],
    "normuon": [False, True],
    "nesterov": [True, False],
    "scale_mode": ["moonlight", "spectral", "rms"],
    "muon_lr": [0.02, 0.03, 0.035, 0.045, 0.06],
    "muon_mom_end": [0.90, 0.93, 0.95, 0.97],
    "emb_lr": [0.01, 0.02, 0.03],
    "head_lr": [0.004, 0.008, 0.012],
    "weight_decay": [0.0, 0.01, 0.03],
}


def random_genome(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in OPTIM_SPACE.items()}


def mutate(genome: dict, rng: random.Random, rate: float = 0.25) -> dict:
    child = copy.deepcopy(genome)
    keys = list(OPTIM_SPACE.keys())
    forced = rng.choice(keys)
    for k in keys:
        if k == forced or rng.random() < rate:
            child[k] = rng.choice(OPTIM_SPACE[k])
    return child


def crossover(p1: dict, p2: dict, rng: random.Random) -> dict:
    return {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in p1}


def eval_optim(genome: dict, args) -> dict:
    cmd = [
        sys.executable,
        "scripts/bench.py",
        "--data-dir", args.data_dir,
        "--preset", args.preset,
        "--mixer", args.mixer,
        "--n-layer", str(args.n_layer),
        "--n-loops", str(args.n_loops),
        "--mlp-type", "relu2",
        "--mlp-ratio", "3.0",
        "--logit-softcap", "30.0",
        "--seconds", str(args.seconds),
        "--seed", str(args.seed),
        "--ns-steps", str(genome["ns_steps"]),
        "--scale-mode", str(genome["scale_mode"]),
        "--muon-lr", str(genome["muon_lr"]),
        "--muon-mom-end", str(genome["muon_mom_end"]),
        "--emb-lr", str(genome["emb_lr"]),
        "--head-lr", str(genome["head_lr"]),
        "--weight-decay", str(genome["weight_decay"]),
    ]
    if genome["cautious"]:
        cmd.append("--cautious")
    if genome["normuon"]:
        cmd.append("--normuon")
    if not genome["nesterov"]:
        cmd.append("--no-nesterov")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("BENCH_RESULT:"):
            return json.loads(line[len("BENCH_RESULT:") :])
    return dict(status="crash", fitness=float("inf"), stderr=proc.stderr[-300:])


def main() -> None:
    p = argparse.ArgumentParser(description="Evolve Muon/NorMuon/Cautious optimizer variants.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--out-dir", type=str, default="runs/evolve_optim")
    p.add_argument("--preset", choices=["micro", "tiny"], default="micro")
    p.add_argument("--mixer", type=str, default="hybrid_conv_3_1")
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-loops", type=int, default=2)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--pop-size", type=int, default=6)
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl"
    leaderboard_path = out_dir / "leaderboard.json"

    rng = random.Random(args.seed)
    population = [random_genome(rng) for _ in range(args.pop_size)]
    # Seed 0: Vanilla Muon baseline
    population[0] = dict(
        ns_steps=5, cautious=False, normuon=False, nesterov=True, scale_mode="moonlight",
        muon_lr=0.035, muon_mom_end=0.95, emb_lr=0.02, head_lr=0.008, weight_decay=0.01,
    )
    # Seed 1: Cautious NorMuon (fast 3-step NS)
    population[1] = dict(
        ns_steps=3, cautious=True, normuon=True, nesterov=True, scale_mode="moonlight",
        muon_lr=0.035, muon_mom_end=0.95, emb_lr=0.02, head_lr=0.008, weight_decay=0.01,
    )

    all_records: list[dict] = []
    for gen in range(1, args.generations + 1):
        print(f"\n=== Optimizer Evolution Gen {gen}/{args.generations} (budget={args.seconds:.0f}s) ===")
        scored = []
        for idx, g in enumerate(population):
            res = eval_optim(g, args)
            fit = float(res.get("fitness", float("inf")))
            rec = dict(gen=gen, idx=idx, genome=g, result=res)
            all_records.append(rec)
            scored.append((fit, g, res))
            with history_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [G{gen}.{idx}] {res.get('status'):8s} fit={fit:7.4f} val={res.get('val_loss', 'nan')} "
                f"tok/s={res.get('tok_s', 0):8.0f} | ns={g['ns_steps']} caut={int(g['cautious'])} "
                f"norm={int(g['normuon'])} nest={int(g['nesterov'])} {g['scale_mode']} lr={g['muon_lr']} mom={g['muon_mom_end']}"
            )

        scored.sort(key=lambda x: x[0])
        top = sorted(all_records, key=lambda r: float(r["result"].get("fitness", float("inf"))))[:10]
        leaderboard_path.write_text(json.dumps(top, indent=2))

        elites = [g for _, g, _ in scored[:2]]
        next_pop = copy.deepcopy(elites)
        while len(next_pop) < args.pop_size:
            p1, p2 = rng.sample(elites, k=2)
            next_pop.append(mutate(crossover(p1, p2, rng), rng))
        population = next_pop

    print(f"\nOptimizer evolution complete! Leaderboard saved to {leaderboard_path}")


if __name__ == "__main__":
    main()

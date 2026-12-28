#!/usr/bin/env python3
"""
Angle B — Compositional Mixer Program Evolution ("Mini-AlphaEvolve").

Mutates actual PyTorch computational graphs (`EvolvedMixer` DAGs) composed of
strictly causal primitives (shift1, diff1, dconv, hyper, ema), topologies
(series vs parallel), activations, norms, and looped depth (4x2, 4x3, 8x1).

Every mutated program is screened by:
  1. Strict causal-leakage verification (max_diff < 1e-3)
  2. Fixed wall-clock training budget (--seconds 60)
  3. Composite fitness = val_loss - 0.002 * mqar_8
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
from pathlib import Path


def random_op(rng: random.Random) -> dict:
    op = rng.choice(["shift1", "diff1", "dconv", "dconv", "hyper", "ema"])
    if op == "dconv":
        return {"op": "dconv", "k": rng.choice([3, 5, 7, 11, 15]), "dilation": rng.choice([1, 1, 2, 4])}
    if op == "hyper":
        return {"op": "hyper", "k": rng.choice([3, 5, 7])}
    return {"op": op}


def random_program(rng: random.Random) -> dict:
    n_ops = rng.randint(1, 3)
    depth_cfg = rng.choice([(8, 1), (4, 2), (4, 3)])
    return {
        "mixer": rng.choice(["hybrid_evolved_3_1", "hybrid_evolved_3_1", "evolved"]),
        "n_layer": depth_cfg[0],
        "n_loops": depth_cfg[1],
        "spec": {
            "topology": rng.choice(["series", "parallel"]),
            "ops": [random_op(rng) for _ in range(n_ops)],
            "pre_act": rng.choice(["none", "none", "silu", "relu2"]),
            "gate_act": rng.choice(["silu", "relu2", "gelu", "sigmoid"]),
            "post_norm": rng.choice([False, False, True]),
        },
    }


def mutate_program(prog: dict, rng: random.Random) -> dict:
    child = copy.deepcopy(prog)
    spec = child["spec"]
    action = rng.choice(["add_op", "del_op", "swap_op", "tweak_op", "flip_topo", "tweak_act", "tweak_depth"])

    if action == "add_op" and len(spec["ops"]) < 4:
        spec["ops"].append(random_op(rng))
    elif action == "del_op" and len(spec["ops"]) > 1:
        spec["ops"].pop(rng.randrange(len(spec["ops"])))
    elif action == "swap_op":
        idx = rng.randrange(len(spec["ops"]))
        spec["ops"][idx] = random_op(rng)
    elif action == "tweak_op":
        idx = rng.randrange(len(spec["ops"]))
        op = spec["ops"][idx]
        if op["op"] == "dconv":
            op["k"] = rng.choice([3, 5, 7, 11, 15])
            op["dilation"] = rng.choice([1, 1, 2, 4])
        elif op["op"] == "hyper":
            op["k"] = rng.choice([3, 5, 7])
        else:
            spec["ops"][idx] = random_op(rng)
    elif action == "flip_topo":
        spec["topology"] = "parallel" if spec["topology"] == "series" else "series"
        spec["post_norm"] = not spec["post_norm"] if rng.random() < 0.5 else spec["post_norm"]
    elif action == "tweak_act":
        spec["pre_act"] = rng.choice(["none", "silu", "relu2"])
        spec["gate_act"] = rng.choice(["silu", "relu2", "gelu", "sigmoid"])
    elif action == "tweak_depth":
        depth_cfg = rng.choice([(8, 1), (4, 2), (4, 3)])
        child["n_layer"], child["n_loops"] = depth_cfg
        if rng.random() < 0.25:
            child["mixer"] = "evolved" if child["mixer"] == "hybrid_evolved_3_1" else "hybrid_evolved_3_1"

    return child


def describe_program(prog: dict) -> str:
    s = prog["spec"]
    ops_s = ",".join(
        f"{o['op']}{o.get('k', '')}{'d' + str(o['dilation']) if o.get('dilation', 1) > 1 else ''}"
        for o in s["ops"]
    )
    return f"{prog['mixer']}({prog['n_layer']}x{prog['n_loops']})[{s['topology']}:{ops_s}|pre={s['pre_act']}|g={s['gate_act']}|pn={int(s['post_norm'])}]"


def eval_program(prog: dict, data_dir: str, preset: str, seconds: float, seed: int) -> dict:
    cmd = [
        sys.executable,
        "scripts/bench.py",
        "--data-dir", data_dir,
        "--preset", preset,
        "--seconds", str(seconds),
        "--seed", str(seed),
        "--mixer", prog["mixer"],
        "--mixer-spec", json.dumps(prog["spec"]),
        "--n-layer", str(prog["n_layer"]),
        "--n-loops", str(prog["n_loops"]),
        "--mlp-type", "relu2",
        "--mlp-ratio", "3.0",
        "--logit-softcap", "30.0",
        "--muon-lr", "0.035",
        "--emb-lr", "0.02",
        "--head-lr", "0.008",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("BENCH_RESULT:"):
            return json.loads(line[len("BENCH_RESULT:") :])
    return dict(status="crash", fitness=float("inf"), stderr=proc.stderr[-300:])


def main() -> None:
    p = argparse.ArgumentParser(description="Compositional PyTorch mixer program evolution.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--out-dir", type=str, default="runs/evolve_mixers")
    p.add_argument("--preset", choices=["micro", "tiny"], default="micro")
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
    population = [random_program(rng) for _ in range(args.pop_size)]
    # Seed slot 0 with the known champion (GatedConv k=7, 4x2 looped)
    population[0] = {
        "mixer": "hybrid_evolved_3_1",
        "n_layer": 4,
        "n_loops": 2,
        "spec": {"topology": "series", "ops": [{"op": "dconv", "k": 7, "dilation": 1}], "pre_act": "none", "gate_act": "silu", "post_norm": False},
    }
    # Seed slot 1 with a creative parallel shift+dconv+hyper combo
    population[1] = {
        "mixer": "hybrid_evolved_3_1",
        "n_layer": 4,
        "n_loops": 2,
        "spec": {"topology": "parallel", "ops": [{"op": "dconv", "k": 7, "dilation": 1}, {"op": "hyper", "k": 5}], "pre_act": "none", "gate_act": "silu", "post_norm": True},
    }

    all_records: list[dict] = []

    for gen in range(1, args.generations + 1):
        print(f"\n=== Program Evolution Gen {gen}/{args.generations} (budget={args.seconds:.0f}s) ===")
        scored: list[tuple[float, dict, dict]] = []
        for idx, prog in enumerate(population):
            res = eval_program(prog, args.data_dir, args.preset, args.seconds, seed=args.seed)
            fit = float(res.get("fitness", float("inf")))
            rec = dict(gen=gen, idx=idx, desc=describe_program(prog), program=prog, result=res)
            all_records.append(rec)
            scored.append((fit, prog, res))
            with history_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [G{gen}.{idx}] {res.get('status'):8s} fit={fit:7.4f} "
                f"val={res.get('val_loss', 'nan')} mqar={res.get('mqar_8', 0):4.1f}% "
                f"tok/s={res.get('tok_s', 0):8.0f} | {describe_program(prog)}"
            )

        scored.sort(key=lambda x: x[0])
        top = sorted(all_records, key=lambda r: float(r["result"].get("fitness", float("inf"))))[:10]
        leaderboard_path.write_text(json.dumps(top, indent=2))

        elites = [g for _, g, _ in scored[:2]]
        next_pop = copy.deepcopy(elites)
        while len(next_pop) < args.pop_size:
            parent = rng.choice(elites)
            next_pop.append(mutate_program(parent, rng))
        population = next_pop

    print(f"\nProgram evolution complete! Leaderboard saved to {leaderboard_path}")


if __name__ == "__main__":
    main()

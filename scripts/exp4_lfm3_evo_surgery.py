#!/usr/bin/env python3
"""CRAZY EXP 4: Gradient-Free Evolutionary 24-Layer Tri-Hybrid Residual Surgery on LFM3-1.7B.

Zero weight updates! Uses a (1+6)-ES evolutionary strategy over 24 per-layer residual scales
(13 Conv, 5 Sliding-Window Attention, 6 Global Attention) — multiplying each layer's residual
delta (h_out - h_in) by s_i via forward hooks — optimizing real Lua 5.5 pass@1 on a disjoint
48-task dev split, then testing the evolved 24-float genome on all 137 unseen reserved-topic tasks!
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from eval_lfm3_lua import evaluate_tasks, format_prompt
from transformers import AutoModelForCausalLM, AutoTokenizer

from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch


class LayerScaleContext:
    """Temporarily scales each decoder layer's residual contribution: h_in + s_i * (h_out - h_in)."""

    def __init__(self, model, scales: list[float]):
        self.model = model
        self.scales = scales
        self.handles = []

    def __enter__(self):
        for i, layer in enumerate(self.model.model.layers):
            s = float(self.scales[i])
            if abs(s - 1.0) < 1e-6:
                continue

            def _make_hook(scale_val: float):
                def _hook(_mod, args, out):
                    h_in = args[0]
                    if isinstance(out, tuple):
                        h_out = out[0]
                        return (h_in + scale_val * (h_out - h_in),) + out[1:]
                    return h_in + scale_val * (out - h_in)
                return _hook

            self.handles.append(layer.register_forward_hook(_make_hook(s)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def score_genome(model, tok, dev_tasks: list[dict], scales: list[float], k: int = 2, seed: int = 101) -> float:
    device = next(model.parameters()).device
    vcfg = VerifyConfig(restricted_lua=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    passed = 0
    total = 0
    with LayerScaleContext(model, scales):
        for task in dev_tasks:
            enc = tok(format_prompt(task), return_tensors="pt").to(device)
            p_len = enc["input_ids"].shape[1]
            seq = model.generate(
                input_ids=enc["input_ids"].expand(k, -1),
                attention_mask=enc["attention_mask"].expand(k, -1),
                max_new_tokens=200, do_sample=True, temperature=0.5, top_p=0.95,
                use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            comps = tok.batch_decode(seq[:, p_len:], skip_special_tokens=True)
            res = verify_batch([(task["language"], comps[i], task["test_code"], False) for i in range(k)], vcfg, max_workers=4)
            passed += sum(1 for r in res if r.passed)
            total += k
    return 100.0 * passed / max(1, total)


def main() -> None:
    preflight()
    device = torch.device("cuda")
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp4_evo_surgery")
    out_dir.mkdir(parents=True, exist_ok=True)

    armA_dir = "/run/media/tim/New Volume/training-data/runs/lfm3_armA_std/rlvr_best"
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained(armA_dir, dtype=torch.bfloat16).to(device).eval()

    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(rl_tasks)
    dev_tasks = rl_tasks[:40]  # Disjoint 40-task dev slice (80 rollouts/candidate, ~22s/candidate)
    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]

    n_layers = len(model.model.layers)
    layer_types = model.config.layer_types
    best_scales = [1.0] * n_layers
    base_dev = score_genome(model, tok, dev_tasks, best_scales, k=2, seed=101)
    best_score = base_dev
    print(f"[Exp4 Evo] Gen 0 baseline dev pass@1 = {base_dev:.2f}%", flush=True)

    # Also test 3 targeted hand-crafted hypotheses in Gen 0!
    hypotheses = {
        "boost_global_1.06": [1.06 if lt == "full_attention" else 1.0 for lt in layer_types],
        "boost_attn_damp_conv": [1.05 if lt != "conv" else 0.97 for lt in layer_types],
        "boost_late_layers": [1.0 + 0.06 * (i / (n_layers - 1)) for i in range(n_layers)],
    }
    hyp_scores = {}
    for name, sc in hypotheses.items():
        sc_val = score_genome(model, tok, dev_tasks, sc, k=2, seed=101)
        hyp_scores[name] = round(sc_val, 2)
        print(f"[Exp4 Hyp] {name:24s} -> dev pass@1 = {sc_val:.2f}%", flush=True)
        if sc_val > best_score:
            best_score = sc_val
            best_scales = list(sc)

    # 15 generations of (1+4)-ES evolutionary search (~22 min total)
    sigma = 0.04
    history = [{"gen": 0, "best_dev": round(best_score, 2)}]
    for gen in range(1, 16):
        t0 = time.perf_counter()
        improved = False
        for c in range(4):
            cand = [max(0.75, min(1.25, s + rng.gauss(0.0, sigma))) for s in best_scales]
            sc_val = score_genome(model, tok, dev_tasks, cand, k=2, seed=101)
            if sc_val > best_score:
                best_score = sc_val
                best_scales = cand
                improved = True
        sigma = min(0.06, sigma * 1.1) if improved else max(0.015, sigma * 0.92)
        history.append({"gen": gen, "best_dev": round(best_score, 2), "improved": improved})
        print(f"[Exp4 Evo] Gen {gen:2d}/15 | best_dev={best_score:.2f}% (base={base_dev:.2f}%) | improved={improved} | sigma={sigma:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    # Group means by layer type (Conv vs Sliding vs Global)
    by_type = {}
    for lt in ("conv", "sliding_attention", "full_attention"):
        vals = [best_scales[i] for i, t in enumerate(layer_types) if t == lt]
        by_type[lt] = round(sum(vals) / len(vals), 4)

    # Full 137-task unseen reserved-topic held-out eval with evolved scales!
    print("[Exp4] Running full 137-task unseen eval with evolved 24-layer scales...", flush=True)
    with LayerScaleContext(model, best_scales):
        ev_137 = evaluate_tasks(model, tok, val_tasks, k=8, max_new_tokens=256, temperature=0.7, seed=43)

    summary = {
        "exp": "exp4_evo_trihybrid_surgery",
        "base_dev_pass1": round(base_dev, 2),
        "best_dev_pass1": round(best_score, 2),
        "hypotheses": hyp_scores,
        "mean_scale_by_type": by_type,
        "best_scales": [round(x, 4) for x in best_scales],
        "heldout_137": {k: v for k, v in ev_137.items() if k != "per_task"},
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[EXP4 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

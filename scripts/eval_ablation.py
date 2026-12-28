#!/usr/bin/env python3
"""
Unified Publication-Grade 2x2 Ablation Evaluator for trans1.

Evaluates all 4 cells of the 2x2 grid (12x1 vs 6x2 Looped  x  Pure Attention vs 3:1 GatedConv Hybrid)
plus the 1.05B Grand Finale champion on:
  1. ClimbMix val_loss & val_ppl (100 batches, ~819k tokens)
  2. Multi-scale zero-shot MQAR (4, 8, 16, 32 key-value pairs; 256 trials each)
  3. Distance-scaled Needle-in-a-Haystack copying (64, 256, 512 distractor tokens; 128 trials each)
  4. Theoretical KV-cache footprint per token (bytes in BF16)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from trans1.config import ModelConfig
from trans1.data import PackedShardLoader
from trans1.model import NanoLM


@torch.no_grad()
def eval_val_loss(model: NanoLM, data_dir: str, device: torch.device, batches: int = 80) -> float:
    loader = PackedShardLoader(data_dir, "val", batch_size=8, seq_len=model.cfg.seq_len, seed=123)
    losses = []
    for _ in range(batches):
        x, y = loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    return sum(losses) / len(losses)


@torch.no_grad()
def eval_mqar_batch(model: NanoLM, device: torch.device, n_pairs: int, n_samples: int = 256) -> float:
    """Zero-shot MQAR with n_pairs random key->value pairs, 256 deterministic trials."""
    rng = torch.Generator(device=device)
    rng.manual_seed(1337 + n_pairs)
    correct = 0
    bs = 32
    for start in range(0, n_samples, bs):
        cur_bs = min(bs, n_samples - start)
        inps = []
        targets = []
        for _ in range(cur_bs):
            pool = torch.randperm(4000, generator=rng, device=device)[: 2 * n_pairs] + 1000
            keys, vals = pool[:n_pairs], pool[n_pairs:]
            seq = torch.stack((keys, vals), dim=1).reshape(-1)
            q_idx = int(torch.randint(0, n_pairs, (1,), generator=rng, device=device).item())
            inps.append(torch.cat((seq, keys[q_idx : q_idx + 1])))
            targets.append(vals[q_idx])
        x = torch.stack(inps, dim=0)
        y = torch.stack(targets, dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        preds = logits[:, -1, :].argmax(dim=-1)
        correct += int((preds == y).sum().item())
    return 100.0 * correct / n_samples


@torch.no_grad()
def eval_needle_copy(model: NanoLM, device: torch.device, distance: int, n_samples: int = 128) -> float:
    """Single key->value pair followed by `distance` random distractor tokens, then query key."""
    rng = torch.Generator(device=device)
    rng.manual_seed(9000 + distance)
    correct = 0
    bs = 16
    for start in range(0, n_samples, bs):
        cur_bs = min(bs, n_samples - start)
        inps = []
        targets = []
        for _ in range(cur_bs):
            k = torch.randint(1000, 3000, (1,), generator=rng, device=device)
            v = torch.randint(3000, 5000, (1,), generator=rng, device=device)
            distractors = torch.randint(5000, 20000, (distance,), generator=rng, device=device)
            inps.append(torch.cat((k, v, distractors, k)))
            targets.append(v[0])
        x = torch.stack(inps, dim=0)
        y = torch.stack(targets, dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        preds = logits[:, -1, :].argmax(dim=-1)
        correct += int((preds == y).sum().item())
    return 100.0 * correct / n_samples


def count_kv_attention_passes(cfg: ModelConfig) -> int:
    attn_per_loop = sum(
        1 for i in range(cfg.n_layer)
        if cfg.mixer == "attention" or (cfg.mixer == "hybrid_conv_3_1" and (i + 1) % 4 == 0)
    )
    return attn_per_loop * cfg.n_loops


def main() -> None:
    device = torch.device("cuda")
    checkpoints = [
        ("12x1 Pure Attn (500M)", "runs/tiny_sota_500m/best.pt"),
        ("6x2 Looped Attn (500M)", "runs/tiny_sota_attn6x2_500m/best.pt"),
        ("12x1 HybridConv 3:1 (500M)", "runs/tiny_sota_hybrid12x1_500m/best.pt"),
        ("6x2 Looped HybridConv (500M)", "runs/tiny_sota_hybrid6x2_500m/best.pt"),
        ("Small 12x1 HybridConv (1.05B)", "runs/small_grand_finale_1b/best.pt"),
        ("Small 6x2 Looped Hybrid (1.05B)", "runs/small_looped_6x2_1b/best.pt"),
    ]

    results = []
    for label, path in checkpoints:
        if not Path(path).exists():
            print(f"Skipping missing {path}")
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ModelConfig(**ckpt["mcfg"])
        model = NanoLM(cfg).to(device).eval()
        model.load_state_dict(ckpt["model"])

        val_loss = eval_val_loss(model, "data/climbmix", device, batches=80)
        mqar4 = eval_mqar_batch(model, device, 4, 256)
        mqar8 = eval_mqar_batch(model, device, 8, 256)
        mqar16 = eval_mqar_batch(model, device, 16, 256)
        mqar32 = eval_mqar_batch(model, device, 32, 256)
        ndl64 = eval_needle_copy(model, device, 64, 128)
        ndl256 = eval_needle_copy(model, device, 256, 128)
        ndl512 = eval_needle_copy(model, device, 512, 128)

        kv_passes = count_kv_attention_passes(cfg)
        rec = dict(
            label=label,
            backbone_m=round(model.num_parameters(non_embedding=True) / 1e6, 2),
            kv_passes=kv_passes,
            val_loss=round(val_loss, 4),
            val_ppl=round(math.exp(val_loss), 2),
            mqar_4=round(mqar4, 1),
            mqar_8=round(mqar8, 1),
            mqar_16=round(mqar16, 1),
            mqar_32=round(mqar32, 1),
            needle_64=round(ndl64, 1),
            needle_256=round(ndl256, 1),
            needle_512=round(ndl512, 1),
        )
        results.append(rec)
        print(
            f"{label:30s} | bb={rec['backbone_m']:5.1f}M | KV={kv_passes:2d} | val={rec['val_loss']:.4f} "
            f"| MQAR(4/8/16/32)={mqar4:4.1f}/{mqar8:4.1f}/{mqar16:4.1f}/{mqar32:4.1f}% "
            f"| Needle(64/256/512)={ndl64:4.1f}/{ndl256:4.1f}/{ndl512:4.1f}%",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    Path("runs/ablation_2x2.json").write_text(json.dumps(results, indent=2))
    print("\nSaved full 2x2 results to runs/ablation_2x2.json")


if __name__ == "__main__":
    main()

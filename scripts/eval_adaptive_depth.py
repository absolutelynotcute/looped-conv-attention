#!/usr/bin/env python3
"""Evaluate adaptive-depth pilot checkpoints (A–E) at BOTH 1-pass and 2-pass inference.

Metrics per run & inference depth:
  - Stack-Edu held-out val_loss (overall)
  - FIM middle-span val_loss (tokens strictly after `<FIM_MID>` up to `<|endoftext|>`)
  - MQAR-16 & MQAR-32 exact-match recall
  - Needle-in-a-Haystack (64, 256, 512 tokens)
  - Wall-clock train_sec, compile_sec, avg tok/s, peak VRAM, mean grad norm (from run_summary.json)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from trans1.config import ModelConfig
from trans1.data import PackedShardLoader
from trans1.model import NanoLM


@torch.no_grad()
def eval_code_and_fim_loss(
    model: NanoLM,
    val_bin: Path,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    n_loops: int,
    device: torch.device,
) -> tuple[float, float, int]:
    """Compute overall val_loss and FIM middle-span loss at a specific inference depth."""
    enc = tiktoken.get_encoding("gpt2")
    fim_mid_seq = enc.encode_ordinary("<FIM_MID>")
    eot_id = enc._special_tokens["<|endoftext|>"]
    fim_len = len(fim_mid_seq)

    arr = np.memmap(val_bin, dtype=np.uint16, mode="r")
    stride = batch_size * seq_len
    total_loss = 0.0
    total_toks = 0
    fim_loss_sum = 0.0
    fim_tok_cnt = 0

    for bi in range(n_batches):
        base = bi * stride
        if base + stride + 1 >= len(arr):
            break
        xs, ys = [], []
        for b in range(batch_size):
            s = base + b * seq_len
            xs.append(arr[s : s + seq_len].astype(np.int64))
            ys.append(arr[s + 1 : s + 1 + seq_len].astype(np.int64))
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(x, y, n_loops_override=n_loops)
        per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none").view(batch_size, seq_len)
        total_loss += per_tok.sum().item()
        total_toks += per_tok.numel()

        # Identify tokens belonging to FIM middle spans (after `<FIM_MID>` until `<|endoftext|>`)
        x_np = x.cpu().numpy()
        for b in range(batch_size):
            row = x_np[b]
            in_fim = False
            i = 0
            while i < seq_len:
                if not in_fim and i + fim_len <= seq_len and row[i] == fim_mid_seq[0]:
                    if row[i : i + fim_len].tolist() == fim_mid_seq:
                        in_fim = True
                        i += fim_len
                        continue
                if in_fim:
                    if row[i] == eot_id:
                        in_fim = False
                    else:
                        fim_loss_sum += per_tok[b, i].item()
                        fim_tok_cnt += 1
                i += 1

    overall = total_loss / max(1, total_toks)
    fim_loss = fim_loss_sum / max(1, fim_tok_cnt) if fim_tok_cnt > 0 else float("nan")
    return overall, fim_loss, fim_tok_cnt


@torch.no_grad()
def eval_mqar(model: NanoLM, n_pairs: int, n_loops: int, device: torch.device, trials: int = 128) -> float:
    rng = torch.Generator(device=device).manual_seed(1337 + n_pairs)
    correct = 0
    bsz = 32
    for _ in range(trials // bsz):
        keys = torch.randint(1000, 20000, (bsz, n_pairs), generator=rng, device=device)
        vals = torch.randint(20000, 40000, (bsz, n_pairs), generator=rng, device=device)
        q_idx = torch.randint(0, n_pairs, (bsz,), generator=rng, device=device)
        seq = torch.empty((bsz, 2 * n_pairs + 1), dtype=torch.long, device=device)
        seq[:, 0 : 2 * n_pairs : 2] = keys
        seq[:, 1 : 2 * n_pairs : 2] = vals
        seq[:, -1] = keys[torch.arange(bsz, device=device), q_idx]
        target = vals[torch.arange(bsz, device=device), q_idx]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(seq, n_loops_override=n_loops)
        pred = logits[:, -1, :].argmax(dim=-1)
        correct += (pred == target).sum().item()
    return 100.0 * correct / ((trials // bsz) * bsz)


@torch.no_grad()
def eval_needle(model: NanoLM, haystack_len: int, n_loops: int, device: torch.device, trials: int = 128) -> float:
    rng = torch.Generator(device=device).manual_seed(9001 + haystack_len)
    correct = 0
    bsz = 32
    for _ in range(trials // bsz):
        hay = torch.randint(500, 15000, (bsz, haystack_len), generator=rng, device=device)
        key = torch.randint(25000, 35000, (bsz, 1), generator=rng, device=device)
        val = torch.randint(35000, 45000, (bsz, 1), generator=rng, device=device)
        pos = torch.randint(0, haystack_len - 2, (bsz,), generator=rng, device=device)
        for b in range(bsz):
            p = int(pos[b].item())
            hay[b, p] = key[b, 0]
            hay[b, p + 1] = val[b, 0]
        seq = torch.cat([hay, key], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(seq, n_loops_override=n_loops)
        pred = logits[:, -1, :].argmax(dim=-1)
        correct += (pred == val[:, 0]).sum().item()
    return 100.0 * correct / ((trials // bsz) * bsz)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate adaptive-depth pilot runs at 1-pass and 2-pass.")
    ap.add_argument("--runs-root", default="runs/adaptive_pilot")
    ap.add_argument("--val-bin", default="/run/media/tim/New Volume/training-data/stack_edu_fim/val_000000.bin")
    ap.add_argument("--eval-batches", type=int, default=60)
    ap.add_argument("--out", default="results/adaptive_depth_pilot.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_root = Path(args.runs_root)
    val_bin = Path(args.val_bin)
    run_names = [
        ("A_full", "A: Full 6x2"),
        ("B_mixed", "B: Mixed 62.5% 1p"),
        ("C_late", "C: Late 60/40"),
        ("D_trunc50", "D: Trunc50 pass-1"),
        ("E_combined", "E: Combined sched"),
        ("F_trunc100_late", "F: Trunc100->Full"),
        ("F_equal_time", "F*: Equal-time (120M)"),
    ]

    results: list[dict[str, Any]] = []
    for folder, label in run_names:
        rdir = runs_root / folder
        ckpt_path = rdir / "best.pt"
        if not ckpt_path.exists():
            print(f"[skip] missing {ckpt_path}")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        mcfg = ModelConfig(**ckpt["mcfg"])
        model = NanoLM(mcfg).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        summary = json.loads((rdir / "run_summary.json").read_text()) if (rdir / "run_summary.json").exists() else {}
        entry: dict[str, Any] = {"name": folder, "label": label, "summary": summary, "eval": {}}

        for depth in (1, 2):
            vloss, floss, ftoks = eval_code_and_fim_loss(model, val_bin, mcfg.seq_len, 8, args.eval_batches, depth, device)
            mq16 = eval_mqar(model, 16, depth, device)
            mq32 = eval_mqar(model, 32, depth, device)
            n64 = eval_needle(model, 64, depth, device)
            n256 = eval_needle(model, 256, depth, device)
            n512 = eval_needle(model, 512, depth, device)
            entry["eval"][f"{depth}pass"] = {
                "val_loss": round(vloss, 4),
                "fim_mid_loss": round(floss, 4),
                "fim_toks": ftoks,
                "mqar_16": round(mq16, 1),
                "mqar_32": round(mq32, 1),
                "needle_64": round(n64, 1),
                "needle_256": round(n256, 1),
                "needle_512": round(n512, 1),
            }
        results.append(entry)
        e1, e2 = entry["eval"]["1pass"], entry["eval"]["2pass"]
        print(
            f"{label:20s} | train={summary.get('train_sec',0)/60:5.1f}m | tok/s={summary.get('avg_tok_per_sec',0):7.0f} | VRAM={summary.get('peak_vram_gb',0):.2f}G "
            f"|| 2p: val={e2['val_loss']:.4f} fim={e2['fim_mid_loss']:.4f} mq32={e2['mqar_32']:4.1f}% n512={e2['needle_512']:4.1f}% "
            f"|| 1p: val={e1['val_loss']:.4f} fim={e1['fim_mid_loss']:.4f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

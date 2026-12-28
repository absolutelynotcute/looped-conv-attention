#!/usr/bin/env python3
"""
Assistant-masked Chat Supervised Fine-Tuning (SFT) for trans1 checkpoints.

Streams clean conversations from `HuggingFaceTB/smol-smoltalk`, formats them as:
    User: <msg>\nAssistant: <reply><|endoftext|>\n
and masks all User/system/padding tokens with -100 so loss is computed ONLY on
Assistant replies + EOS stopping.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tiktoken
import torch
from datasets import load_dataset
from tqdm import tqdm

from trans1.config import ModelConfig
from trans1.model import NanoLM
from trans1.optim import build_optimizers


def build_sft_examples(
    max_examples: int,
    max_seq_len: int,
    enc: tiktoken.Encoding,
) -> list[tuple[list[int], list[int]]]:
    """Stream & tokenize chat conversations into (input_ids, target_ids) with -100 masking."""
    eot = enc._special_tokens["<|endoftext|>"]
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)

    examples: list[tuple[list[int], list[int]]] = []
    pbar = tqdm(total=max_examples, desc="Streaming smol-smoltalk")
    for row in ds:
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue

        tokens: list[int] = []
        mask: list[bool] = []  # True = compute loss (assistant tokens)
        valid = False

        for msg in msgs:
            role = msg.get("role", "")
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                prefix = enc.encode_ordinary(f"System: {content}\n")
                tokens.extend(prefix)
                mask.extend([False] * len(prefix))
            elif role == "user":
                u_toks = enc.encode_ordinary(f"User: {content}\nAssistant:")
                tokens.extend(u_toks)
                mask.extend([False] * len(u_toks))
            elif role == "assistant":
                a_toks = enc.encode_ordinary(f" {content}") + [eot]
                tokens.extend(a_toks)
                mask.extend([True] * len(a_toks))
                nl = enc.encode_ordinary("\n")
                tokens.extend(nl)
                mask.extend([False] * len(nl))
                valid = True

        if not valid or len(tokens) < 16 or len(tokens) > max_seq_len + 1:
            continue

        x = tokens[:-1]
        y = [t if m else -100 for t, m in zip(tokens[1:], mask[1:])]
        if any(t != -100 for t in y):
            examples.append((x, y))
            pbar.update(1)
            if len(examples) >= max_examples:
                break

    pbar.close()
    return examples


def collate_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in batch)
    # Pad to multiple of 64 for clean Tensor Core shapes
    max_len = min(1024, ((max_len + 63) // 64) * 64)
    B = len(batch)
    xs = torch.full((B, max_len), pad_id, dtype=torch.long)
    ys = torch.full((B, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        n = min(len(x), max_len)
        xs[i, :n] = torch.tensor(x[:n], dtype=torch.long)
        ys[i, :n] = torch.tensor(y[:n], dtype=torch.long)
    return xs.to(device, non_blocking=True), ys.to(device, non_blocking=True)


@torch.no_grad()
def eval_sft(model: NanoLM, val_examples: list, batch_size: int, pad_id: int, device: torch.device) -> float:
    model.eval()
    losses = []
    for i in range(0, len(val_examples), batch_size):
        x, y = collate_batch(val_examples[i : i + batch_size], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    p = argparse.ArgumentParser(description="Assistant-masked Chat-SFT for trans1.")
    p.add_argument("--ckpt", type=str, default="runs/small_grand_finale_1b/best.pt")
    p.add_argument("--out-dir", type=str, default="runs/small_grand_finale_sft")
    p.add_argument("--examples", type=int, default=20000, help="Number of chat conversations to stream")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--muon-lr", type=float, default=0.003)
    p.add_argument("--emb-lr", type=float, default=0.0005)
    p.add_argument("--head-lr", type=float, default=0.0005)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading pretrained checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    mcfg = ModelConfig(**ckpt["mcfg"])
    model = NanoLM(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded {mcfg.mixer} ({model.num_parameters() / 1e6:.2f}M params, pretrain val_loss={ckpt.get('val_loss', 'n/a')})")

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    all_examples = build_sft_examples(args.examples, mcfg.seq_len, enc)
    rng = random.Random(args.seed)
    rng.shuffle(all_examples)

    val_n = min(400, max(64, len(all_examples) // 50))
    val_examples = all_examples[:val_n]
    train_examples = all_examples[val_n:]
    print(f"SFT split: train={len(train_examples):,} convs | val={len(val_examples):,} convs")

    optimizers = build_optimizers(
        model,
        muon_lr=args.muon_lr,
        muon_momentum=0.90,
        emb_lr=args.emb_lr,
        head_lr=args.head_lr,
        weight_decay=0.01,
        scale_mode="spectral",
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    eff_bs = args.micro_batch_size * args.grad_accum_steps
    steps_per_epoch = len(train_examples) // eff_bs
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(20, total_steps // 15)

    init_val = eval_sft(model, val_examples, args.micro_batch_size, eot, device)
    print(f"Initial SFT val_loss (before tuning): {init_val:.4f}")
    best_val = init_val

    model.train()
    global_step = 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_examples)
        for s in range(steps_per_epoch):
            global_step += 1
            if global_step <= warmup_steps:
                lr_mult = global_step / warmup_steps
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            for opt, group_lrs in zip(optimizers, base_lrs):
                for g, blr in zip(opt.param_groups, group_lrs):
                    g["lr"] = blr * lr_mult

            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            loss_accum = 0.0
            base_idx = s * eff_bs
            for micro in range(args.grad_accum_steps):
                chunk = train_examples[base_idx + micro * args.micro_batch_size : base_idx + (micro + 1) * args.micro_batch_size]
                x, y = collate_batch(chunk, eot, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, loss = model(x, y)
                    (loss / args.grad_accum_steps).backward()
                loss_accum += loss.item() / args.grad_accum_steps

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in optimizers:
                opt.step()

            if global_step == 1 or global_step % 50 == 0 or global_step == total_steps:
                dt = time.perf_counter() - t0
                print(
                    f"epoch {epoch}/{args.epochs} step {global_step:4d}/{total_steps} "
                    f"| sft_loss {loss_accum:.4f} | lr_x {lr_mult:.3f} | {dt:.1f}s"
                )
                t0 = time.perf_counter()

            if global_step % 200 == 0 or global_step == total_steps:
                vloss = eval_sft(model, val_examples, args.micro_batch_size, eot, device)
                print(f"  [sft eval] step {global_step:4d} | val_loss {vloss:.4f} | val_ppl {math.exp(min(vloss, 20)):.2f}")
                if vloss < best_val:
                    best_val = vloss
                    torch.save(
                        {"step": global_step, "model": model.state_dict(), "mcfg": ckpt["mcfg"], "val_loss": vloss},
                        out_dir / "best.pt",
                    )

    print(f"SFT complete! Best val_loss={best_val:.4f} saved to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

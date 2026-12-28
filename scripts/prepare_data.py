#!/usr/bin/env python3
"""
Stream a clean pretraining dataset from HuggingFace and tokenize it into compact
uint16 binary shards (~2 GB per 1B tokens, zero HF cache bloat).

Supported datasets:
  - climbmix       : karpathy/climbmix-400b-shuffle (NVIDIA ClimbMix, late-2026 SOTA mixture)
  - fineweb-edu    : HuggingFaceFW/fineweb-edu (sample-10BT, clean educational web text)
  - simplestories  : SimpleStories/SimpleStories (fast debugging / Phase-2 sanity checks)
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


DATASET_SPECS = {
    "climbmix": dict(path="karpathy/climbmix-400b-shuffle", name=None, split="train", text_col="text", shuffle=False),
    "fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", text_col="text", shuffle=False),
    "simplestories": dict(path="SimpleStories/SimpleStories", name=None, split="train", text_col="story", shuffle=False),
    "wikipedia": dict(path="wikimedia/wikipedia", name="20231101.en", split="train", text_col="text", title_col="title", shuffle=True),
    "stack-edu": dict(path="HuggingFaceTB/stack-edu", name="Python", split="train", text_col="text", shuffle=True),
}


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare pre-tokenized uint16 shards for trans1.")
    p.add_argument("--dataset", choices=list(DATASET_SPECS), default="climbmix")
    p.add_argument("--out-dir", type=str, default=None, help="Output dir (default: data/<dataset>)")
    p.add_argument("--tokens", type=int, default=100_000_000, help="Total tokens to write (100M = ~200MB)")
    p.add_argument("--val-tokens", type=int, default=5_000_000, help="Tokens reserved for val_000000.bin")
    p.add_argument("--shard-size", type=int, default=50_000_000, help="Tokens per train shard (50M = 100MB)")
    p.add_argument("--subset", type=str, default=None, help="Optional HF dataset config/subset override (e.g. 'JavaScript', 'C++' for stack-edu)")
    p.add_argument("--fim-rate", type=float, default=0.0, help="Fill-in-the-Middle probability for code pretraining (e.g. 0.5)")
    args = p.parse_args()

    out_dir = Path(args.out_dir or f"data/{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = dict(DATASET_SPECS[args.dataset])
    if args.subset is not None:
        spec["name"] = args.subset
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    fim_rng = random.Random(42)

    print(f"Streaming {spec['path']} (config={spec['name']}) -> {out_dir}")
    print(f"Target: {args.tokens:,} total tokens ({args.tokens * 2 / 1e6:.1f} MB on disk as uint16)")

    ds = load_dataset(spec["path"], name=spec["name"], split=spec["split"], streaming=True)
    if spec.get("shuffle"):
        ds = ds.shuffle(seed=42, buffer_size=5000)

    val_target = min(args.val_tokens, max(1_000_000, args.tokens // 10))
    train_target = args.tokens - val_target

    buf = np.empty(max(val_target, args.shard_size), dtype=np.uint16)
    buf_pos = 0
    writing_val = True
    shard_idx = 1
    written_total = 0

    pbar = tqdm(total=args.tokens, unit="tok", unit_scale=True, desc=f"Tokenizing {args.dataset}")

    def flush(path: Path, count: int) -> None:
        buf[:count].tofile(path)

    for row in ds:
        text = row.get(spec["text_col"])
        if not text:
            continue
        if spec.get("title_col") and row.get(spec["title_col"]):
            text = f"{row[spec['title_col']]}\n\n{text}"
        if args.fim_rate > 0.0 and len(text) > 120 and fim_rng.random() < args.fim_rate:
            # PSM Fill-in-the-Middle transform for coding models (no extra vocab tokens needed)
            a = fim_rng.randint(20, len(text) // 2)
            b = fim_rng.randint(a + 20, len(text) - 20)
            text = f"<FIM_PRE>{text[:a]}<FIM_SUF>{text[b:]}<FIM_MID>{text[a:b]}"
        toks = enc.encode_ordinary(text)
        toks.append(eot)
        arr = np.asarray(toks, dtype=np.uint16)

        offset = 0
        while offset < len(arr) and written_total < args.tokens:
            limit = val_target if writing_val else min(args.shard_size, train_target - (written_total - val_target) + buf_pos)
            space = limit - buf_pos
            take = min(space, len(arr) - offset, args.tokens - written_total)
            buf[buf_pos : buf_pos + take] = arr[offset : offset + take]
            buf_pos += take
            offset += take
            written_total += take
            pbar.update(take)

            if buf_pos >= limit:
                if writing_val:
                    flush(out_dir / "val_000000.bin", buf_pos)
                    writing_val = False
                else:
                    flush(out_dir / f"train_{shard_idx:06d}.bin", buf_pos)
                    shard_idx += 1
                buf_pos = 0

        if written_total >= args.tokens:
            break

    if buf_pos > 0:
        path = out_dir / ("val_000000.bin" if writing_val else f"train_{shard_idx:06d}.bin")
        flush(path, buf_pos)

    pbar.close()
    print(f"Done! Wrote {written_total:,} tokens to {out_dir}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()

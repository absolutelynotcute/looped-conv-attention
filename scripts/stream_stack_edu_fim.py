#!/usr/bin/env python3
"""Stream & hydrate HuggingFaceTB/stack-edu (Python, Rust, C) from Software Heritage S3
with Fill-in-the-Middle (FIM) into compact uint16 binary shards.

`HuggingFaceTB/stack-edu` stores `blob_id` pointers to Software Heritage's public S3
bucket (`https://softwareheritage.s3.amazonaws.com/content/<blob_id>`, gzipped).
This script interleaves the requested languages, hydrates blobs concurrently with
HTTP keep-alive pooling, applies PSM FIM (`<FIM_PRE>...<FIM_SUF>...<FIM_MID>...`),
and writes `val_000000.bin` + `train_XXXXXX.bin` uint16 shards.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import random
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import requests
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


SWH_URL = "https://softwareheritage.s3.amazonaws.com/content/{blob_id}"
_thread_local = threading.local()


def _get_session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=2)
        s.mount("https://", adapter)
        _thread_local.session = s
    return s


def fetch_blob(item: tuple[str, str, str]) -> tuple[str, str, str | None]:
    lang, path, blob_id = item
    sess = _get_session()
    try:
        r = sess.get(SWH_URL.format(blob_id=blob_id), timeout=15)
        if r.status_code != 200:
            return lang, path, None
        text = gzip.decompress(r.content).decode("utf-8", errors="replace")
        return lang, path, text
    except Exception:
        return lang, path, None


def interleaved_rows(languages: list[str], min_score: int, max_bytes: int) -> Iterator[tuple[str, str, str]]:
    iters = []
    for lang in languages:
        ds = load_dataset("HuggingFaceTB/stack-edu", name=lang, split="train", streaming=True)
        ds = ds.shuffle(seed=42, buffer_size=2000)
        iters.append((lang, iter(ds)))

    active = list(iters)
    while active:
        next_active = []
        for lang, it in active:
            try:
                while True:
                    row = next(it)
                    if int(row.get("int_score") or 0) < min_score:
                        continue
                    lb = int(row.get("length_bytes") or 0)
                    if lb < 80 or lb > max_bytes:
                        continue
                    blob_id = row.get("blob_id")
                    if not blob_id:
                        continue
                    yield (lang, str(row.get("path") or ""), str(blob_id))
                    break
                next_active.append((lang, it))
            except StopIteration:
                continue
        active = next_active


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream & hydrate Stack-Edu with FIM into uint16 shards.")
    ap.add_argument("--languages", nargs="+", default=["Python", "Rust", "C"])
    ap.add_argument("--out-dir", default="/run/media/tim/New Volume/training-data/stack_edu_fim")
    ap.add_argument("--tokens", type=int, default=200_000_000, help="Total tokens to write (200M = ~400MB)")
    ap.add_argument("--val-tokens", type=int, default=5_000_000)
    ap.add_argument("--shard-size", type=int, default=50_000_000)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--min-score", type=int, default=3)
    ap.add_argument("--max-bytes", type=int, default=120_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    fim_rng = random.Random(42)

    val_target = min(args.val_tokens, max(1_000_000, args.tokens // 20))
    train_target = args.tokens - val_target

    buf = np.empty(max(val_target, args.shard_size), dtype=np.uint16)
    buf_pos = 0
    writing_val = True
    shard_idx = 1
    written_total = 0

    lang_docs = Counter()
    lang_toks = Counter()
    fim_docs = 0
    failed_blobs = 0
    t0 = time.monotonic()

    print(
        f"Streaming Stack-Edu ({', '.join(args.languages)}) | FIM={args.fim_rate:.0%} "
        f"| target={args.tokens:,} toks -> {out_dir}",
        flush=True,
    )

    pbar = tqdm(total=args.tokens, unit="tok", unit_scale=True, desc="Stack-Edu FIM")
    row_gen = interleaved_rows(args.languages, args.min_score, args.max_bytes)

    def flush(path: Path, count: int) -> None:
        buf[:count].tofile(path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        while written_total < args.tokens:
            batch = []
            for _ in range(args.batch_size):
                try:
                    batch.append(next(row_gen))
                except StopIteration:
                    break
            if not batch:
                break

            for lang, path, text in pool.map(fetch_blob, batch):
                if not text or len(text) < 80:
                    failed_blobs += 1
                    continue
                if args.fim_rate > 0.0 and len(text) > 120 and fim_rng.random() < args.fim_rate:
                    a = fim_rng.randint(20, len(text) // 2)
                    b = fim_rng.randint(a + 20, len(text) - 20)
                    text = f"<FIM_PRE>{text[:a]}<FIM_SUF>{text[b:]}<FIM_MID>{text[a:b]}"
                    fim_docs += 1

                toks = enc.encode_ordinary(text)
                toks.append(eot)
                arr = np.asarray(toks, dtype=np.uint16)
                lang_docs[lang] += 1
                lang_toks[lang] += len(arr)

                offset = 0
                while offset < len(arr) and written_total < args.tokens:
                    limit = (
                        val_target
                        if writing_val
                        else min(args.shard_size, train_target - (written_total - val_target) + buf_pos)
                    )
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
    elapsed = time.monotonic() - t0
    stats = {
        "languages": args.languages,
        "fim_rate": args.fim_rate,
        "total_tokens": written_total,
        "val_tokens": val_target,
        "train_shards": shard_idx - 1 + (1 if (not writing_val and buf_pos > 0) else 0),
        "docs_by_lang": dict(lang_docs),
        "tokens_by_lang": dict(lang_toks),
        "fim_docs": fim_docs,
        "failed_blobs": failed_blobs,
        "elapsed_sec": round(elapsed, 1),
        "tok_per_sec": int(written_total / max(1e-6, elapsed)),
    }
    (out_dir / "stack_edu_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== STACK-EDU FIM COMPLETE ===")
    print(json.dumps(stats, indent=2), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()

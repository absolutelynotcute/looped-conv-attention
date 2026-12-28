from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class PackedShardLoader:
    """
    Zero-overhead memmap loader over pre-tokenized uint16 .bin shards.
    Each shard is a flat 1D array of uint16 GPT-2 token IDs with <|endoftext|> boundaries.
    """

    def __init__(self, data_dir: str | Path, split: str, batch_size: int, seq_len: int, seed: int = 42):
        self.data_dir = Path(data_dir)
        self.split = split
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.shards = sorted(self.data_dir.glob(f"{split}_*.bin"))
        if not self.shards:
            raise FileNotFoundError(
                f"No '{split}_*.bin' shards found in {self.data_dir}. Run scripts/prepare_data.py first."
            )
        self.arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.shards]
        self.lengths = [len(a) for a in self.arrays]
        self.total_tokens = sum(self.lengths)
        self.rng = np.random.default_rng(seed)

        # Sequential cursor for deterministic validation, random sampling for training
        self.shard_idx = 0
        self.pos = 0

    def reset(self) -> None:
        self.shard_idx = 0
        self.pos = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = self.batch_size, self.seq_len
        if self.split == "train":
            # Sample uniformly across shards proportional to shard length
            probs = np.array(self.lengths, dtype=np.float64)
            probs /= probs.sum()
            shard_ids = self.rng.choice(len(self.arrays), size=B, p=probs)
            xs = np.empty((B, T), dtype=np.int64)
            ys = np.empty((B, T), dtype=np.int64)
            for i, sid in enumerate(shard_ids):
                arr = self.arrays[sid]
                max_start = len(arr) - T - 1
                start = int(self.rng.integers(0, max_start))
                chunk = arr[start : start + T + 1]
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]
        else:
            # Deterministic sequential traversal for reproducible val loss
            arr = self.arrays[self.shard_idx]
            need = B * T + 1
            if self.pos + need > len(arr):
                self.shard_idx = (self.shard_idx + 1) % len(self.arrays)
                self.pos = 0
                arr = self.arrays[self.shard_idx]
            buf = arr[self.pos : self.pos + need].astype(np.int64)
            self.pos += B * T
            xs = buf[:-1].reshape(B, T)
            ys = buf[1:].reshape(B, T)

        x = torch.from_numpy(xs)
        y = torch.from_numpy(ys)
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y


@torch.no_grad()
def eval_associative_recall(
    model: torch.nn.Module,
    device: torch.device,
    n_pairs: int = 8,
    n_samples: int = 64,
    vocab_low: int = 1000,
    vocab_high: int = 5000,
) -> float:
    """
    Lightweight zero-shot in-context associative recall probe (MQAR-style).
    Measures exact key->value copying over short context.
    Especially diagnostic in Phase 2 when comparing Attention vs Linear Attention / SSMs / Hybrids.
    """
    model.eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(1337)
    correct = 0
    total = 0
    for _ in range(n_samples):
        # Sample 2 * n_pairs distinct tokens: k1 v1 k2 v2 ... kn vn, then query k_j -> expect v_j
        pool = torch.randperm(vocab_high - vocab_low, generator=rng, device=device)[: 2 * n_pairs] + vocab_low
        keys = pool[:n_pairs]
        vals = pool[n_pairs:]
        seq = torch.stack((keys, vals), dim=1).reshape(-1)
        q_idx = int(torch.randint(0, n_pairs, (1,), generator=rng, device=device).item())
        inp = torch.cat((seq, keys[q_idx : q_idx + 1])).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(inp)
        pred = int(logits[0, -1].argmax().item())
        if pred == int(vals[q_idx].item()):
            correct += 1
        total += 1
    return 100.0 * correct / max(1, total)

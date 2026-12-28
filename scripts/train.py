#!/usr/bin/env python3
"""
SOTA single-GPU (RTX 3090) pretraining loop for trans1:
  - Mixed precision BF16 + torch.compile
  - Muon (2D hidden weights) + fused AdamW (embeddings / head / 1D params)
  - WSD (Warmup - Stable - Decay) learning rate schedule
  - Packed uint16 memmap shards + val loss + associative recall probe + text samples
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tiktoken
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from trans1.config import TrainConfig, get_model_config
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_loader: PackedShardLoader, eval_steps: int, device: torch.device) -> float:
    model.eval()
    val_loader.reset()
    losses = []
    for _ in range(eval_steps):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def parse_args() -> TrainConfig:
    defaults = TrainConfig()
    p = argparse.ArgumentParser(description="Train a SOTA small language model on a single RTX 3090.")
    p.add_argument("--data-dir", type=str, default=defaults.data_dir)
    p.add_argument("--replay-data-dir", type=str, default="", help="Optional replay dataset dir for Continual Pretraining")
    p.add_argument("--replay-ratio", type=float, default=0.25, help="Fraction of batches drawn from replay-data-dir")
    p.add_argument("--init-from", type=str, default="", help="Optional checkpoint path to initialize weights for CPT")
    p.add_argument("--out-dir", type=str, default=defaults.out_dir)
    p.add_argument("--preset", choices=["micro", "tiny", "small", "medium", "1b"], default=defaults.preset)
    p.add_argument("--mixer", type=str, default=defaults.mixer)
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--n-loops", type=int, default=1)
    p.add_argument("--mlp-type", choices=["relu2", "swiglu", "moe"], default="relu2")
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--parallel-block", action="store_true")
    p.add_argument("--mtp-weight", type=float, default=0.0)
    p.add_argument("--logit-softcap", type=float, default=15.0)
    p.add_argument("--seq-len", type=int, default=defaults.seq_len)
    p.add_argument("--micro-batch-size", type=int, default=defaults.micro_batch_size)
    p.add_argument("--grad-accum-steps", type=int, default=defaults.grad_accum_steps)
    p.add_argument("--max-steps", type=int, default=defaults.max_steps)
    p.add_argument("--muon-lr", type=float, default=defaults.muon_lr)
    p.add_argument("--muon-mom-end", type=float, default=defaults.muon_momentum_end)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--cautious", action="store_true")
    p.add_argument("--normuon", action="store_true")
    p.add_argument("--no-nesterov", action="store_true")
    p.add_argument("--scale-mode", choices=["moonlight", "spectral", "rms"], default="moonlight")
    p.add_argument("--emb-lr", type=float, default=defaults.emb_lr)
    p.add_argument("--head-lr", type=float, default=defaults.head_lr)
    p.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    p.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    p.add_argument("--decay-steps", type=int, default=defaults.decay_steps)
    p.add_argument("--log-interval", type=int, default=defaults.log_interval)
    p.add_argument("--eval-interval", type=int, default=defaults.eval_interval)
    p.add_argument("--eval-steps", type=int, default=defaults.eval_steps)
    p.add_argument("--save-interval", type=int, default=defaults.save_interval)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=defaults.seed)
    a = p.parse_args()
    cfg = TrainConfig(
        data_dir=a.data_dir,
        out_dir=a.out_dir,
        preset=a.preset,
        mixer=a.mixer,
        seq_len=a.seq_len,
        micro_batch_size=a.micro_batch_size,
        grad_accum_steps=a.grad_accum_steps,
        max_steps=a.max_steps,
        muon_lr=a.muon_lr,
        muon_momentum_end=a.muon_mom_end,
        emb_lr=a.emb_lr,
        head_lr=a.head_lr,
        weight_decay=a.weight_decay,
        warmup_steps=a.warmup_steps,
        decay_steps=a.decay_steps,
        log_interval=a.log_interval,
        eval_interval=a.eval_interval,
        eval_steps=a.eval_steps,
        save_interval=a.save_interval,
        compile=not a.no_compile,
        seed=a.seed,
    )
    extras = dict(
        init_from=a.init_from,
        replay_data_dir=a.replay_data_dir,
        replay_ratio=a.replay_ratio,
        n_layer=a.n_layer,
        n_loops=a.n_loops,
        mlp_type=a.mlp_type,
        mlp_ratio=a.mlp_ratio,
        parallel_block=a.parallel_block,
        mtp_weight=a.mtp_weight,
        logit_softcap=a.logit_softcap,
        ns_steps=a.ns_steps,
        cautious=a.cautious,
        normuon=a.normuon,
        nesterov=not a.no_nesterov,
        scale_mode=a.scale_mode,
    )
    return cfg, extras


def main() -> None:
    tcfg, extras = parse_args()

    # Auto-detect multi-GPU torchrun DDP (works identically on 1 GPU or 8xH100 / multi-node!)
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_master = rank == 0

    torch.manual_seed(tcfg.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(tcfg.seed + rank)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(tcfg.out_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)

    m_overrides = dict(
        mixer=tcfg.mixer,
        seq_len=tcfg.seq_len,
        mlp_type=extras["mlp_type"],
        mlp_ratio=extras["mlp_ratio"],
        parallel_block=extras["parallel_block"],
        mtp_weight=extras["mtp_weight"],
        logit_softcap=extras["logit_softcap"],
        n_loops=extras["n_loops"],
    )
    if extras["n_layer"] is not None:
        m_overrides["n_layer"] = extras["n_layer"]
    if extras["init_from"]:
        ckpt = torch.load(extras["init_from"], map_location="cpu", weights_only=True)
        mcfg = get_model_config(tcfg.preset, **m_overrides)
        # Preserve exact architecture from pretrained checkpoint
        from trans1.config import ModelConfig
        mcfg = ModelConfig(**ckpt["mcfg"])
        raw_model = NanoLM(mcfg).to(device)
        raw_model.load_state_dict(ckpt["model"])
        print(f"Initialized weights from {extras['init_from']} (prev val_loss={ckpt.get('val_loss', 'n/a')})")
    else:
        mcfg = get_model_config(tcfg.preset, **m_overrides)
        raw_model = NanoLM(mcfg).to(device)

    tokens_per_step = tcfg.micro_batch_size * tcfg.grad_accum_steps * tcfg.seq_len * world_size
    total_tokens = tokens_per_step * tcfg.max_steps

    if is_master:
        print(
            f"Model: preset={tcfg.preset} mixer={mcfg.mixer} "
            f"params={raw_model.num_parameters() / 1e6:.2f}M "
            f"(non-emb={raw_model.num_parameters(non_embedding=True) / 1e6:.2f}M)"
        )
        print(
            f"Train: device={device} world_size={world_size} bf16=True compile={tcfg.compile} "
            f"tokens/step={tokens_per_step:,} max_steps={tcfg.max_steps:,} total_tokens={total_tokens / 1e6:.1f}M"
        )

    compiled: torch.nn.Module = torch.compile(raw_model) if (tcfg.compile and device.type == "cuda") else raw_model
    model: torch.nn.Module = DDP(compiled, device_ids=[local_rank]) if ddp else compiled

    train_loader = PackedShardLoader(tcfg.data_dir, "train", tcfg.micro_batch_size, tcfg.seq_len, seed=tcfg.seed + rank * 1009)
    val_loader = PackedShardLoader(tcfg.data_dir, "val", tcfg.micro_batch_size, tcfg.seq_len, seed=tcfg.seed + 1)
    replay_loader = (
        PackedShardLoader(extras["replay_data_dir"], "train", tcfg.micro_batch_size, tcfg.seq_len, seed=tcfg.seed + 2 + rank * 1009)
        if extras["replay_data_dir"]
        else None
    )
    if is_master:
        print(
            f"Data:  train={train_loader.total_tokens / 1e6:.1f}M tok | val={val_loader.total_tokens / 1e6:.1f}M tok"
            + (f" | replay={replay_loader.total_tokens / 1e6:.1f}M tok ({extras['replay_ratio']:.0%})" if replay_loader else "")
        )

    optimizers = build_optimizers(
        raw_model,
        muon_lr=tcfg.muon_lr,
        muon_momentum=tcfg.muon_momentum_start,
        emb_lr=tcfg.emb_lr,
        head_lr=tcfg.head_lr,
        weight_decay=tcfg.weight_decay,
        ns_steps=extras["ns_steps"],
        nesterov=extras["nesterov"],
        cautious=extras["cautious"],
        normuon=extras["normuon"],
        scale_mode=extras["scale_mode"],
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    if is_master:
        (out_dir / "config.json").write_text(
            json.dumps({"model": asdict(mcfg), "train": asdict(tcfg)}, indent=2)
        )
    metrics_path = out_dir / "metrics.jsonl"
    enc = tiktoken.get_encoding("gpt2")

    model.train()
    t0 = time.perf_counter()
    tokens_since_log = 0
    best_val = float("inf")

    for step in range(1, tcfg.max_steps + 1):
        lr_mult = wsd_lr_multiplier(step - 1, tcfg.max_steps, tcfg.warmup_steps, tcfg.decay_steps, tcfg.min_lr_ratio)
        muon_mom = muon_momentum_schedule(
            step - 1, tcfg.muon_momentum_start, tcfg.muon_momentum_end, tcfg.muon_momentum_warmup
        )
        for opt, group_lrs in zip(optimizers, base_lrs):
            for g, base_lr in zip(opt.param_groups, group_lrs):
                g["lr"] = base_lr * lr_mult
                if isinstance(opt, Muon):
                    g["momentum"] = muon_mom

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        loss_accum = 0.0
        n_replay = int(round(tcfg.grad_accum_steps * extras["replay_ratio"])) if replay_loader is not None else 0
        for micro_i in range(tcfg.grad_accum_steps):
            loader = replay_loader if (replay_loader is not None and micro_i < n_replay) else train_loader
            x, y = loader.next_batch(device)
            sync_ctx = model.no_sync() if (ddp and micro_i < tcfg.grad_accum_steps - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, loss = model(x, y)
                    scaled_loss = loss / tcfg.grad_accum_steps
                scaled_loss.backward()
            loss_accum += loss.item() / tcfg.grad_accum_steps

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip).item()
        for opt in optimizers:
            opt.step()

        tokens_since_log += tokens_per_step

        if is_master and (step == 1 or step % tcfg.log_interval == 0 or step == tcfg.max_steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tok_s = tokens_since_log / max(dt, 1e-6)
            mfu = raw_model.estimate_mfu(tok_s)
            vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(
                f"step {step:5d}/{tcfg.max_steps} | loss {loss_accum:.4f} | ppl {math.exp(min(loss_accum, 20)):7.2f} "
                f"| lr_x {lr_mult:.3f} | gnorm {grad_norm:.2f} | {tok_s:8.0f} tok/s | MFU {mfu:4.1f}% | VRAM {vram_gb:.2f}GB"
            )
            with metrics_path.open("a") as f:
                f.write(
                    json.dumps(
                        dict(step=step, train_loss=loss_accum, tok_s=tok_s, mfu=mfu, lr_mult=lr_mult, vram_gb=vram_gb)
                    )
                    + "\n"
                )
            t0 = time.perf_counter()
            tokens_since_log = 0

        if is_master and (step % tcfg.eval_interval == 0 or step == tcfg.max_steps):
            val_loss = evaluate(compiled, val_loader, tcfg.eval_steps, device)
            recall_acc = eval_associative_recall(raw_model, device)
            print(
                f"  [eval] step {step:5d} | val_loss {val_loss:.4f} | val_ppl {math.exp(min(val_loss, 20)):7.2f} "
                f"| mqar_8 {recall_acc:5.1f}%"
            )
            with metrics_path.open("a") as f:
                f.write(json.dumps(dict(step=step, val_loss=val_loss, mqar_8=recall_acc)) + "\n")

            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {"step": step, "model": raw_model.state_dict(), "mcfg": asdict(mcfg), "val_loss": val_loss},
                    out_dir / "best.pt",
                )

            # Qualitative sample
            prompt_ids = torch.tensor([enc.encode_ordinary(tcfg.sample_prompt)], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                gen = raw_model.generate(prompt_ids, max_new_tokens=50, temperature=0.8, top_k=40)
            text = enc.decode(gen[0].tolist()).replace("\n", " ")
            print(f"  [sample] {text[:220]}")
            model.train()
            t0 = time.perf_counter()
            tokens_since_log = 0

        if is_master and step % tcfg.save_interval == 0:
            torch.save(
                {"step": step, "model": raw_model.state_dict(), "mcfg": asdict(mcfg)},
                out_dir / f"ckpt_{step:06d}.pt",
            )

    if is_master:
        print(f"Training complete. Best val_loss={best_val:.4f}. Artifacts in {out_dir}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

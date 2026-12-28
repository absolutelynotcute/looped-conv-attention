#!/usr/bin/env python3
"""
AWS Trainium2 (trn2.3xlarge / trn2.48xlarge) PyTorch/XLA trainer for looped-conv-attention.

Key Trainium2 / Spot-instance features:
  - Native PyTorch/XLA distributed data parallel across all NeuronCores
    (4 cores on trn2.3xlarge, 64 cores on trn2.48xlarge)
  - 100% pure PyTorch `hybrid_conv_3_1` + Spectral-Muon (zero CUDA/Triton deps!)
  - Static tensor shapes + explicit `xm.mark_step()` boundaries for clean Neuron compilation
  - Async S3 checkpointing every --save-minutes (default 15 min) + `--resume`
  - Background EC2 IMDSv2 2-minute spot-interruption watcher -> emergency S3 flush & clean exit

Launch on trn2.48xlarge (64 NeuronCores):
  torchrun --nproc_per_node=64 scripts/train_trn2.py \
    --data-dir data/stack-edu --replay-data-dir data/climbmix --replay-ratio 0.4 \
    --out-dir runs/1b_looped12x2_trn2 --s3-uri s3://YOUR-BUCKET/looped-conv-1b --resume \
    --preset 1b --mixer hybrid_conv_3_1 --n-layer 12 --n-loops 2 --seq-len 4096 \
    --micro-batch-size 1 --grad-accum-steps 2 --max-steps 40000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TRANS1_NO_COMPILE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.distributed as dist

try:
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.xla_backend  # noqa: F401
    import torch_xla.runtime as xr
except ImportError as exc:
    raise ImportError(
        "scripts/train_trn2.py requires AWS Neuron SDK / torch_xla.\n"
        "Run on an AWS Deep Learning AMI Neuron (PyTorch) on trn2.3xlarge or trn2.48xlarge."
    ) from exc

from trans1.config import get_model_config
from trans1.data import PackedShardLoader
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


def _start_spot_watcher(stop_event: threading.Event, is_master: bool) -> None:
    """Poll EC2 IMDSv2 spot interruption endpoint every 5s; set stop_event on 2-min warning."""
    if not is_master:
        return

    def _poll() -> None:
        while not stop_event.is_set():
            try:
                tok_req = urllib.request.Request(
                    "http://169.254.169.254/latest/api/token",
                    method="PUT",
                    headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
                )
                with urllib.request.urlopen(tok_req, timeout=1.5) as resp:
                    token = resp.read().decode().strip()
                act_req = urllib.request.Request(
                    "http://169.254.169.254/latest/meta-data/spot/instance-action",
                    headers={"X-aws-ec2-metadata-token": token},
                )
                with urllib.request.urlopen(act_req, timeout=1.5) as resp:
                    if resp.status == 200:
                        body = resp.read().decode().strip()
                        print(f"\n[SPOT WARNING] EC2 interruption notice received: {body}", flush=True)
                        stop_event.set()
                        return
            except Exception:
                pass
            time.sleep(5.0)

    threading.Thread(target=_poll, daemon=True).start()


def _s3_upload(local_path: Path, s3_uri: str, async_mode: bool = True) -> None:
    if not s3_uri:
        return
    dest = s3_uri.rstrip("/") + "/" + local_path.name
    cmd = ["aws", "s3", "cp", str(local_path), dest, "--only-show-errors"]
    if async_mode:
        threading.Thread(target=lambda: subprocess.run(cmd, check=False), daemon=True).start()
    else:
        subprocess.run(cmd, check=False)


def _s3_download_if_exists(s3_uri: str, local_path: Path) -> bool:
    if not s3_uri:
        return False
    src = s3_uri.rstrip("/") + "/" + local_path.name
    proc = subprocess.run(["aws", "s3", "cp", src, str(local_path), "--only-show-errors"], check=False)
    return proc.returncode == 0 and local_path.exists()


@torch.no_grad()
def evaluate_xla(model: NanoLM, val_loader: PackedShardLoader, eval_steps: int, device: torch.device) -> float:
    model.eval()
    val_loader.reset()
    losses = []
    for _ in range(eval_steps):
        x, y = val_loader.next_batch(device)
        with torch.autocast("xla", dtype=torch.bfloat16):
            _, loss = model(x, y)
        xm.mark_step()
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def parse_args():
    p = argparse.ArgumentParser(description="AWS Trainium2 (PyTorch/XLA) trainer for looped-conv-attention.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--replay-data-dir", type=str, default="")
    p.add_argument("--replay-ratio", type=float, default=0.4)
    p.add_argument("--out-dir", type=str, default="runs/1b_looped12x2_trn2")
    p.add_argument("--s3-uri", type=str, default="", help="Optional s3://bucket/prefix for async spot backups")
    p.add_argument("--resume", action="store_true", help="Resume from latest.pt (local or S3)")
    p.add_argument("--preset", choices=["micro", "tiny", "small", "medium", "0.5b", "1b"], default="0.5b")
    p.add_argument("--mixer", type=str, default="hybrid_conv_3_1")
    p.add_argument("--n-layer", type=int, default=12)
    p.add_argument("--n-loops", type=int, default=2)
    p.add_argument(
        "--loop-schedule",
        choices=["full", "trunc50", "trunc100_late"],
        default="trunc100_late",
        help="Pass-1 gradient truncation schedule for n_loops=2",
    )
    p.add_argument("--synthetic-data", action="store_true", help="Use synthetic random token batches for smoke testing")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--mlp-ratio", type=float, default=3.0)
    p.add_argument("--logit-softcap", type=float, default=30.0)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=40000)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--decay-steps", type=int, default=4000)
    p.add_argument("--muon-lr", type=float, default=0.03)
    p.add_argument("--muon-mom-end", type=float, default=0.90)
    p.add_argument("--emb-lr", type=float, default=0.008)
    p.add_argument("--head-lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-steps", type=int, default=16)
    p.add_argument("--save-minutes", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    world_size = xr.world_size()
    rank = xr.global_ordinal()
    is_master = rank == 0
    if world_size > 1:
        dist.init_process_group(backend="xla")

    device = xm.xla_device()
    torch.manual_seed(args.seed)
    xm.set_rng_state(args.seed + rank)

    out_dir = Path(args.out_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)

    mcfg = get_model_config(
        args.preset,
        mixer=args.mixer,
        n_layer=args.n_layer,
        n_loops=args.n_loops,
        seq_len=args.seq_len,
        mlp_ratio=args.mlp_ratio,
        logit_softcap=args.logit_softcap,
    )
    model = NanoLM(mcfg).to(device)

    optimizers = build_optimizers(
        model,
        muon_lr=args.muon_lr,
        muon_momentum=0.85,
        emb_lr=args.emb_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        scale_mode="spectral",
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    start_step = 0
    best_val = float("inf")
    latest_path = out_dir / "latest.pt"

    if args.resume:
        if is_master and not latest_path.exists() and args.s3_uri:
            _s3_download_if_exists(args.s3_uri, latest_path)
        xm.rendezvous("resume_sync")
        if latest_path.exists():
            ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            for opt, st in zip(optimizers, ckpt.get("optimizers", [])):
                opt.load_state_dict(st)
            start_step = int(ckpt.get("step", 0))
            best_val = float(ckpt.get("best_val", float("inf")))
            if is_master:
                print(f"[RESUME] Loaded {latest_path} at step {start_step} (best_val={best_val:.4f})", flush=True)

    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.seq_len * world_size
    if is_master:
        print(
            f"Trainium2: world_size={world_size} preset={args.preset} mixer={mcfg.mixer} "
            f"layers={mcfg.n_layer}x{mcfg.n_loops} params={model.num_parameters()/1e6:.1f}M "
            f"(bb={model.num_parameters(non_embedding=True)/1e6:.1f}M) tok/step={tokens_per_step:,}",
            flush=True,
        )
        (out_dir / "config.json").write_text(json.dumps({"model": asdict(mcfg), "args": vars(args)}, indent=2))

    if args.synthetic_data:
        train_loader = None
        val_loader = None
        replay_loader = None
    else:
        train_loader = PackedShardLoader(args.data_dir, "train", args.micro_batch_size, args.seq_len, seed=args.seed + rank * 1009)
        val_loader = PackedShardLoader(args.data_dir, "val", args.micro_batch_size, args.seq_len, seed=args.seed + 1)
        replay_loader = (
            PackedShardLoader(args.replay_data_dir, "train", args.micro_batch_size, args.seq_len, seed=args.seed + 2 + rank * 1009)
            if args.replay_data_dir
            else None
        )

    spot_interrupt = threading.Event()
    _start_spot_watcher(spot_interrupt, is_master)

    def save_checkpoint(step: int, filename: str, sync_s3: bool = False) -> None:
        xm.rendezvous(f"pre_save_{step}")
        if is_master:
            path = out_dir / filename
            payload = {
                "step": step,
                "best_val": best_val,
                "mcfg": asdict(mcfg),
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "optimizers": [opt.state_dict() for opt in optimizers],
            }
            xm.save(payload, str(path))
            _s3_upload(path, args.s3_uri, async_mode=not sync_s3)
            print(f"  [ckpt] Saved {path}" + (f" -> {args.s3_uri}" if args.s3_uri else ""), flush=True)
        xm.rendezvous(f"post_save_{step}")

    model.train()
    t0 = time.perf_counter()
    last_save_t = t0
    tokens_since_log = 0
    n_replay = int(round(args.grad_accum_steps * args.replay_ratio)) if replay_loader is not None else 0

    for step in range(start_step + 1, args.max_steps + 1):
        lr_mult = wsd_lr_multiplier(step - 1, args.max_steps, args.warmup_steps, args.decay_steps, 0.05)
        muon_mom = muon_momentum_schedule(step - 1, 0.85, args.muon_mom_end, warmup_steps=300)
        for opt, glrs in zip(optimizers, base_lrs):
            for g, blr in zip(opt.param_groups, glrs):
                g["lr"] = blr * lr_mult
                if isinstance(opt, Muon):
                    g["momentum"] = muon_mom

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        loss_accum = torch.zeros((), device=device)
        frac = (step - 1) / max(1, args.max_steps)
        for micro_i in range(args.grad_accum_steps):
            if args.synthetic_data:
                x = torch.randint(0, mcfg.vocab_size, (args.micro_batch_size, args.seq_len), device=device)
                y = torch.randint(0, mcfg.vocab_size, (args.micro_batch_size, args.seq_len), device=device)
            else:
                loader = replay_loader if (replay_loader is not None and micro_i < n_replay) else train_loader
                x, y = loader.next_batch(device)
            trunc1 = (
                mcfg.n_loops >= 2
                and (
                    (args.loop_schedule == "trunc100_late" and frac < 0.75)
                    or (args.loop_schedule == "trunc50" and (micro_i % 2 == 0))
                )
            )
            with torch.autocast("xla", dtype=torch.bfloat16):
                _, loss = model(x, y, truncate_first_loop=trunc1)
                scaled = loss / args.grad_accum_steps
            scaled.backward()
            loss_accum = loss_accum + scaled.detach()
            xm.mark_step()

        if world_size > 1:
            xm.reduce_gradients(optimizers)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()
        xm.mark_step()

        tokens_since_log += tokens_per_step

        if step == start_step + 1 or step % args.log_interval == 0 or step == args.max_steps:
            loss_val = loss_accum.item()
            dt = time.perf_counter() - t0
            tok_s = tokens_since_log / max(dt, 1e-6)
            if is_master:
                print(
                    f"step {step:6d}/{args.max_steps} | loss {loss_val:.4f} | ppl {math.exp(min(loss_val, 20)):7.2f} "
                    f"| lr_x {lr_mult:.3f} | {tok_s:9.0f} tok/s",
                    flush=True,
                )
            t0 = time.perf_counter()
            tokens_since_log = 0

        if (not args.synthetic_data) and (step % args.eval_interval == 0 or step == args.max_steps):
            vloss = evaluate_xla(model, val_loader, args.eval_steps, device)
            if is_master:
                print(f"  [eval] step {step:6d} | val_loss {vloss:.4f} | val_ppl {math.exp(min(vloss, 20)):7.2f}", flush=True)
            if vloss < best_val:
                best_val = vloss
                save_checkpoint(step, "best.pt", sync_s3=False)

        # Periodic spot-safe S3 backup
        if (time.perf_counter() - last_save_t) >= args.save_minutes * 60.0:
            save_checkpoint(step, "latest.pt", sync_s3=False)
            last_save_t = time.perf_counter()

        # Broadcast spot interruption signal across all NeuronCores
        flag = torch.tensor([1 if spot_interrupt.is_set() else 0], device=device)
        if world_size > 1:
            flag = xm.all_reduce(xm.REDUCE_MAX, flag)
        xm.mark_step()
        if int(flag.item()) > 0:
            if is_master:
                print(f"[SPOT EXIT] Flushing emergency checkpoint at step {step}...", flush=True)
            save_checkpoint(step, "latest.pt", sync_s3=True)
            break

    save_checkpoint(step, "latest.pt", sync_s3=True)
    if is_master:
        print(f"Done! Best val_loss={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()

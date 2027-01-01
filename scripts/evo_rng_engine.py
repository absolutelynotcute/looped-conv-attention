#!/usr/bin/env python3
"""
Zero-Prior Blind Symbolic AST Evolution Engine (8 GB RTX 3060 Ti).

Unlike LLM-guessed heuristics, this engine performs genuine blind random/evolutionary search
over low-level mathematical register programs (AutoML-Zero / Lion-discovery style) in a
single persistent GPU process (zero Python/CUDA respawn overhead!) with:
  - Fast `nano` 4x2 Looped HybridConv proxy (~1.8 GB VRAM, high tok/s)
  - 2-second early-kill guard for NaNs / diverging random programs
  - Island + tournament selection + AST crossover & mutation + 25% pure random immigrants
  - Strict validation on unmodified standard cross-entropy (anti-cheat!)
  - Automatic Rung-2 long-horizon (120s) verification of the top alien survivors vs baseline

Supported untouched surfaces:
  - `loss_warp`  : Evolves per-token loss weighting + representation-surprise shaping (0 inference cost!)
  - `block_act`  : Evolves the MLP activation & residual mixing register program inside every block
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from trans1.config import ModelConfig
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


# =============================================================================
# 1. Symbolic Register Program Grammar (Zero ML Priors)
# =============================================================================

# Surface A: loss_warp
# Registers (all shape (B, T), float32, detached when computing weights!):
#   0: L       = per-token cross-entropy loss
#   1: L_PREV  = causal previous-token loss (L shifted right by 1)
#   2: L_Z     = z-scored token loss ((L - mean) / (std + 1e-4))
#   3: H_NORM  = RMS norm of final hidden state at token t
#   4: H_DIFF  = RMS norm of (h_t - h_{t-1}) (representation surprise!)
#   5: POS     = normalized sequence position t / T in [0, 1]
#   6: PROG    = training progress in [0, 1]
#   7..9: scratch registers (r7, r8, r9); final output is read from r9 -> softplus/mean-normalized weight!
LOSS_REGS = ["L", "L_PREV", "L_Z", "H_NORM", "H_DIFF", "POS", "PROG", "r7", "r8", "r9"]
LOSS_UNARY = (
    "neg", "abs", "sign", "tanh", "sin", "cos", "sigmoid", "softsign",
    "exp_neg", "log1p_abs", "sq", "sqrt_abs", "zscore", "rank_norm", "shift1", "diff1",
)
LOSS_BINARY = ("add", "sub", "mul", "div_safe", "max", "min", "lerp", "gt_mask", "pow_abs")

# Surface B: block_act (replaces MLP activation on u = up_proj(h))
# Registers (all shape (B, T, H)):
#   0: U       = up_proj(h)
#   1: U_SHIFT = causal shift1(U) along sequence dim
#   2: U_DIFF  = U - U_SHIFT (temporal velocity of pre-activation!)
#   3..5: scratch registers (r3, r4, r5); final output read from r5!
ACT_REGS = ["U", "U_SHIFT", "U_DIFF", "r3", "r4", "r5"]
ACT_UNARY = ("neg", "abs", "relu", "relu2", "silu", "gelu", "tanh", "sin", "sigmoid", "softsign", "sq", "rms_norm")
ACT_BINARY = ("add", "sub", "mul", "max", "min", "lerp", "gate_sig", "gate_silu")


def _exec_loss_op(op: str, a: torch.Tensor, b: torch.Tensor, c: float) -> torch.Tensor:
    eps = 1e-5
    if op == "neg":
        return -a
    if op == "abs":
        return a.abs()
    if op == "sign":
        return a.sign()
    if op == "tanh":
        return torch.tanh(a)
    if op == "sin":
        return torch.sin(a.clamp(-20.0, 20.0))
    if op == "cos":
        return torch.cos(a.clamp(-20.0, 20.0))
    if op == "sigmoid":
        return torch.sigmoid(a.clamp(-15.0, 15.0))
    if op == "softsign":
        return a / (1.0 + a.abs())
    if op == "exp_neg":
        return torch.exp(-a.abs().clamp(0.0, 12.0))
    if op == "log1p_abs":
        return torch.log1p(a.abs().clamp(0.0, 1e4))
    if op == "sq":
        return (a * a).clamp(-1e3, 1e3)
    if op == "sqrt_abs":
        return (a.abs() + eps).sqrt()
    if op == "zscore":
        return (a - a.mean()) / (a.std() + 1e-4)
    if op == "rank_norm":
        # Fast approximate quantile rank via sigmoid of zscore
        z = (a - a.mean()) / (a.std() + 1e-4)
        return torch.sigmoid(1.7 * z)
    if op == "shift1":
        return F.pad(a[:, :-1], (1, 0))
    if op == "diff1":
        return a - F.pad(a[:, :-1], (1, 0))
    if op == "add":
        return (a + b).clamp(-1e3, 1e3)
    if op == "sub":
        return (a - b).clamp(-1e3, 1e3)
    if op == "mul":
        return (a * b).clamp(-1e3, 1e3)
    if op == "div_safe":
        return (a / (b.abs() + 0.1)).clamp(-1e3, 1e3)
    if op == "max":
        return torch.maximum(a, b)
    if op == "min":
        return torch.minimum(a, b)
    if op == "lerp":
        return (1.0 - c) * a + c * b
    if op == "gt_mask":
        return (a > b).float()
    if op == "pow_abs":
        p = 0.5 + 1.5 * c  # in [0.5, 2.0]
        return (a.abs().clamp(eps, 50.0)).pow(p)
    return a


def _exec_act_op(op: str, a: torch.Tensor, b: torch.Tensor, c: float) -> torch.Tensor:
    if op == "neg":
        return -a
    if op == "abs":
        return a.abs()
    if op == "relu":
        return F.relu(a)
    if op == "relu2":
        return F.relu(a).square().clamp(-1e3, 1e3)
    if op == "silu":
        return F.silu(a)
    if op == "gelu":
        return F.gelu(a)
    if op == "tanh":
        return torch.tanh(a)
    if op == "sin":
        return torch.sin(a.clamp(-20.0, 20.0))
    if op == "sigmoid":
        return torch.sigmoid(a.clamp(-15.0, 15.0))
    if op == "softsign":
        return a / (1.0 + a.abs())
    if op == "sq":
        return (a * a).clamp(-1e3, 1e3)
    if op == "rms_norm":
        return F.rms_norm(a, (a.shape[-1],), eps=1e-5)
    if op == "add":
        return (a + b).clamp(-1e3, 1e3)
    if op == "sub":
        return (a - b).clamp(-1e3, 1e3)
    if op == "mul":
        return (a * b).clamp(-1e3, 1e3)
    if op == "max":
        return torch.maximum(a, b)
    if op == "min":
        return torch.minimum(a, b)
    if op == "lerp":
        return (1.0 - c) * a + c * b
    if op == "gate_sig":
        return a * torch.sigmoid(b.clamp(-15.0, 15.0))
    if op == "gate_silu":
        return a * F.silu(b.clamp(-15.0, 15.0))
    return a


class RegisterProgram:
    """Linear register machine genome (list of instructions + output scale/taper)."""

    def __init__(
        self,
        surface: str,
        instructions: list[dict[str, Any]],
        strength: float = 0.5,
        taper_start: float = 0.80,
    ):
        self.surface = surface
        self.instructions = instructions
        self.strength = strength
        self.taper_start = taper_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "instructions": self.instructions,
            "strength": round(self.strength, 4),
            "taper_start": round(self.taper_start, 3),
        }

    def active_instructions(self) -> list[dict[str, Any]]:
        """Prune dead-code introns by walking backwards from the final output register."""
        out_reg = (len(LOSS_REGS) - 1) if self.surface == "loss_warp" else (len(ACT_REGS) - 1)
        unary = LOSS_UNARY if self.surface == "loss_warp" else ACT_UNARY
        needed = {out_reg}
        kept_rev = []
        for ins in reversed(self.instructions):
            if ins["dst"] in needed:
                kept_rev.append(ins)
                needed.discard(ins["dst"])
                needed.add(ins["a"])
                if ins["op"] not in unary:
                    needed.add(ins["b"])
        return list(reversed(kept_rev))

    def canonical_key(self) -> str:
        """Functional signature ignoring dead-code introns so clones never crowd Hall of Fame."""
        regs = LOSS_REGS if self.surface == "loss_warp" else ACT_REGS
        unary = LOSS_UNARY if self.surface == "loss_warp" else ACT_UNARY
        parts = []
        for ins in self.active_instructions():
            dst = regs[ins["dst"]]
            a = regs[ins["a"]]
            op = ins["op"]
            if op in unary:
                parts.append(f"{dst}={op}({a})")
            else:
                b = regs[ins["b"]]
                if op in ("lerp", "pow_abs"):
                    parts.append(f"{dst}={op}({a},{b},{ins['c']:.2f})")
                else:
                    parts.append(f"{dst}={op}({a},{b})")
        return f"[s={self.strength:.2f},t={self.taper_start:.2f}] " + "; ".join(parts)

    def pretty(self) -> str:
        return self.canonical_key()

    @classmethod
    def random(cls, surface: str, rng: random.Random, min_len: int = 2, max_len: int = 6) -> RegisterProgram:
        if surface == "loss_warp":
            n_in, n_reg = 7, len(LOSS_REGS)
            ops = LOSS_UNARY + LOSS_BINARY
            out_reg = n_reg - 1
        else:
            n_in, n_reg = 3, len(ACT_REGS)
            ops = ACT_UNARY + ACT_BINARY
            out_reg = n_reg - 1

        length = rng.randint(min_len, max_len)
        ins = []
        for i in range(length):
            dst = out_reg if i == length - 1 else rng.randint(n_in, n_reg - 1)
            # Only read from inputs or already-written scratch registers
            avail = list(range(n_in)) + [x["dst"] for x in ins]
            a = rng.choice(avail)
            b = rng.choice(avail)
            op = rng.choice(ops)
            c = round(rng.uniform(0.05, 0.95), 3)
            ins.append({"op": op, "dst": dst, "a": a, "b": b, "c": c})

        strength = round(rng.uniform(0.15, 1.5), 3)
        taper_start = rng.choice([0.65, 0.75, 0.85, 0.95, 1.0])
        return cls(surface, ins, strength=strength, taper_start=taper_start)

    def mutate(self, rng: random.Random) -> RegisterProgram:
        child = copy.deepcopy(self)
        if self.surface == "loss_warp":
            n_in, n_reg = 7, len(LOSS_REGS)
            ops = LOSS_UNARY + LOSS_BINARY
            out_reg = n_reg - 1
        else:
            n_in, n_reg = 3, len(ACT_REGS)
            ops = ACT_UNARY + ACT_BINARY
            out_reg = n_reg - 1

        choice = rng.random()
        if choice < 0.35 and child.instructions:
            # Mutate one instruction's op or operands
            idx = rng.randrange(len(child.instructions))
            ins = child.instructions[idx]
            sub = rng.random()
            if sub < 0.45:
                ins["op"] = rng.choice(ops)
            elif sub < 0.75:
                ins["a"] = rng.randrange(n_reg)
            else:
                ins["b"] = rng.randrange(n_reg)
                ins["c"] = round(rng.uniform(0.05, 0.95), 3)
        elif choice < 0.55 and len(child.instructions) < 8:
            # Insert a random instruction before the last one
            pos = rng.randrange(len(child.instructions))
            new_ins = {
                "op": rng.choice(ops),
                "dst": rng.randint(n_in, n_reg - 1),
                "a": rng.randrange(n_reg),
                "b": rng.randrange(n_reg),
                "c": round(rng.uniform(0.05, 0.95), 3),
            }
            child.instructions.insert(pos, new_ins)
        elif choice < 0.72 and len(child.instructions) > 2:
            # Delete a non-final instruction
            pos = rng.randrange(len(child.instructions) - 1)
            child.instructions.pop(pos)
        else:
            # Mutate strength / taper
            child.strength = round(max(0.05, min(2.5, child.strength * rng.uniform(0.6, 1.6))), 3)
            if rng.random() < 0.5:
                child.taper_start = rng.choice([0.65, 0.75, 0.85, 0.95, 1.0])

        # Always guarantee final instruction writes to output register
        child.instructions[-1]["dst"] = out_reg
        return child

    @staticmethod
    def crossover(p1: RegisterProgram, p2: RegisterProgram, rng: random.Random) -> RegisterProgram:
        cut1 = rng.randint(1, len(p1.instructions))
        cut2 = rng.randint(0, len(p2.instructions) - 1)
        ins = copy.deepcopy(p1.instructions[:cut1]) + copy.deepcopy(p2.instructions[cut2:])
        ins = ins[:8]
        out_reg = (len(LOSS_REGS) - 1) if p1.surface == "loss_warp" else (len(ACT_REGS) - 1)
        ins[-1]["dst"] = out_reg
        strength = p1.strength if rng.random() < 0.5 else p2.strength
        taper = p1.taper_start if rng.random() < 0.5 else p2.taper_start
        return RegisterProgram(p1.surface, ins, strength=strength, taper_start=taper)

    @torch.no_grad()
    def eval_loss_weights(
        self,
        tok_loss: torch.Tensor,  # (B, T) float32
        hidden: torch.Tensor,    # (B, T, D)
        progress: float,
    ) -> torch.Tensor:
        """Compute strictly causal, mean-normalized per-token loss weights (B, T)."""
        if progress >= self.taper_start:
            return torch.ones_like(tok_loss)
        B, T = tok_loss.shape
        dev = tok_loss.device
        L = tok_loss.detach().float()
        L_prev = F.pad(L[:, :-1], (1, 0))
        L_z = (L - L.mean()) / (L.std() + 1e-4)
        h_f = hidden.detach().float()
        h_norm = h_f.pow(2).mean(dim=-1).sqrt()
        h_diff = (h_f - F.pad(h_f[:, :-1, :], (0, 0, 1, 0))).pow(2).mean(dim=-1).sqrt()
        pos = torch.linspace(0.0, 1.0, T, device=dev).unsqueeze(0).expand(B, T)
        prog = torch.full((B, T), progress, device=dev)
        zeros = torch.zeros_like(L)
        regs = [L, L_prev, L_z, h_norm, h_diff, pos, prog, zeros, zeros, zeros]

        for ins in self.active_instructions():
            regs[ins["dst"]] = _exec_loss_op(ins["op"], regs[ins["a"]], regs[ins["b"]], ins["c"])

        raw = regs[-1]
        # Map arbitrary real output smoothly to positive weights around 1.0
        # Using exp(strength * tanh(raw)) guarantees strictly positive, bounded, finite weights!
        taper = 1.0
        if self.taper_start < 1.0 and progress > self.taper_start - 0.15:
            taper = max(0.0, (self.taper_start - progress) / 0.15)
        w = torch.exp((self.strength * taper) * torch.tanh(raw.clamp(-10.0, 10.0)))
        w = w / w.mean().clamp_min(1e-4)
        return w

    def eval_block_act(self, u: torch.Tensor) -> torch.Tensor:
        """Differentiable alien activation function on MLP pre-activation u (B, T, H)."""
        u_shift = F.pad(u[:, :-1, :], (0, 0, 1, 0))
        u_diff = u - u_shift
        zeros = torch.zeros_like(u)
        regs = [u, u_shift, u_diff, zeros, zeros, zeros]
        for ins in self.active_instructions():
            regs[ins["dst"]] = _exec_act_op(ins["op"], regs[ins["a"]], regs[ins["b"]], ins["c"])
        # Blend with standard ReLU^2 controlled by strength so evolution can smoothly deform or replace it
        base = F.relu(u).square()
        out = regs[-1]
        # Normalize out RMS to avoid instant explosion while keeping full alien nonlinearity
        out = out / (out.detach().float().pow(2).mean().sqrt().clamp_min(1e-2).to(u.dtype))
        base_rms = base.detach().float().pow(2).mean().sqrt().clamp_min(1e-2).to(u.dtype)
        alpha = min(1.0, max(0.0, self.strength * 0.5))
        return (1.0 - alpha) * base + alpha * (out * base_rms)


# =============================================================================
# 2. Persistent-GPU Fast Nano Evaluator (Zero Respawn Overhead!)
# =============================================================================

def make_nano_config(seq_len: int = 512) -> ModelConfig:
    return ModelConfig(
        vocab_size=50304,
        seq_len=seq_len,
        n_layer=4,
        n_head=4,
        n_kv_head=4,
        d_model=256,
        mlp_ratio=3.0,
        mixer="hybrid_conv_3_1",
        mlp_type="relu2",
        logit_softcap=30.0,
        n_loops=2,
    )


def forward_with_hidden(model: NanoLM, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = model.emb_norm(model.tok_emb(idx))
    x0 = x
    rope = (model.rope_cos, model.rope_sin)
    for loop_idx in range(model.cfg.n_loops):
        x = model._run_one_loop(x, x0, rope, loop_idx)
    x = model.norm_f(x)
    logits = model._project_logits(x)
    return logits, x


def evaluate_candidate(
    program: RegisterProgram | None,
    train_loader: PackedShardLoader,
    val_loader: PackedShardLoader,
    device: torch.device,
    seconds: float,
    seed: int = 42,
    eval_steps: int = 16,
    grad_accum: int = 2,
    early_kill_loss: float | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    train_loader.rng = torch.Generator()  # reset numpy rng below
    import numpy as np
    train_loader.rng = np.random.default_rng(seed)

    cfg = make_nano_config(seq_len=train_loader.seq_len)
    model = NanoLM(cfg).to(device)

    # Patch block MLP activation if surface == block_act
    if program is not None and program.surface == "block_act":
        for blk in model.blocks:
            mlp = blk.mlp
            def _make_fwd(_mlp, _prog):
                def _fwd(x):
                    return _mlp.down_proj(_prog.eval_block_act(_mlp.up_proj(x)))
                return _fwd
            mlp.forward = _make_fwd(mlp, program)

    optimizers = build_optimizers(
        model,
        muon_lr=0.045,
        muon_momentum=0.85,
        emb_lr=0.02,
        head_lr=0.008,
        weight_decay=0.01,
        ns_steps=5,
        nesterov=True,
        scale_mode="spectral",
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    tokens_per_step = train_loader.batch_size * grad_accum * train_loader.seq_len

    # Quick causality sanity check for block_act
    if program is not None and program.surface == "block_act":
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x1 = torch.randint(10, 1000, (1, 32), device=device)
            x2 = x1.clone()
            x2[0, 16:] = (x2[0, 16:] + 77) % 1000 + 10
            l1, _ = model(x1, x1)
            l2, _ = model(x2, x2)
            diff = float((l1[:, :16] - l2[:, :16]).abs().max().item())
        model.train()
        if not math.isfinite(diff) or diff > 2e-3:
            return {"status": "causal_leak", "val_loss": float("inf")}

    t_start = time.perf_counter()
    step = 0
    est_max_steps = max(40, int(seconds * 12))
    model.train()

    try:
        while True:
            elapsed = time.perf_counter() - t_start
            if elapsed >= seconds:
                break
            progress = min(1.0, elapsed / max(1e-3, seconds))
            if step > 10:
                est_max_steps = max(step + 1, int(step / max(progress, 1e-3)))

            lr_mult = wsd_lr_multiplier(
                step,
                est_max_steps,
                warmup_steps=max(5, int(0.05 * est_max_steps)),
                decay_steps=max(10, int(0.20 * est_max_steps)),
                min_lr_ratio=0.05,
            )
            mom = muon_momentum_schedule(step, 0.85, 0.90, max(15, int(0.25 * est_max_steps)))
            for opt, blrs in zip(optimizers, base_lrs):
                for g, blr in zip(opt.param_groups, blrs):
                    g["lr"] = blr * lr_mult
                if isinstance(opt, Muon):
                    for g in opt.param_groups:
                        g["momentum"] = mom

            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            step_ce = 0.0
            for _ in range(grad_accum):
                x, y = train_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if program is not None and program.surface == "loss_warp":
                        logits, hidden = forward_with_hidden(model, x)
                        B, T, V = logits.shape
                        tok_loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").reshape(B, T)
                        w = program.eval_loss_weights(tok_loss, hidden, progress)
                        loss = (tok_loss * w.to(tok_loss.dtype)).mean()
                        ce_val = float(tok_loss.mean().item())
                    else:
                        _, loss = model(x, y)
                        ce_val = float(loss.item())
                (loss / grad_accum).backward()
                step_ce += ce_val / grad_accum

            if not math.isfinite(step_ce):
                return {"status": "nan", "step": step, "val_loss": float("inf")}

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in optimizers:
                opt.step()
            step += 1

            # 2.5-second early-kill check for hopelessly broken random programs
            if step == 25 and early_kill_loss is not None and step_ce > early_kill_loss:
                return {"status": "early_kill", "step": step, "train_loss_25": round(step_ce, 4), "val_loss": float("inf")}

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start
        tokens_seen = step * tokens_per_step
        tok_per_sec = tokens_seen / max(elapsed, 1e-3)

        # Clean standard CE validation + MQAR-8
        model.eval()
        val_loader.reset()
        v_losses = []
        v1_losses = []
        with torch.no_grad():
            for i in range(eval_steps):
                x, y = val_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, vl = model(x, y)
                    v_losses.append(float(vl.item()))
                    if i < 4:
                        _, v1 = model(x, y, n_loops_override=1)
                        v1_losses.append(float(v1.item()))
        val_loss = sum(v_losses) / len(v_losses)
        loop2_gain = (sum(v1_losses) / len(v1_losses)) - val_loss
        mqar_8 = eval_associative_recall(model, device, n_pairs=8, n_samples=48)

        return {
            "status": "ok",
            "val_loss": round(val_loss, 4),
            "mqar_8": round(mqar_8, 1),
            "loop2_gain": round(loop2_gain, 4),
            "steps": step,
            "tokens_m": round(tokens_seen / 1e6, 2),
            "tok_per_sec": round(tok_per_sec, 0),
        }
    except Exception as e:
        return {"status": "error", "error": f"{type(e).__name__}: {e}", "val_loss": float("inf")}
    finally:
        del model, optimizers
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =============================================================================
# 3. Blind Evolutionary Loop + Automatic Rung-2 Verification
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Persistent-GPU Blind Symbolic AST Evolution Engine.")
    p.add_argument("--surface", choices=["loss_warp", "block_act"], default="loss_warp")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--out-dir", type=str, default="runs/evo_rng")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--pop-size", type=int, default=10)
    p.add_argument("--rung1-seconds", type=float, default=18.0)
    p.add_argument("--rung2-seconds", type=float, default=120.0)
    p.add_argument("--rung2-top-k", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir) / args.surface
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "history.jsonl"

    train_loader = PackedShardLoader(args.data_dir, "train", args.batch_size, args.seq_len, seed=args.seed)
    val_loader = PackedShardLoader(args.data_dir, "val", args.batch_size, args.seq_len, seed=args.seed + 1)

    rng = random.Random(args.seed)

    print(f"=== Blind Symbolic AST Evolution: surface={args.surface} on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} ===", flush=True)
    # Global CUDA + Triton NS5 warmup so Rung-1 Baseline never pays one-time compile overhead
    print("Warming up CUDA / Triton kernels (3s)...", flush=True)
    evaluate_candidate(None, train_loader, val_loader, device, seconds=3.0, seed=args.seed, grad_accum=args.grad_accum, eval_steps=2)
    print(f"Evaluating Rung-1 Baseline ({args.rung1_seconds:.0f}s)...", flush=True)
    base_res = evaluate_candidate(
        None, train_loader, val_loader, device, seconds=args.rung1_seconds, seed=args.seed, grad_accum=args.grad_accum
    )
    print(
        f"BASELINE Rung-1: val_loss={base_res['val_loss']:.4f}, tok/s={base_res['tok_per_sec']:.0f}, "
        f"tokens={base_res['tokens_m']:.2f}M, M8={base_res['mqar_8']}%, loop2_gain={base_res['loop2_gain']:+.4f}",
        flush=True,
    )
    early_kill = base_res["val_loss"] + 3.0

    # Initialize pure random population (ZERO human seeds!)
    population: list[RegisterProgram] = [RegisterProgram.random(args.surface, rng) for _ in range(args.pop_size)]
    hall_of_fame: list[tuple[float, dict[str, Any], RegisterProgram]] = []

    for gen in range(1, args.generations + 1):
        print(f"\n--- Generation {gen}/{args.generations} (pop={len(population)}, {args.rung1_seconds:.0f}s each) ---", flush=True)
        scored: list[tuple[float, dict[str, Any], RegisterProgram]] = []
        for idx, prog in enumerate(population):
            res = evaluate_candidate(
                prog,
                train_loader,
                val_loader,
                device,
                seconds=args.rung1_seconds,
                seed=args.seed,
                grad_accum=args.grad_accum,
                early_kill_loss=early_kill,
            )
            rec = {
                "gen": gen,
                "idx": idx,
                "program": prog.to_dict(),
                "pretty": prog.pretty(),
                **res,
                "delta_vs_base": round(res["val_loss"] - base_res["val_loss"], 4) if res["status"] == "ok" else None,
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

            if res["status"] == "ok":
                delta = res["val_loss"] - base_res["val_loss"]
                tag = " *** BEATS BASE ***" if delta < 0 else ""
                print(
                    f"  G{gen}.{idx:02d} val={res['val_loss']:.4f} ({delta:+.4f}) "
                    f"tok/s={res['tok_per_sec']:.0f} M8={res['mqar_8']:4.1f}% L2={res['loop2_gain']:+.3f} "
                    f"| {prog.pretty()}{tag}",
                    flush=True,
                )
                scored.append((res["val_loss"], rec, prog))
                hall_of_fame.append((res["val_loss"], rec, prog))
            else:
                print(f"  G{gen}.{idx:02d} {res['status']} | {prog.pretty()}", flush=True)

        scored.sort(key=lambda x: x[0])
        hall_of_fame.sort(key=lambda x: x[0])
        # Deduplicate hall of fame by pretty string
        seen_p = set()
        dedup_hof = []
        for item in hall_of_fame:
            ps = item[2].pretty()
            if ps not in seen_p:
                seen_p.add(ps)
                dedup_hof.append(item)
        hall_of_fame = dedup_hof[:12]

        # Build next generation: elites + mutated elites + crossovers + 25% pure random immigrants
        next_pop: list[RegisterProgram] = []
        elites = [x[2] for x in hall_of_fame[:3]] if hall_of_fame else [RegisterProgram.random(args.surface, rng)]
        for e in elites[:2]:
            next_pop.append(e.mutate(rng))
        n_immigrants = max(2, args.pop_size // 4)
        while len(next_pop) < args.pop_size - n_immigrants:
            if len(elites) >= 2 and rng.random() < 0.40:
                p1, p2 = rng.sample(elites, 2)
                child = RegisterProgram.crossover(p1, p2, rng).mutate(rng)
            else:
                parent = rng.choice(elites)
                child = parent.mutate(rng)
            next_pop.append(child)
        for _ in range(n_immigrants):
            next_pop.append(RegisterProgram.random(args.surface, rng))
        population = next_pop[: args.pop_size]

    # Automatic Rung-2 long-horizon verification against baseline!
    print(f"\n================ RUNG-2 VERIFICATION ({args.rung2_seconds:.0f}s each) ================", flush=True)
    base_r2 = evaluate_candidate(
        None, train_loader, val_loader, device, seconds=args.rung2_seconds, seed=args.seed, grad_accum=args.grad_accum, eval_steps=24
    )
    print(
        f"BASELINE Rung-2: val_loss={base_r2['val_loss']:.4f}, tok/s={base_r2['tok_per_sec']:.0f}, "
        f"tokens={base_r2['tokens_m']:.2f}M, M8={base_r2['mqar_8']}%, loop2_gain={base_r2['loop2_gain']:+.4f}",
        flush=True,
    )
    r2_summary = {"surface": args.surface, "rung1_base": base_res, "rung2_base": base_r2, "survivors": []}
    for rank, (_, r1_rec, prog) in enumerate(hall_of_fame[: args.rung2_top_k], 1):
        r2 = evaluate_candidate(
            prog, train_loader, val_loader, device, seconds=args.rung2_seconds, seed=args.seed, grad_accum=args.grad_accum, eval_steps=24
        )
        delta = r2["val_loss"] - base_r2["val_loss"] if r2["status"] == "ok" else float("inf")
        verdict = "VERIFIED WIN!" if delta < -0.005 else ("TIE" if abs(delta) <= 0.005 else "MIRAGE/LOSS")
        print(
            f"  TOP-{rank} [{verdict}] val={r2['val_loss']:.4f} ({delta:+.4f}) "
            f"tok/s={r2.get('tok_per_sec', 0):.0f} M8={r2.get('mqar_8', 0):.1f}% L2={r2.get('loop2_gain', 0):+.4f} "
            f"| {prog.pretty()}",
            flush=True,
        )
        r2_summary["survivors"].append({"rank": rank, "verdict": verdict, "pretty": prog.pretty(), "program": prog.to_dict(), "rung1": r1_rec, "rung2": r2})

    (out_dir / "summary.json").write_text(json.dumps(r2_summary, indent=2))
    print(f"\nSaved full summary to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

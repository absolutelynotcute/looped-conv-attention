#!/usr/bin/env python3
"""
Blind Symbolic AST Evolution Campaign 5: Attention Q/K/V Causal Temporal Mixing.

Evolves zero-prior, zero-matmul causal temporal programs applied to Q, K, V right before
QK-Norm + RoPE + SDPA, modulated by a learnable per-head scalar gate `alpha` of shape (1, H, 1, 1)
so individual attention heads can specialize (e.g. induction heads vs semantic heads!).

Registers (all shape (B, H, T, head_dim)):
  0: Q       1: K       2: V
  3: Q_DIFF  (Q_{t-1} - Q_t)
  4: K_DIFF  (K_{t-1} - K_t)
  5: V_DIFF  (V_{t-1} - V_t)
  6..8: scratch registers (r6, r7, r8); output read from r8!

Target slot (`target`): "Q", "K", "V", "QK", or "QKV".
Includes active-instruction intron pruning, strict causality check, 25% random immigrants,
and automatic 120s Rung-2 verification of the top-3 distinct survivors vs baseline.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trans1.config import ModelConfig
from trans1.data import PackedShardLoader, eval_associative_recall
from trans1.discovery_lab import check_strict_causality
from trans1.mixers import CausalSelfAttention, apply_rope
from trans1.model import NanoLM
from trans1.optim import Muon, build_optimizers, muon_momentum_schedule, wsd_lr_multiplier


REGS = ["Q", "K", "V", "Q_DIFF", "K_DIFF", "V_DIFF", "r6", "r7", "r8"]
UNARY = ("neg", "abs", "tanh", "sin", "silu", "sigmoid", "softsign", "rms_norm", "shift1", "diff1")
BINARY = ("add", "sub", "mul", "max", "min", "lerp", "gate_sig", "gate_silu")
ALL_OPS = UNARY + BINARY
TARGETS = ("Q", "K", "V", "QK", "QKV")


def exec_op(op: str, a: torch.Tensor, b: torch.Tensor, c: float) -> torch.Tensor:
    if op == "neg":
        return -a
    if op == "abs":
        return a.abs()
    if op == "tanh":
        return torch.tanh(a)
    if op == "sin":
        return torch.sin(a.clamp(-20.0, 20.0))
    if op == "silu":
        return F.silu(a)
    if op == "sigmoid":
        return torch.sigmoid(a.clamp(-15.0, 15.0))
    if op == "softsign":
        return a / (1.0 + a.abs())
    if op == "rms_norm":
        return F.rms_norm(a, (a.shape[-1],), eps=1e-5)
    if op == "shift1":
        # Tensor is (B, H, T, D) -> shift along dim=2 (T)
        return F.pad(a[:, :, :-1, :], (0, 0, 1, 0))
    if op == "diff1":
        return F.pad(a[:, :, :-1, :], (0, 0, 1, 0)) - a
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


class QKVProgram:
    def __init__(self, instructions: list[dict[str, Any]], target: str = "K"):
        self.instructions = instructions
        self.target = target

    def active_instructions(self) -> list[dict[str, Any]]:
        out_reg = len(REGS) - 1
        needed = {out_reg}
        kept = []
        for ins in reversed(self.instructions):
            if ins["dst"] in needed:
                kept.append(ins)
                needed.discard(ins["dst"])
                needed.add(ins["a"])
                if ins["op"] not in UNARY:
                    needed.add(ins["b"])
        return list(reversed(kept))

    def pretty(self) -> str:
        parts = []
        for ins in self.active_instructions():
            dst, a, op = REGS[ins["dst"]], REGS[ins["a"]], ins["op"]
            if op in UNARY:
                parts.append(f"{dst}={op}({a})")
            elif op == "lerp":
                parts.append(f"{dst}=lerp({a},{REGS[ins['b']]},{ins['c']:.2f})")
            else:
                parts.append(f"{dst}={op}({a},{REGS[ins['b']]})")
        return f"[{self.target}] " + "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.target, "instructions": self.active_instructions()}

    @classmethod
    def random(cls, rng: random.Random) -> QKVProgram:
        n_in, n_reg = 6, len(REGS)
        out_reg = n_reg - 1
        length = rng.randint(1, 4)
        ins = []
        for i in range(length):
            dst = out_reg if i == length - 1 else rng.randint(n_in, n_reg - 1)
            avail = list(range(n_in)) + [x["dst"] for x in ins]
            ins.append({
                "op": rng.choice(ALL_OPS),
                "dst": dst,
                "a": rng.choice(avail),
                "b": rng.choice(avail),
                "c": round(rng.uniform(0.1, 0.9), 2),
            })
        return cls(ins, target=rng.choice(TARGETS))

    def mutate(self, rng: random.Random) -> QKVProgram:
        child = copy.deepcopy(self)
        n_in, n_reg = 6, len(REGS)
        out_reg = n_reg - 1
        r = rng.random()
        if r < 0.45 and child.instructions:
            ins = child.instructions[rng.randrange(len(child.instructions))]
            if rng.random() < 0.5:
                ins["op"] = rng.choice(ALL_OPS)
            elif rng.random() < 0.5:
                ins["a"] = rng.randrange(n_reg)
            else:
                ins["b"] = rng.randrange(n_reg)
                ins["c"] = round(rng.uniform(0.1, 0.9), 2)
        elif r < 0.65 and len(child.instructions) < 5:
            child.instructions.insert(rng.randrange(len(child.instructions)), {
                "op": rng.choice(ALL_OPS),
                "dst": rng.randint(n_in, n_reg - 1),
                "a": rng.randrange(n_reg),
                "b": rng.randrange(n_reg),
                "c": round(rng.uniform(0.1, 0.9), 2),
            })
        elif r < 0.80 and len(child.instructions) > 1:
            child.instructions.pop(rng.randrange(len(child.instructions) - 1))
        else:
            child.target = rng.choice(TARGETS)
        child.instructions[-1]["dst"] = out_reg
        return child

    @staticmethod
    def crossover(p1: QKVProgram, p2: QKVProgram, rng: random.Random) -> QKVProgram:
        ins = copy.deepcopy(p1.instructions[: rng.randint(1, len(p1.instructions))]) + copy.deepcopy(
            p2.instructions[rng.randrange(len(p2.instructions)) :]
        )
        ins = ins[:5]
        ins[-1]["dst"] = len(REGS) - 1
        return QKVProgram(ins, target=p1.target if rng.random() < 0.5 else p2.target)

    def eval_delta(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q_diff = F.pad(q[:, :, :-1, :], (0, 0, 1, 0)) - q
        k_diff = F.pad(k[:, :, :-1, :], (0, 0, 1, 0)) - k
        v_diff = F.pad(v[:, :, :-1, :], (0, 0, 1, 0)) - v
        zeros = torch.zeros_like(q)
        regs = [q, k, v, q_diff, k_diff, v_diff, zeros, zeros, zeros]
        for ins in self.active_instructions():
            regs[ins["dst"]] = exec_op(ins["op"], regs[ins["a"]], regs[ins["b"]], ins["c"])
        return regs[-1]


class AlienQKVAttention(nn.Module):
    """Wraps CausalSelfAttention with a learnable per-head scalar gate on the evolved QKV AST."""

    def __init__(self, orig: CausalSelfAttention, prog: QKVProgram):
        super().__init__()
        self.orig = orig
        self.prog = prog
        H = orig.n_head
        self.alpha_q = nn.Parameter(torch.full((1, H, 1, 1), 0.10)) if "Q" in prog.target else None
        self.alpha_k = nn.Parameter(torch.full((1, H, 1, 1), 0.10)) if "K" in prog.target else None
        self.alpha_v = nn.Parameter(torch.full((1, H, 1, 1), 0.10)) if "V" in prog.target else None

    def forward(self, x, rope, v0=None, cache=None):
        o = self.orig
        B, T, C = x.shape
        q = o.q_proj(x).view(B, T, o.n_head, o.head_dim).transpose(1, 2)
        k = o.k_proj(x).view(B, T, o.n_kv_head, o.head_dim).transpose(1, 2)
        v = o.v_proj(x).view(B, T, o.n_kv_head, o.head_dim).transpose(1, 2)

        delta = self.prog.eval_delta(q, k, v)
        if self.alpha_q is not None:
            q = q + self.alpha_q.to(q.dtype) * delta
        if self.alpha_k is not None:
            k = k + self.alpha_k.to(k.dtype) * delta
        if self.alpha_v is not None:
            v = v + self.alpha_v.to(v.dtype) * delta

        if o.use_value_residual:
            if v0 is None:
                v0 = v
                if o.v_mix is not None:
                    v = v + 0.0 * o.v_mix.to(v.dtype)
            elif o.v_mix is not None:
                alpha = torch.sigmoid(o.v_mix).to(v.dtype)
                v = (1.0 - alpha) * v + alpha * v0

        if o.qk_norm:
            q = F.rms_norm(q, (o.head_dim,), eps=o.norm_eps)
            k = F.rms_norm(k, (o.head_dim,), eps=o.norm_eps)

        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=o.n_kv_head != o.n_head)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return o.o_proj(y), v0


def make_cfg(mixer: str = "attention", seq_len: int = 512) -> ModelConfig:
    if mixer == "attention":
        return ModelConfig(
            vocab_size=50304, seq_len=seq_len, n_layer=6, n_head=4, n_kv_head=4, d_model=256,
            mlp_ratio=3.0, mixer="attention", mlp_type="relu2", logit_softcap=30.0, n_loops=1,
        )
    return ModelConfig(
        vocab_size=50304, seq_len=seq_len, n_layer=4, n_head=4, n_kv_head=4, d_model=256,
        mlp_ratio=3.0, mixer="hybrid_conv_3_1", mlp_type="relu2", logit_softcap=30.0, n_loops=2,
    )


def evaluate_prog(
    prog: QKVProgram | None,
    mixer: str,
    train_loader: PackedShardLoader,
    val_loader: PackedShardLoader,
    device: torch.device,
    seconds: float,
    seed: int = 42,
    eval_steps: int = 20,
    early_kill: float | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    train_loader.rng = np.random.default_rng(seed)

    model = NanoLM(make_cfg(mixer, train_loader.seq_len)).to(device)
    if prog is not None:
        for blk in model.blocks:
            if isinstance(blk.mixer, CausalSelfAttention):
                blk.mixer = AlienQKVAttention(blk.mixer, prog).to(device)
        ok, _ = check_strict_causality(model, device)
        if not ok:
            del model
            torch.cuda.empty_cache()
            return {"status": "causal_leak", "val_loss": float("inf")}

    optimizers = build_optimizers(
        model, muon_lr=0.045, muon_momentum=0.85, emb_lr=0.02, head_lr=0.008, weight_decay=0.01, ns_steps=5, nesterov=True, scale_mode="spectral"
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    tok_per_step = train_loader.batch_size * 2 * train_loader.seq_len

    t0 = time.perf_counter()
    step = 0
    est_max = max(40, int(seconds * 12))
    model.train()
    try:
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= seconds:
                break
            progress = min(1.0, elapsed / max(1e-3, seconds))
            if step > 10:
                est_max = max(step + 1, int(step / max(progress, 1e-3)))
            lr_mult = wsd_lr_multiplier(step, est_max, max(5, int(0.05 * est_max)), max(10, int(0.20 * est_max)), 0.05)
            mom = muon_momentum_schedule(step, 0.85, 0.90, max(15, int(0.25 * est_max)))
            for opt, blrs in zip(optimizers, base_lrs):
                for g, blr in zip(opt.param_groups, blrs):
                    g["lr"] = blr * lr_mult
                if isinstance(opt, Muon):
                    for g in opt.param_groups:
                        g["momentum"] = mom
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            step_l = 0.0
            for _ in range(2):
                x, y = train_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                (loss / 2.0).backward()
                step_l += float(loss.item()) / 2.0
            if not math.isfinite(step_l):
                return {"status": "nan", "val_loss": float("inf")}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in optimizers:
                opt.step()
            step += 1
            if step == 25 and early_kill is not None and step_l > early_kill:
                return {"status": "early_kill", "val_loss": float("inf")}

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        model.eval()
        val_loader.reset()
        v_losses = []
        with torch.no_grad():
            for _ in range(eval_steps):
                x, y = val_loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, vl = model(x, y)
                    v_losses.append(float(vl.item()))
        vl = sum(v_losses) / len(v_losses)
        m8 = eval_associative_recall(model, device, n_pairs=8, n_samples=64)
        return {
            "status": "ok",
            "val_loss": round(vl, 4),
            "mqar_8": round(m8, 1),
            "steps": step,
            "tokens_m": round((step * tok_per_step) / 1e6, 2),
            "tok_per_sec": round((step * tok_per_step) / max(elapsed, 1e-3), 0),
        }
    except Exception as e:
        return {"status": "error", "error": f"{type(e).__name__}: {e}", "val_loss": float("inf")}
    finally:
        del model, optimizers
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Blind Symbolic AST Evolution for Attention Q/K/V Temporal Mixing.")
    p.add_argument("--data-dir", type=str, default="data/climbmix")
    p.add_argument("--out-dir", type=str, default="runs/evo_qkv_ast")
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--pop-size", type=int, default=10)
    p.add_argument("--rung1-seconds", type=float, default=18.0)
    p.add_argument("--rung2-seconds", type=float, default=120.0)
    p.add_argument("--rung2-top-k", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "history.jsonl"

    train_loader = PackedShardLoader(args.data_dir, "train", 8, 512, seed=args.seed)
    val_loader = PackedShardLoader(args.data_dir, "val", 8, 512, seed=args.seed + 1)
    rng = random.Random(args.seed)

    print("=== Blind Attention Q/K/V Temporal AST Evolution (Per-Head Learnable Gate) ===", flush=True)
    evaluate_prog(None, "attention", train_loader, val_loader, device, seconds=3.0, seed=args.seed, eval_steps=2)
    base_r1 = evaluate_prog(None, "attention", train_loader, val_loader, device, seconds=args.rung1_seconds, seed=args.seed)
    print(f"BASELINE Rung-1 (attn 6x1): val={base_r1['val_loss']:.4f}, tok/s={base_r1['tok_per_sec']:.0f}, M8={base_r1['mqar_8']}%", flush=True)
    early_kill = base_r1["val_loss"] + 3.0

    population = [QKVProgram.random(rng) for _ in range(args.pop_size)]
    hof: list[tuple[float, dict, QKVProgram]] = []

    for gen in range(1, args.generations + 1):
        print(f"\n--- Generation {gen}/{args.generations} ---", flush=True)
        for idx, prog in enumerate(population):
            res = evaluate_prog(prog, "attention", train_loader, val_loader, device, seconds=args.rung1_seconds, seed=args.seed, early_kill=early_kill)
            rec = {"gen": gen, "idx": idx, "pretty": prog.pretty(), "program": prog.to_dict(), **res}
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if res["status"] == "ok":
                delta = res["val_loss"] - base_r1["val_loss"]
                tag = " *** BEATS BASE ***" if delta < 0 else ""
                print(f"  G{gen}.{idx:02d} val={res['val_loss']:.4f} ({delta:+.4f}) tok/s={res['tok_per_sec']:.0f} M8={res['mqar_8']:4.1f}% | {prog.pretty()}{tag}", flush=True)
                hof.append((res["val_loss"], rec, prog))
            else:
                print(f"  G{gen}.{idx:02d} {res['status']} | {prog.pretty()}", flush=True)

        hof.sort(key=lambda x: x[0])
        seen = set()
        dedup = []
        for item in hof:
            k = item[2].pretty()
            if k not in seen:
                seen.add(k)
                dedup.append(item)
        hof = dedup[:12]

        elites = [x[2] for x in hof[:3]] if hof else [QKVProgram.random(rng)]
        next_pop = [e.mutate(rng) for e in elites[:2]]
        n_imm = max(2, args.pop_size // 4)
        while len(next_pop) < args.pop_size - n_imm:
            if len(elites) >= 2 and rng.random() < 0.4:
                p1, p2 = rng.sample(elites, 2)
                next_pop.append(QKVProgram.crossover(p1, p2, rng).mutate(rng))
            else:
                next_pop.append(rng.choice(elites).mutate(rng))
        for _ in range(n_imm):
            next_pop.append(QKVProgram.random(rng))
        population = next_pop[: args.pop_size]

    # Automatic Rung-2 verification on BOTH Pure Attention (6x1) AND Looped HybridConv (4x2)!
    print(f"\n================ RUNG-2 VERIFICATION ({args.rung2_seconds:.0f}s each, Pure Attn 6x1) ================", flush=True)
    base_r2 = evaluate_prog(None, "attention", train_loader, val_loader, device, seconds=args.rung2_seconds, seed=args.seed, eval_steps=24)
    print(f"BASELINE Rung-2 (attn): val={base_r2['val_loss']:.4f}, tok/s={base_r2['tok_per_sec']:.0f}, M8={base_r2['mqar_8']}%", flush=True)
    summary = {"rung1_base": base_r1, "rung2_base_attn": base_r2, "survivors": []}
    for rank, (_, r1, prog) in enumerate(hof[: args.rung2_top_k], 1):
        r2 = evaluate_prog(prog, "attention", train_loader, val_loader, device, seconds=args.rung2_seconds, seed=args.seed, eval_steps=24)
        delta = r2["val_loss"] - base_r2["val_loss"] if r2["status"] == "ok" else float("inf")
        verdict = "VERIFIED WIN!" if delta < -0.005 else ("TIE" if abs(delta) <= 0.005 else "MIRAGE/LOSS")
        print(f"  TOP-{rank} [{verdict}] val={r2['val_loss']:.4f} ({delta:+.4f}) tok/s={r2.get('tok_per_sec',0):.0f} M8={r2.get('mqar_8',0):.1f}% | {prog.pretty()}", flush=True)
        summary["survivors"].append({"rank": rank, "verdict": verdict, "pretty": prog.pretty(), "program": prog.to_dict(), "rung1": r1, "rung2_attn": r2})

    # Also cross-check TOP-1 on 4x2 Looped HybridConv!
    if hof:
        print(f"\n================ CROSS-ARCH CHECK ({args.rung2_seconds:.0f}s, 4x2 Looped HybridConv) ================", flush=True)
        base_h = evaluate_prog(None, "hybrid_conv_3_1", train_loader, val_loader, device, seconds=args.rung2_seconds, seed=args.seed, eval_steps=24)
        top1_h = evaluate_prog(hof[0][2], "hybrid_conv_3_1", train_loader, val_loader, device, seconds=args.rung2_seconds, seed=args.seed, eval_steps=24)
        print(f"  HYBRID BASE : val={base_h['val_loss']:.4f}, tok/s={base_h['tok_per_sec']:.0f}, M8={base_h['mqar_8']}%", flush=True)
        print(f"  HYBRID TOP-1: val={top1_h['val_loss']:.4f} ({top1_h['val_loss']-base_h['val_loss']:+.4f}), tok/s={top1_h['tok_per_sec']:.0f}, M8={top1_h['mqar_8']}% | {hof[0][2].pretty()}", flush=True)
        summary["rung2_base_hybrid"] = base_h
        summary["top1_hybrid"] = top1_h

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

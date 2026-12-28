from __future__ import annotations

import copy
import math
import random

import torch
from torch.optim import Optimizer

from .optim import zeropower_via_newtonschulz5

# Register indices:
#   0: G (grad), 1: W (weight), 2: M1 (state1), 3: M2 (state2),
#   4..7: scratch registers
REG_NAMES = ["G", "W", "M1", "M2", "r4", "r5", "r6", "r7"]
NUM_REGS = len(REG_NAMES)

UNARY_OPS = (
    "neg",
    "abs",
    "sign",
    "tanh",
    "sin",
    "sq",
    "sqrt_abs",
    "inv_abs",
    "relu",
    "softsign",
    "orth3",
    "orth5",
    "row_norm",
    "col_norm",
    "rms_norm",
    "l2_norm",
)

BINARY_OPS = (
    "add",
    "sub",
    "mul",
    "div_safe",
    "max",
    "min",
    "lerp",
    "scale",
    "mask_pos",
    "time_lerp",
)

ALL_OPS = UNARY_OPS + BINARY_OPS


def _exec_op(op: str, a: torch.Tensor, b: torch.Tensor, c: float, t: float) -> torch.Tensor:
    eps = 1e-6
    if op == "neg":
        return -a
    if op == "abs":
        return a.abs()
    if op == "sign":
        return a.sign()
    if op == "tanh":
        return torch.tanh(a)
    if op == "sin":
        return torch.sin(a)
    if op == "sq":
        return (a * a).clamp(-1e4, 1e4)
    if op == "sqrt_abs":
        return (a.abs() + eps).sqrt()
    if op == "inv_abs":
        return 1.0 / (a.abs() + 1e-3)
    if op == "relu":
        return torch.relu(a)
    if op == "softsign":
        return a / (1.0 + a.abs())
    if op == "orth3":
        return zeropower_via_newtonschulz5(a, steps=3).to(a.dtype)
    if op == "orth5":
        return zeropower_via_newtonschulz5(a, steps=5).to(a.dtype)
    if op == "row_norm":
        return a / (a.float().pow(2).mean(dim=1, keepdim=True).sqrt() + eps).to(a.dtype)
    if op == "col_norm":
        return a / (a.float().pow(2).mean(dim=0, keepdim=True).sqrt() + eps).to(a.dtype)
    if op == "rms_norm":
        return a / (a.float().pow(2).mean().sqrt() + eps).to(a.dtype)
    if op == "l2_norm":
        return a / (a.float().norm() + eps).to(a.dtype)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return (a * b).clamp(-1e4, 1e4)
    if op == "div_safe":
        return (a / (b.abs() + 1e-3)).clamp(-1e3, 1e3)
    if op == "max":
        return torch.maximum(a, b)
    if op == "min":
        return torch.minimum(a, b)
    if op == "lerp":
        return (1.0 - c) * a + c * b
    if op == "scale":
        return a * c
    if op == "mask_pos":
        mask = (b > 0).to(a.dtype)
        return a * mask
    if op == "time_lerp":
        return (1.0 - t) * a + t * b
    raise ValueError(f"Unknown op: {op}")


def random_instruction(rng: random.Random) -> dict:
    op = rng.choice(ALL_OPS)
    dst = rng.randint(4, NUM_REGS - 1)  # write into scratch r4..r7
    src1 = rng.randint(0, NUM_REGS - 1)
    src2 = rng.randint(0, NUM_REGS - 1)
    c = rng.choice([0.01, 0.05, 0.1, 0.2, 0.5, 0.85, 0.9, 0.95, 0.99, 1.5, 2.0])
    return dict(op=op, dst=dst, src1=src1, src2=src2, c=c)


def random_symbolic_program(rng: random.Random) -> dict:
    n_inst = rng.randint(3, 8)
    insts = [random_instruction(rng) for _ in range(n_inst)]
    # Pick outputs from written scratch registers (or input regs)
    written = sorted({ins["dst"] for ins in insts})
    return dict(
        insts=insts,
        m1_out=rng.choice(written + [2]),
        m2_out=rng.choice(written + [3]),
        delta_out=rng.choice(written),
        lr=rng.choice([0.001, 0.003, 0.01, 0.025, 0.045, 0.08]),
        wd=rng.choice([0.0, 0.005, 0.01, 0.03]),
        scale_mode=rng.choice(["none", "spectral", "moonlight"]),
    )


def seed_spectral_muon_program() -> dict:
    """Exact Spectral-Muon represented in our raw symbolic register language (for baseline comparison)."""
    return dict(
        insts=[
            dict(op="lerp", dst=4, src1=2, src2=0, c=0.1),    # r4 = 0.9*M1 + 0.1*G (EMA momentum)
            dict(op="lerp", dst=5, src1=4, src2=0, c=0.1),    # r5 = Nesterov-like lookahead
            dict(op="orth5", dst=6, src1=5, src2=0, c=1.0),   # r6 = orth5(r5)
        ],
        m1_out=4,
        m2_out=3,
        delta_out=6,
        lr=0.045,
        wd=0.01,
        scale_mode="spectral",
    )


def seed_lion_program() -> dict:
    """Lion optimizer represented in our raw symbolic register language."""
    return dict(
        insts=[
            dict(op="lerp", dst=4, src1=2, src2=0, c=0.1),    # r4 = 0.9*M1 + 0.1*G
            dict(op="sign", dst=5, src1=4, src2=0, c=1.0),    # r5 = sign(r4)
            dict(op="lerp", dst=6, src1=2, src2=0, c=0.05),   # r6 = 0.95*M1 + 0.05*G
        ],
        m1_out=6,
        m2_out=3,
        delta_out=5,
        lr=0.003,
        wd=0.01,
        scale_mode="none",
    )


def mutate_symbolic_program(prog: dict, rng: random.Random) -> dict:
    child = copy.deepcopy(prog)
    insts = child["insts"]
    n_mut = rng.choice([1, 1, 2])
    for _ in range(n_mut):
        action = rng.choice(["add", "del", "replace_op", "rewire", "tweak_c", "tweak_out", "tweak_hp"])
        if action == "add" and len(insts) < 10:
            pos = rng.randint(0, len(insts))
            insts.insert(pos, random_instruction(rng))
        elif action == "del" and len(insts) > 2:
            insts.pop(rng.randrange(len(insts)))
        elif action == "replace_op":
            ins = insts[rng.randrange(len(insts))]
            ins["op"] = rng.choice(ALL_OPS)
        elif action == "rewire":
            ins = insts[rng.randrange(len(insts))]
            field = rng.choice(["dst", "src1", "src2"])
            ins[field] = rng.randint(4, NUM_REGS - 1) if field == "dst" else rng.randint(0, NUM_REGS - 1)
        elif action == "tweak_c":
            ins = insts[rng.randrange(len(insts))]
            ins["c"] = rng.choice([0.01, 0.03, 0.05, 0.1, 0.15, 0.25, 0.5, 0.85, 0.9, 0.95, 0.99, 1.5, 2.0])
        elif action == "tweak_out":
            written = sorted({ins["dst"] for ins in insts})
            field = rng.choice(["m1_out", "m2_out", "delta_out"])
            child[field] = rng.choice(written)
        elif action == "tweak_hp":
            if rng.random() < 0.6:
                child["lr"] = round(child["lr"] * rng.choice([0.5, 0.7, 1.3, 1.8]), 5)
                child["lr"] = max(1e-4, min(0.25, child["lr"]))
            else:
                child["scale_mode"] = rng.choice(["none", "spectral", "moonlight"])
                child["wd"] = rng.choice([0.0, 0.005, 0.01, 0.03])
    return child


def crossover_symbolic_programs(p1: dict, p2: dict, rng: random.Random) -> dict:
    child = copy.deepcopy(p1)
    cut1 = rng.randint(1, len(p1["insts"]))
    cut2 = rng.randint(0, len(p2["insts"]) - 1)
    merged = copy.deepcopy(p1["insts"][:cut1]) + copy.deepcopy(p2["insts"][cut2:])
    child["insts"] = merged[:10]
    if rng.random() < 0.5:
        child["lr"] = p2["lr"]
    if rng.random() < 0.5:
        child["scale_mode"] = p2["scale_mode"]
    written = sorted({ins["dst"] for ins in child["insts"]})
    if child["delta_out"] not in written:
        child["delta_out"] = written[-1]
    return child


def format_program(prog: dict) -> str:
    lines = []
    for ins in prog["insts"]:
        d, s1, s2, op, c = REG_NAMES[ins["dst"]], REG_NAMES[ins["src1"]], REG_NAMES[ins["src2"]], ins["op"], ins["c"]
        if op in UNARY_OPS:
            lines.append(f"{d}={op}({s1})")
        elif op == "scale":
            lines.append(f"{d}={s1}*{c}")
        elif op == "lerp":
            lines.append(f"{d}=lerp({s1},{s2},{c})")
        else:
            lines.append(f"{d}={op}({s1},{s2})")
    lines.append(f"M1<-{REG_NAMES[prog['m1_out']]} M2<-{REG_NAMES[prog['m2_out']]} dW<-{REG_NAMES[prog['delta_out']]}")
    return "; ".join(lines) + f" [lr={prog['lr']}, wd={prog['wd']}, scale={prog['scale_mode']}]"


class SymbolicMatrixOptimizer(Optimizer):
    """Executes an arbitrary evolved symbolic register-machine program on all 2D hidden matrices."""

    def __init__(self, params, program: dict):
        self.program = program
        self.progress = 0.0
        defaults = dict(lr=program["lr"], wd=program["wd"])
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        prog = self.program
        insts = prog["insts"]
        m1_out = prog["m1_out"]
        m2_out = prog["m2_out"]
        delta_out = prog["delta_out"]
        scale_mode = prog["scale_mode"]
        t = self.progress

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["wd"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "m1" not in state:
                    state["m1"] = torch.zeros_like(p)
                    state["m2"] = torch.zeros_like(p)

                m1 = state["m1"]
                m2 = state["m2"]
                regs = [g, p, m1, m2, g, m1, m2, g]

                for ins in insts:
                    regs[ins["dst"]] = _exec_op(ins["op"], regs[ins["src1"]], regs[ins["src2"]], ins["c"], t)

                state["m1"] = regs[m1_out].detach()
                state["m2"] = regs[m2_out].detach()
                delta = regs[delta_out]

                if scale_mode == "spectral":
                    scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                elif scale_mode == "moonlight":
                    scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                else:
                    scale = 1.0

                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(delta.to(p.dtype), alpha=-lr * scale)
        return None

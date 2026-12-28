from __future__ import annotations

import copy
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

# Registers for Cross-Loop Symbolic Transition Program (all shape (B, T, D)):
#   0: X   (output of current loop)
#   1: X0  (raw normalized token embedding)
#   2: H   (persistent cross-loop scratchpad / working memory)
#   3: DX  (X - prev_X: residual change / "surprise" of the loop just completed)
#   4..7: scratch registers
LOOP_REGS = ["X", "X0", "H", "DX", "r4", "r5", "r6", "r7"]
NUM_LOOP_REGS = len(LOOP_REGS)

LOOP_UNARY = ("neg", "tanh", "silu", "relu2", "sigmoid", "rms_norm", "shift1", "diff1", "fast_hebb")
LOOP_BINARY = ("add", "sub", "mul", "lerp", "gate_silu", "gate_sig", "max", "min")
LOOP_OPS = LOOP_UNARY + LOOP_BINARY


def _causal_fast_hebb(x: torch.Tensor) -> torch.Tensor:
    """
    Ultra-cheap, strictly causal 1-head linear Hebbian fast-weight memory:
      S_t = sum_{i<=t} norm(x_i) outer x_i  (computed via cumulative sum on a tiny 32-dim bottleneck!)
    Lets Loop k+1 query a global associative summary written across the sequence by Loop k.
    """
    B, T, D = x.shape
    # Project onto 16-dim orthogonal-like chunks by reshaping (zero extra params -> pure functional primitive!)
    G = 16
    assert D % G == 0
    C = D // G
    # q, k, v views: (B, T, G, C) -> compress key/query over G=16 groups
    q = F.rms_norm(x.view(B, T, G, C), (C,))
    k = F.elu(q) + 1.0
    # Causal associative memory: M_t = cumsum(k_t * v_t) / cumsum(k_t) (fast O(N) associative recall!)
    v = x.view(B, T, G, C)
    num = torch.cumsum(k * v, dim=1)
    den = torch.cumsum(k, dim=1).clamp_min(1e-4)
    out = (q * (num / den)).view(B, T, D)
    return F.rms_norm(out, (D,))


def _exec_loop_op(op: str, a: torch.Tensor, b: torch.Tensor, c: float) -> torch.Tensor:
    if op == "neg":
        return -a
    if op == "tanh":
        return torch.tanh(a)
    if op == "silu":
        return F.silu(a)
    if op == "relu2":
        return F.relu(a).square().clamp(-1e3, 1e3)
    if op == "sigmoid":
        return torch.sigmoid(a)
    if op == "rms_norm":
        return F.rms_norm(a, (a.shape[-1],), eps=1e-6)
    if op == "shift1":
        return F.pad(a[:, :-1, :], (0, 0, 1, 0))
    if op == "diff1":
        return a - F.pad(a[:, :-1, :], (0, 0, 1, 0))
    if op == "fast_hebb":
        return _causal_fast_hebb(a)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return (a * b).clamp(-1e3, 1e3)
    if op == "lerp":
        return (1.0 - c) * a + c * b
    if op == "gate_silu":
        return a * F.silu(b)
    if op == "gate_sig":
        return a * torch.sigmoid(b)
    if op == "max":
        return torch.maximum(a, b)
    if op == "min":
        return torch.minimum(a, b)
    raise ValueError(f"Unknown loop op: {op}")


def random_loop_inst(rng: random.Random) -> dict:
    return dict(
        op=rng.choice(LOOP_OPS),
        dst=rng.randint(4, NUM_LOOP_REGS - 1),
        src1=rng.randint(0, NUM_LOOP_REGS - 1),
        src2=rng.randint(0, NUM_LOOP_REGS - 1),
        c=rng.choice([0.1, 0.25, 0.5, 0.75, 0.9]),
    )


def random_loop_program(rng: random.Random) -> dict:
    n_inst = rng.randint(2, 6)
    insts = [random_loop_inst(rng) for _ in range(n_inst)]
    written = sorted({i["dst"] for i in insts})
    return dict(
        insts=insts,
        x_out=rng.choice(written),
        h_out=rng.choice(written + [0, 2]),
        blend=rng.choice([0.1, 0.25, 0.5, 1.0]),
        use_res=rng.choice([True, True, False]),
    )


def seed_vanilla_loop_program() -> dict:
    """Standard looped model baseline (identity transition)."""
    return dict(
        insts=[dict(op="rms_norm", dst=4, src1=0, src2=0, c=0.5)],
        x_out=4,
        h_out=0,
        blend=0.0,
        use_res=True,
    )


def seed_nesterov_depth_program() -> dict:
    """Nesterov-in-depth + cross-loop fast Hebbian memory seed."""
    return dict(
        insts=[
            dict(op="fast_hebb", dst=4, src1=0, src2=0, c=0.5),
            dict(op="lerp", dst=5, src1=3, src2=4, c=0.5),
            dict(op="gate_sig", dst=6, src1=5, src2=1, c=0.5),
        ],
        x_out=6,
        h_out=4,
        blend=0.25,
        use_res=True,
    )


def mutate_loop_program(prog: dict, rng: random.Random) -> dict:
    child = copy.deepcopy(prog)
    insts = child["insts"]
    for _ in range(rng.choice([1, 1, 2])):
        act = rng.choice(["add", "del", "op", "rewire", "out", "blend"])
        if act == "add" and len(insts) < 7:
            insts.insert(rng.randint(0, len(insts)), random_loop_inst(rng))
        elif act == "del" and len(insts) > 1:
            insts.pop(rng.randrange(len(insts)))
        elif act == "op":
            insts[rng.randrange(len(insts))]["op"] = rng.choice(LOOP_OPS)
        elif act == "rewire":
            ins = insts[rng.randrange(len(insts))]
            f = rng.choice(["dst", "src1", "src2", "c"])
            if f == "dst":
                ins[f] = rng.randint(4, NUM_LOOP_REGS - 1)
            elif f == "c":
                ins[f] = rng.choice([0.1, 0.25, 0.5, 0.75, 0.9])
            else:
                ins[f] = rng.randint(0, NUM_LOOP_REGS - 1)
        elif act == "out":
            written = sorted({i["dst"] for i in insts})
            child["x_out"] = rng.choice(written)
            child["h_out"] = rng.choice(written + [0, 2])
        elif act == "blend":
            child["blend"] = rng.choice([0.05, 0.15, 0.3, 0.5, 0.8, 1.0])
            child["use_res"] = rng.choice([True, True, False])
    return child


def format_loop_program(prog: dict) -> str:
    parts = []
    for ins in prog["insts"]:
        d, s1, s2, op, c = LOOP_REGS[ins["dst"]], LOOP_REGS[ins["src1"]], LOOP_REGS[ins["src2"]], ins["op"], ins["c"]
        if op in LOOP_UNARY:
            parts.append(f"{d}={op}({s1})")
        elif op == "lerp":
            parts.append(f"{d}=lerp({s1},{s2},{c})")
        else:
            parts.append(f"{d}={op}({s1},{s2})")
    x_expr = f"X+{prog['blend']}*{LOOP_REGS[prog['x_out']]}" if prog["use_res"] else f"{LOOP_REGS[prog['x_out']]}"
    return "; ".join(parts) + f" -> X'={x_expr}, H'={LOOP_REGS[prog['h_out']]}"


class SymbolicLoopTransition(nn.Module):
    """Executes an evolved symbolic transition program between loops of a looped NanoLM."""

    def __init__(self, d_model: int, prog: dict):
        super().__init__()
        self.prog = prog
        self.alpha = nn.Parameter(torch.tensor(float(prog["blend"])))

    def forward(
        self, x: torch.Tensor, x0: torch.Tensor, h: torch.Tensor, dx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        regs = [x, x0, h, dx, x, h, dx, x0]
        for ins in self.prog["insts"]:
            regs[ins["dst"]] = _exec_loop_op(ins["op"], regs[ins["src1"]], regs[ins["src2"]], ins["c"])
        out_x = regs[self.prog["x_out"]]
        out_h = regs[self.prog["h_out"]]
        if self.prog["use_res"]:
            x_next = x + self.alpha.to(x.dtype) * out_x
        else:
            x_next = out_x
        return x_next, out_h

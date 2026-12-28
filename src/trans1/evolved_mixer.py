from __future__ import annotations

import json
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def _act(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "silu":
        return F.silu(x)
    if name == "relu2":
        return F.relu(x).square()
    if name == "gelu":
        return F.gelu(x)
    if name == "tanh":
        return torch.tanh(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    return x


class CausalPrimitive(nn.Module):
    """One strictly causal sequence-mixing primitive inside an EvolvedMixer program."""

    def __init__(self, d_model: int, n_head: int, spec: dict):
        super().__init__()
        self.op = spec["op"]
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        if self.op == "shift1":
            self.mix = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        elif self.op == "diff1":
            self.scale = nn.Parameter(torch.full((1, 1, d_model), 0.25))
        elif self.op == "dconv":
            k = int(spec.get("k", 7))
            d = int(spec.get("dilation", 1))
            self.conv = nn.Conv1d(
                d_model, d_model, kernel_size=k, dilation=d, groups=d_model, padding=(k - 1) * d, bias=False
            )
        elif self.op == "hyper":
            self.k = int(spec.get("k", 5))
            self.w_proj = nn.Linear(d_model, n_head * self.k, bias=False)
        elif self.op == "ema":
            self.alpha_logit = nn.Parameter(torch.linspace(-3.5, 1.5, d_model))
        else:
            raise ValueError(f"Unknown primitive op: {self.op}")

    def forward(self, u: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
        B, T, C = u.shape
        if self.op == "shift1":
            prev = F.pad(u[:, :-1, :], (0, 0, 1, 0))
            m = torch.sigmoid(self.mix).to(u.dtype)
            return m * u + (1.0 - m) * prev
        if self.op == "diff1":
            prev = F.pad(u[:, :-1, :], (0, 0, 1, 0))
            return u + self.scale.to(u.dtype) * (u - prev)
        if self.op == "dconv":
            return self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2)
        if self.op == "hyper":
            w = F.softmax(self.w_proj(x_ref).view(B, T, self.n_head, self.k), dim=-1)
            u_pad = F.pad(u, (0, 0, self.k - 1, 0))
            u_win = u_pad.unfold(dimension=1, size=self.k, step=1).view(B, T, self.n_head, self.head_dim, self.k)
            return (u_win * w.unsqueeze(-2)).sum(dim=-1).reshape(B, T, C)
        if self.op == "ema":
            alpha = torch.sigmoid(self.alpha_logit.float())
            decay = 1.0 - alpha
            t = torch.arange(T, device=u.device, dtype=torch.float32)
            log_k = torch.log(alpha.clamp_min(1e-6))[:, None] + t[None, :] * torch.log(decay.clamp_min(1e-6))[:, None]
            kernel = torch.exp(log_k)
            n_fft = 2 * T
            U = torch.fft.rfft(u.transpose(1, 2).float(), n=n_fft, dim=-1)
            K = torch.fft.rfft(kernel, n=n_fft, dim=-1)[None, :, :]
            return torch.fft.irfft(U * K, n=n_fft, dim=-1)[..., :T].transpose(1, 2).to(u.dtype)
        return u


class EvolvedMixer(nn.Module):
    """
    A dynamically constructed PyTorch sequence mixer compiled from a JSON program spec.

    Program spec example:
      {
        "topology": "parallel" | "series",
        "ops": [{"op": "shift1"}, {"op": "dconv", "k": 7, "dilation": 1}, {"op": "hyper", "k": 5}],
        "gate_act": "silu" | "relu2" | "gelu" | "sigmoid" | "none",
        "post_norm": true | false,
        "pre_act": "none" | "silu" | "relu2"
      }
    """

    def __init__(self, cfg: ModelConfig, spec: dict, layer_idx: int = 0):
        super().__init__()
        self.spec = spec
        self.topology = spec.get("topology", "series")
        self.gate_act = spec.get("gate_act", "silu")
        self.pre_act = spec.get("pre_act", "none")
        self.post_norm = bool(spec.get("post_norm", False))
        self.norm_eps = cfg.norm_eps

        use_gate = self.gate_act != "none"
        self.use_gate = use_gate
        self.in_proj = nn.Linear(cfg.d_model, (2 if use_gate else 1) * cfg.d_model, bias=False)
        self.ops = nn.ModuleList([CausalPrimitive(cfg.d_model, cfg.n_head, op_spec) for op_spec in spec["ops"]])
        if self.topology == "parallel" and len(self.ops) > 1:
            self.branch_weights = nn.Parameter(torch.zeros(len(self.ops)))
        else:
            self.branch_weights = None
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_gate:
            u, gate = self.in_proj(x).chunk(2, dim=-1)
        else:
            u, gate = self.in_proj(x), None

        if self.pre_act != "none":
            u = _act(self.pre_act, u)

        if self.topology == "parallel":
            outs = [op(u, x) for op in self.ops]
            if self.branch_weights is not None:
                ws = F.softmax(self.branch_weights, dim=0).to(u.dtype)
                y = sum(w * o for w, o in zip(ws, outs))
            else:
                y = outs[0]
        else:
            y = u
            for op in self.ops:
                y = op(y, x)

        if self.post_norm:
            y = F.rms_norm(y, (y.shape[-1],), eps=self.norm_eps)
        if gate is not None:
            y = y * _act(self.gate_act, gate)
        return self.o_proj(y), v0


def parse_evolved_spec(spec_json: str) -> dict:
    return json.loads(spec_json)

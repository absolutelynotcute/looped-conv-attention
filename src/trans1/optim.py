from __future__ import annotations

import math
import os

import torch
from torch.optim import AdamW, Optimizer


def _zeropower_ns5_eager(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G in BF16.
    Coefficients from Keller Jordan's Muon / modded-nanogpt.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


_zeropower_ns5_compiled = torch.compile(_zeropower_ns5_eager)


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Use Triton-compiled NS5 on CUDA, and eager pure-PyTorch NS5 on Trainium/XLA/CPU."""
    if G.is_cuda and not os.environ.get("TRANS1_NO_COMPILE"):
        return _zeropower_ns5_compiled(G, steps=steps)
    return _zeropower_ns5_eager(G, steps=steps)


class Muon(Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz.
    Use strictly for 2D hidden layer weight matrices (not embeddings, lm_head, or 1D/scalar params).
    Supports evolvable late-2026 variants:
      - ns_steps (3..5): Newton-Schulz iterations
      - cautious: Cautious update masking (only apply updates aligned with current gradient sign)
      - normuon: NorMuon row-wise second-moment variance normalization after orthogonalization
      - scale_mode: "moonlight" (0.2*sqrt(max(m,n))), "spectral" (sqrt(max(1, m/n))), "rms" (sqrt(m/n))
    """

    def __init__(
        self,
        params,
        lr: float = 0.025,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        cautious: bool = False,
        normuon: bool = False,
        scale_mode: str = "moonlight",
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            cautious=cautious,
            normuon=normuon,
            scale_mode=scale_mode,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            cautious = group["cautious"]
            normuon = group["normuon"]
            scale_mode = group["scale_mode"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.ndim != 2:
                    raise ValueError(f"Muon only supports 2D tensors, got shape {tuple(g.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf

                orth = zeropower_via_newtonschulz5(update, steps=ns_steps).to(p.dtype)

                if normuon:
                    # NorMuon: per-row second-moment EMA normalization (keeps row norms balanced)
                    if "row_v" not in state:
                        state["row_v"] = torch.ones((p.size(0), 1), device=p.device, dtype=torch.float32)
                    v_row = state["row_v"]
                    row_mean_sq = orth.float().square().mean(dim=1, keepdim=True)
                    v_row.mul_(0.95).add_(row_mean_sq, alpha=0.05)
                    orth = orth / v_row.sqrt().clamp_min(1e-6).to(p.dtype)
                    # Re-normalize overall RMS to match vanilla orth
                    orth = orth * (1.0 / math.sqrt(max(p.size(0), p.size(1)))) * math.sqrt(min(p.size(0), p.size(1)))

                if cautious:
                    # Cautious Muon: zero out coordinates disagreeing with current grad sign, rescale to preserve step size
                    mask = (orth * g > 0).to(p.dtype)
                    mask = mask / mask.mean().clamp_min(1e-3)
                    orth = orth * mask

                if scale_mode == "spectral":
                    scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                elif scale_mode == "rms":
                    scale = 0.25 * math.sqrt(p.size(0) / p.size(1))
                else:
                    scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))

                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)

        return loss


def build_optimizers(
    model: torch.nn.Module,
    muon_lr: float = 0.025,
    muon_momentum: float = 0.95,
    emb_lr: float = 0.01,
    head_lr: float = 0.004,
    weight_decay: float = 0.01,
    ns_steps: int = 5,
    nesterov: bool = True,
    cautious: bool = False,
    normuon: bool = False,
    scale_mode: str = "moonlight",
) -> list[Optimizer]:
    """
    Split parameters (modded-nanogpt / nanochat recipe):
      - 2D hidden matrices -> Muon (with evolvable variants)
      - tok_emb            -> fused AdamW (higher emb_lr, betas=(0.8, 0.95))
      - lm_head & scalars  -> fused AdamW (head_lr, betas=(0.8, 0.95))
    """
    muon_params = []
    emb_params = []
    head_params = []
    scalar_params = []

    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))

        if "tok_emb" in name:
            emb_params.append(p)
        elif "lm_head" in name:
            head_params.append(p)
        elif p.ndim == 2:
            muon_params.append(p)
        else:
            scalar_params.append(p)

    optimizers: list[Optimizer] = []
    if muon_params:
        optimizers.append(
            Muon(
                muon_params,
                lr=muon_lr,
                momentum=muon_momentum,
                nesterov=nesterov,
                ns_steps=ns_steps,
                weight_decay=weight_decay,
                cautious=cautious,
                normuon=normuon,
                scale_mode=scale_mode,
            )
        )

    adam_groups = []
    if emb_params:
        adam_groups.append({"params": emb_params, "lr": emb_lr, "weight_decay": 0.0})
    if head_params:
        adam_groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    if scalar_params:
        adam_groups.append({"params": scalar_params, "lr": head_lr, "weight_decay": 0.0})

    optimizers.append(
        AdamW(
            adam_groups,
            betas=(0.8, 0.95),
            eps=1e-10,
            fused=torch.cuda.is_available(),
        )
    )
    return optimizers


def wsd_lr_multiplier(step: int, max_steps: int, warmup_steps: int, decay_steps: int, min_lr_ratio: float = 0.05) -> float:
    """Warmup - Stable - Decay (WSD) schedule multiplier in [min_lr_ratio, 1.0]."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    decay_start = max(warmup_steps, max_steps - decay_steps)
    if step < decay_start:
        return 1.0
    progress = min(1.0, (step - decay_start) / max(1, max_steps - decay_start))
    return 1.0 - progress * (1.0 - min_lr_ratio)


def muon_momentum_schedule(step: int, start: float = 0.85, end: float = 0.95, warmup_steps: int = 300) -> float:
    """Linearly warm up Muon momentum from 0.85 -> 0.95 (modded-nanogpt)."""
    frac = min(1.0, step / max(1, warmup_steps))
    return start + frac * (end - start)

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin caches of shape (1, 1, seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, T, D)."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos = cos[:, :, : x.shape[2], :].to(x.dtype)
    sin = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    """
    Modern SOTA FlashAttention-2 (SDPA) mixer with:
      - RoPE + GQA support
      - QK-Norm (RMSNorm on Q and K)
      - ResFormer Value-Residual mixing (blending layer 0's values v0 into deeper layers)
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.qk_norm = cfg.qk_norm
        self.use_value_residual = cfg.use_value_residual
        self.norm_eps = cfg.norm_eps

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)

        if self.use_value_residual and layer_idx > 0:
            self.v_mix = nn.Parameter(torch.zeros(1, cfg.n_kv_head, 1, 1))
        else:
            self.v_mix = None

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
        cache: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.use_value_residual:
            if v0 is None:
                v0 = v
                if self.v_mix is not None:
                    # Keep v_mix in the autograd graph for DDP when first attention layer has layer_idx > 0
                    v = v + 0.0 * self.v_mix.to(v.dtype)
            elif self.v_mix is not None:
                alpha = torch.sigmoid(self.v_mix).to(v.dtype)
                v = (1.0 - alpha) * v + alpha * v0

        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,), eps=self.norm_eps)
            k = F.rms_norm(k, (self.head_dim,), eps=self.norm_eps)

        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        incremental = cache is not None and "kv" in cache
        if incremental:
            prev_k, prev_v = cache["kv"]
            k = torch.cat((prev_k, k), dim=2)
            v = torch.cat((prev_v, v), dim=2)
        if cache is not None:
            cache["kv"] = (k, v)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=not incremental, enable_gqa=self.n_kv_head != self.n_head)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y), v0


class GatedConvMixer(nn.Module):
    """
    Ultra-cheap, zero-dependency causal gated depthwise convolution mixer (Hyena/ShortConv-inspired).
    O(N) time, O(1) inference state. Great fast baseline and Stage-3 evolutionary primitive.
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0, kernel_size: int = 7):
        super().__init__()
        self.layer_idx = layer_idx
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.conv = nn.Conv1d(
            cfg.d_model,
            cfg.d_model,
            kernel_size=kernel_size,
            groups=cfg.d_model,
            padding=kernel_size - 1,
            bias=False,
        )
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
        cache: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        if cache is not None:
            if "tail" in cache:
                u = torch.cat((cache["tail"], u), dim=1)
            cache["tail"] = u[:, -(self.kernel_size - 1):].clone()
        y = self.conv(u.transpose(1, 2))[..., u.size(1)-T:u.size(1)].transpose(1, 2)
        y = y * F.silu(gate)
        return self.o_proj(y), v0


class MultiScaleGatedConvMixer(nn.Module):
    """
    Stage-4 custom sneaky mixer: splits channels into 4 parallel causal depthwise conv
    branches with exponential dilations (1, 2, 4, 8) and kernel_size=4, giving a
    25-token multi-scale receptive field at the same parameter/FLOP budget as GatedConv.
    100% native PyTorch -> fully fused by torch.compile.
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.in_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.dilations = (1, 2, 4, 8)
        assert cfg.d_model % len(self.dilations) == 0
        c_branch = cfg.d_model // len(self.dilations)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    c_branch,
                    c_branch,
                    kernel_size=4,
                    dilation=d,
                    groups=c_branch,
                    padding=3 * d,
                    bias=False,
                )
                for d in self.dilations
            ]
        )
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        chunks = u.transpose(1, 2).chunk(len(self.convs), dim=1)
        ys = [conv(ch)[..., :T] for conv, ch in zip(self.convs, chunks)]
        y = torch.cat(ys, dim=1).transpose(1, 2)
        y = y * F.silu(gate)
        return self.o_proj(y), v0


class ConvSelfAttention(CausalSelfAttention):
    """
    Stage-4 custom sneaky mixer: FlashAttention-2 with a tiny 4-tap causal depthwise
    conv injected on Q, K, V before QK-Norm & RoPE (Primer / ShortConv-Attention hybrid).
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__(cfg, layer_idx=layer_idx)
        dim = cfg.n_head * cfg.head_dim
        kv_dim = cfg.n_kv_head * cfg.head_dim
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim, padding=3, bias=False)
        self.k_conv = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, padding=3, bias=False)
        self.v_conv = nn.Conv1d(kv_dim, kv_dim, kernel_size=4, groups=kv_dim, padding=3, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        q = self.q_conv(self.q_proj(x).transpose(1, 2))[..., :T].transpose(1, 2)
        k = self.k_conv(self.k_proj(x).transpose(1, 2))[..., :T].transpose(1, 2)
        v = self.v_conv(self.v_proj(x).transpose(1, 2))[..., :T].transpose(1, 2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.use_value_residual:
            if v0 is None:
                v0 = v
                if self.v_mix is not None:
                    # Keep v_mix in the autograd graph for DDP when first attention layer has layer_idx > 0
                    v = v + 0.0 * self.v_mix.to(v.dtype)
            elif self.v_mix is not None:
                alpha = torch.sigmoid(self.v_mix).to(v.dtype)
                v = (1.0 - alpha) * v + alpha * v0

        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,), eps=self.norm_eps)
            k = F.rms_norm(k, (self.head_dim,), eps=self.norm_eps)

        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_kv_head != self.n_head:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y), v0


class DifferentialSelfAttention(CausalSelfAttention):
    """
    Crazy Idea #3: Differential Attention (Microsoft DiffTransformer).
    Splits Q, K into two half-dim streams and computes SDPA(Q1, K1, V) - lambda * SDPA(Q2, K2, V)
    to subtract background attention noise and sharpen induction heads.
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__(cfg, layer_idx=layer_idx)
        assert self.head_dim % 2 == 0
        self.half_dim = self.head_dim // 2
        self.lambda_init = 0.8 - 0.6 * (layer_idx / max(1, cfg.n_layer))
        self.lambda_q1 = nn.Parameter(torch.zeros(self.half_dim))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.half_dim))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.half_dim))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.half_dim))

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.use_value_residual:
            if v0 is None:
                v0 = v
                if self.v_mix is not None:
                    # Keep v_mix in the autograd graph for DDP when first attention layer has layer_idx > 0
                    v = v + 0.0 * self.v_mix.to(v.dtype)
            elif self.v_mix is not None:
                alpha = torch.sigmoid(self.v_mix).to(v.dtype)
                v = (1.0 - alpha) * v + alpha * v0

        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,), eps=self.norm_eps)
            k = F.rms_norm(k, (self.head_dim,), eps=self.norm_eps)

        cos, sin = rope
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        q1, q2 = q.split(self.half_dim, dim=-1)
        k1, k2 = k.split(self.half_dim, dim=-1)

        enable_gqa = self.n_kv_head != self.n_head
        a1 = F.scaled_dot_product_attention(q1, k1, v, is_causal=True, enable_gqa=enable_gqa)
        a2 = F.scaled_dot_product_attention(q2, k2, v, is_causal=True, enable_gqa=enable_gqa)

        lam = (
            torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
            - torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))
            + self.lambda_init
        ).to(a1.dtype)
        y = F.rms_norm(a1 - lam * a2, (self.head_dim,), eps=self.norm_eps) * (1.0 - self.lambda_init)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y), v0


class EMAGatedConvMixer(nn.Module):
    """
    Crazy Idea #2: Pure-PyTorch Multi-Timescale Causal EMA + GatedConv.
    Half the channels run sharp local k=7 depthwise conv; the other half run an exact
    full-sequence causal Exponential Moving Average via zero-padded FFT (infinite receptive
    field, O(N log N), zero external kernels).
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0, kernel_size: int = 7):
        super().__init__()
        assert cfg.d_model % 2 == 0
        self.half_c = cfg.d_model // 2
        self.in_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.conv = nn.Conv1d(
            self.half_c,
            self.half_c,
            kernel_size=kernel_size,
            groups=self.half_c,
            padding=kernel_size - 1,
            bias=False,
        )
        # Initialize per-channel EMA decay rates across a log-spaced range of timescales
        init_logits = torch.linspace(-3.5, 1.5, self.half_c)
        self.ema_alpha_logit = nn.Parameter(init_logits)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _causal_ema_fft(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, C, T)
        B, C, T = u.shape
        alpha = torch.sigmoid(self.ema_alpha_logit.float())  # (C,)
        decay = 1.0 - alpha  # (C,)
        t = torch.arange(T, device=u.device, dtype=torch.float32)
        # Causal impulse response: k[c, t] = alpha_c * (1 - alpha_c)^t
        log_k = torch.log(alpha.clamp_min(1e-6))[:, None] + t[None, :] * torch.log(decay.clamp_min(1e-6))[:, None]
        kernel = torch.exp(log_k)  # (C, T)
        n_fft = 2 * T
        U = torch.fft.rfft(u.float(), n=n_fft, dim=-1)
        K = torch.fft.rfft(kernel, n=n_fft, dim=-1)[None, :, :]
        y = torch.fft.irfft(U * K, n=n_fft, dim=-1)[..., :T]
        return y.to(u.dtype)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_conv, u_ema = u.transpose(1, 2).chunk(2, dim=1)
        y_conv = self.conv(u_conv)[..., :T]
        y_ema = self._causal_ema_fft(u_ema)
        y = torch.cat((y_conv, y_ema), dim=1).transpose(1, 2)
        y = y * F.silu(gate)
        return self.o_proj(y), v0


class HyperConvMixer(nn.Module):
    """
    Crazy Idea #4: Dynamic Token-Conditioned Conv ('HyperConv').
    Each token predicts input-dependent 5-tap softmax mixing weights per head over
    [x_t, x_{t-1}, ..., x_{t-4}] — ultra-cheap O(N) dynamic local attention with no QK^T!
    """

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0, tap_size: int = 5):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.tap_size = tap_size
        self.in_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.weight_proj = nn.Linear(cfg.d_model, cfg.n_head * tap_size, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, C = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        # Dynamic per-token, per-head causal tap weights: (B, T, H, K)
        w = F.softmax(self.weight_proj(x).view(B, T, self.n_head, self.tap_size), dim=-1)
        # Strictly causal sliding window of size K ending at position t: (B, T, H, D, K)
        u_pad = F.pad(u, (0, 0, self.tap_size - 1, 0))
        u_win = u_pad.unfold(dimension=1, size=self.tap_size, step=1)  # (B, T, C, K)
        u_win = u_win.view(B, T, self.n_head, self.head_dim, self.tap_size)
        y = (u_win * w.unsqueeze(-2)).sum(dim=-1).reshape(B, T, C)
        y = y * F.silu(gate)
        return self.o_proj(y), v0


class _FLAMixerBase(nn.Module):
    """Base wrapper disabling dynamo around already-fused FLA Triton kernels."""

    layer: nn.Module

    @torch.compiler.disable
    def _run_fla(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layer(x)
        return out[0] if isinstance(out, tuple) else out

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._run_fla(x), v0


class GatedDeltaNetMixer(_FLAMixerBase):
    """SOTA linear-attention delta-rule mixer (`fla.layers.GatedDeltaNet`)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        from fla.layers import GatedDeltaNet

        self.layer = GatedDeltaNet(
            hidden_size=cfg.d_model,
            expand_v=1.0,
            num_heads=cfg.n_head,
            head_dim=cfg.head_dim,
            layer_idx=layer_idx,
        )


class GLAMixer(_FLAMixerBase):
    """Fast chunkwise Gated Linear Attention (`fla.layers.GatedLinearAttention`)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        from fla.layers import GatedLinearAttention

        self.layer = GatedLinearAttention(
            hidden_size=cfg.d_model,
            expand_k=0.5,
            expand_v=1.0,
            num_heads=cfg.n_head,
            layer_idx=layer_idx,
        )


class RWKV7Mixer(_FLAMixerBase):
    """RWKV-7 ('Goose') parallelizable modern RNN (`fla.layers.RWKV7Attention`)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        from fla.layers import RWKV7Attention

        self.layer = RWKV7Attention(
            hidden_size=cfg.d_model,
            head_dim=cfg.head_dim,
            num_heads=cfg.n_head,
            layer_idx=layer_idx,
            num_hidden_layers=cfg.n_layer,
        )


class KimiDeltaMixer(_FLAMixerBase):
    """Moonshot Kimi Delta Attention (`fla.layers.KimiDeltaAttention`)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0):
        super().__init__()
        from fla.layers import KimiDeltaAttention

        self.layer = KimiDeltaAttention(
            hidden_size=cfg.d_model,
            expand_v=1.0,
            num_heads=cfg.n_head,
            head_dim=cfg.head_dim,
            layer_idx=layer_idx,
        )


AVAILABLE_MIXERS = (
    "attention",
    "conv_attn",
    "gated_conv",
    "ms_conv",
    "gla",
    "gated_deltanet",
    "rwkv7",
    "kimi_delta",
    "hybrid_conv_3_1",
    "hybrid_conv_4_10",
    "hybrid_conv_4_10_tied_attn",
    "hybrid_conv_cattn_3_1",
    "hybrid_conv_diffattn_3_1",
    "hybrid_ema_conv_3_1",
    "hybrid_hyperconv_3_1",
    "hybrid_msconv_3_1",
    "hybrid_msconv_1_1",
    "hybrid_gla_3_1",
    "hybrid_deltanet_3_1",
    "hybrid_rwkv7_3_1",
    "evolved",
    "hybrid_evolved_3_1",
)


def build_mixer(cfg: ModelConfig, layer_idx: int) -> nn.Module:
    """
    Factory for the sequence/token mixer at `layer_idx`.
    All mixers share the uniform contract: forward(x, rope, v0=None) -> (out, v0).
    """
    name = cfg.mixer
    is_attn_slot = (layer_idx + 1) % 4 == 0

    if name == "attention":
        return CausalSelfAttention(cfg, layer_idx=layer_idx)
    if name == "conv_attn":
        return ConvSelfAttention(cfg, layer_idx=layer_idx)
    if name == "gated_conv":
        return GatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "ms_conv":
        return MultiScaleGatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "gla":
        return GLAMixer(cfg, layer_idx=layer_idx)
    if name == "gated_deltanet":
        return GatedDeltaNetMixer(cfg, layer_idx=layer_idx)
    if name == "rwkv7":
        return RWKV7Mixer(cfg, layer_idx=layer_idx)
    if name == "kimi_delta":
        return KimiDeltaMixer(cfg, layer_idx=layer_idx)

    # Dominant 2026 production pattern: 3 linear/recurrent layers : 1 full Attention layer
    if name == "hybrid_conv_3_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else GatedConvMixer(cfg, layer_idx=layer_idx)
    if name in ("hybrid_conv_4_10", "hybrid_conv_4_10_tied_attn"):
        # Control 1 / Control 2: 12-layer CCCACCCCCACC (Attention at 1-indexed layers 4 and 10, matching 6x2 hybrid)
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if layer_idx in (3, 9) else GatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_conv_cattn_3_1":
        return ConvSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else GatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_conv_diffattn_3_1":
        return DifferentialSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else GatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_ema_conv_3_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else EMAGatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_hyperconv_3_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else HyperConvMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_msconv_3_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else MultiScaleGatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_msconv_1_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if (layer_idx + 1) % 2 == 0 else MultiScaleGatedConvMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_gla_3_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else GLAMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_deltanet_3_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else GatedDeltaNetMixer(cfg, layer_idx=layer_idx)
    if name == "hybrid_rwkv7_3_1":
        return CausalSelfAttention(cfg, layer_idx=layer_idx) if is_attn_slot else RWKV7Mixer(cfg, layer_idx=layer_idx)
    if name == "evolved":
        from .evolved_mixer import EvolvedMixer, parse_evolved_spec
        return EvolvedMixer(cfg, parse_evolved_spec(cfg.mixer_spec), layer_idx=layer_idx)
    if name == "hybrid_evolved_3_1":
        if is_attn_slot:
            return CausalSelfAttention(cfg, layer_idx=layer_idx)
        from .evolved_mixer import EvolvedMixer, parse_evolved_spec
        return EvolvedMixer(cfg, parse_evolved_spec(cfg.mixer_spec), layer_idx=layer_idx)

    raise ValueError(f"Unknown mixer '{name}'. Choose from: {list(AVAILABLE_MIXERS)}")

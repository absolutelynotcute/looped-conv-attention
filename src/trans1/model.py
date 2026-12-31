from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .config import ModelConfig
from .mixers import build_mixer, precompute_rope


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ReLU2MLP(nn.Module):
    """modded-nanogpt / nanochat SOTA MLP: faster (2 GEMMs) and stronger at small scale."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.up_proj = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


class SparseMoEMLP(nn.Module):
    """
    DeepSeek-V3 / Qwen3-MoE style tiny sparse MoE:
      - 1 always-active shared expert + 4 routed experts (top-2)
      - Batched pure-PyTorch BF16 implementation (torch.compile friendly)
    """

    def __init__(self, cfg: ModelConfig, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        h_shared = ((int(cfg.d_model * 1.5) + 63) // 64) * 64
        h_exp = ((int(cfg.d_model * 1.5) + 63) // 64) * 64
        self.shared_up = nn.Linear(cfg.d_model, h_shared, bias=False)
        self.shared_down = nn.Linear(h_shared, cfg.d_model, bias=False)
        self.router = nn.Linear(cfg.d_model, n_experts, bias=False)
        self.exp_up = nn.Parameter(torch.randn(n_experts, cfg.d_model, h_exp) * (cfg.d_model ** -0.5))
        self.exp_down = nn.Parameter(torch.zeros(n_experts, h_exp, cfg.d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_out = self.shared_down(F.relu(self.shared_up(x)).square())
        # Soft top-k routing across all 4 small experts (clean, zero dynamic-shape graph breaks!)
        logits = self.router(x)
        top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = torch.zeros_like(logits).scatter_(-1, top_idx, F.softmax(top_vals, dim=-1).to(logits.dtype))
        # Compute all 4 tiny expert outputs in parallel via batched einsum: (B, T, E, D)
        h = F.relu(torch.einsum("btd,edh->bteh", x, self.exp_up.to(x.dtype))).square()
        exp_outs = torch.einsum("bteh,ehd->bted", h, self.exp_down.to(x.dtype))
        routed_out = (exp_outs * weights.unsqueeze(-1)).sum(dim=2)
        return shared_out + routed_out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.parallel_block = cfg.parallel_block
        self.norm1 = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mixer = build_mixer(cfg, layer_idx)
        self.norm2 = None if cfg.parallel_block else nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        if cfg.mlp_type == "swiglu":
            self.mlp = SwiGLUMLP(cfg)
        elif cfg.mlp_type == "moe":
            self.mlp = SparseMoEMLP(cfg)
        else:
            self.mlp = ReLU2MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        v0: torch.Tensor | None = None,
        cache: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        kwargs = {} if cache is None else {"cache": cache}
        if self.parallel_block:
            h = self.norm1(x)
            mx, v0 = self.mixer(h, rope, v0=v0, **kwargs)
            x = x + mx + self.mlp(h)
            return x, v0
        mx, v0 = self.mixer(self.norm1(x), rope, v0=v0, **kwargs)
        x = x + mx
        x = x + self.mlp(self.norm2(x))
        return x, v0


class NanoLM(nn.Module):
    """
    Late-2026 SOTA small language model (modded-nanogpt + nanochat recipe):
      - Pre-RMSNorm + RoPE + QK-Norm + ReLU² MLP
      - Zero-init residual projections & untied zero-init lm_head
      - Learnable per-layer residual & x0 embedding skip scaling
      - U-Net encoder->decoder skip connections
      - Value-residual (ResFormer) mixing across attention layers
      - Logit soft-capping (tanh)
      - Swappable TokenMixer interface for Phase 2
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = False
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        if cfg.mixer == "hybrid_conv_4_10_tied_attn" and cfg.n_layer >= 10:
            # Control 2: Share ONLY the two Attention mixers (layers 4 & 10); keep all Conv & MLP weights untied
            self.blocks[9].mixer = self.blocks[3].mixer
        self.norm_f = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        if cfg.use_x0_skip:
            self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layer))
            self.x0_lambdas = nn.Parameter(torch.full((cfg.n_layer,), 0.1))
        else:
            self.resid_lambdas = None
            self.x0_lambdas = None

        self.n_encoder = cfg.n_layer // 2
        self.n_decoder = cfg.n_layer - self.n_encoder
        if cfg.use_unet_skips and self.n_encoder > 0:
            self.skip_weights = nn.Parameter(torch.ones(self.n_encoder))
        else:
            self.skip_weights = None

        if cfg.n_loops > 1:
            self.loop_embs = nn.Parameter(torch.zeros(cfg.n_loops, 1, 1, cfg.d_model))
        else:
            self.loop_embs = None
        self.loop_transition: nn.Module | None = None

        if cfg.mtp_weight > 0.0:
            # Lightweight DeepSeek-V3 style t+2 prediction adapter reusing lm_head (zero inference cost!)
            self.mtp_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.mtp_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        else:
            self.mtp_proj = None
            self.mtp_norm = None

        cos, sin = precompute_rope(cfg.seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        # Standard Muon-friendly init: uniform/normal on projections, exact zero on residual outputs & untied head
        std = self.cfg.d_model ** -0.5
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith(("o_proj", "down_proj")):
                    nn.init.zeros_(module.weight)
                elif name == "lm_head" and not self.cfg.tie_embeddings:
                    nn.init.zeros_(module.weight)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n

    def estimate_mfu(self, tokens_per_sec: float, peak_tflops: float = 71.0) -> float:
        """Estimate Model FLOPs Utilization against RTX 3090 BF16 Tensor Core peak (71 TFLOPS)."""
        N = self.num_parameters(non_embedding=False)
        L, H, Q, T = self.cfg.n_layer, self.cfg.n_head, self.cfg.head_dim, self.cfg.seq_len
        flops_per_token = 6 * N + 12 * L * H * Q * T
        achieved_tflops = (flops_per_token * tokens_per_sec) / 1e12
        return 100.0 * achieved_tflops / peak_tflops

    def _project_logits(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(x)
        if self.cfg.logit_softcap > 0.0:
            cap = self.cfg.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits

    def _run_one_loop(self, x: torch.Tensor, x0: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], loop_idx: int, cache: dict | None = None) -> torch.Tensor:
        if self.loop_embs is not None:
            x = x + self.loop_embs[loop_idx].to(x.dtype)
        v0: torch.Tensor | None = None
        skips: list[torch.Tensor] = []

        for i, block in enumerate(self.blocks):
            if self.skip_weights is not None and i >= self.n_encoder and skips:
                skip_idx = i - self.n_encoder
                x = x + self.skip_weights[skip_idx].to(x.dtype) * skips.pop()

            if self.resid_lambdas is not None:
                x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0

            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x, v0 = grad_ckpt(block, x, rope, v0, use_reentrant=False)
            else:
                state = None if cache is None else cache.setdefault((loop_idx, i), {})
                x, v0 = block(x, rope, v0=v0, cache=state)

            if self.skip_weights is not None and i < self.n_encoder:
                skips.append(x)
        return x

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops_override: int | None = None,
        truncate_first_loop: bool = False,
        decode_cache: dict | None = None,
        full_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        assert T <= self.cfg.seq_len, f"Sequence length {T} exceeds max {self.cfg.seq_len}"
        x = self.emb_norm(self.tok_emb(idx))
        x0 = x
        h_loop = x
        rope = (self.rope_cos, self.rope_sin)
        if decode_cache is not None:
            offset = decode_cache.get("position", 0)
            if (self.training or torch.is_grad_enabled() or self.cfg.mixer != "hybrid_conv_3_1"
                    or self.cfg.mixer_spec or (offset and T != 1) or offset + T > self.cfg.seq_len):
                raise ValueError("Cache requires hybrid_conv_3_1 eval/no_grad and single-token continuation")
            rope = tuple(t[:, :, offset:offset+T] for t in rope)
            decode_cache["position"] = offset + T
        active_loops = self.cfg.n_loops if n_loops_override is None else n_loops_override

        for loop_idx in range(active_loops):
            prev_x = x
            if truncate_first_loop and loop_idx == 0 and active_loops > 1:
                with torch.no_grad():
                    x = self._run_one_loop(x.detach(), x0.detach(), rope, loop_idx)
            else:
                x = self._run_one_loop(x, x0, rope, loop_idx, decode_cache)

            if self.loop_transition is not None and loop_idx < active_loops - 1:
                x, h_loop = self.loop_transition(x, x0, h_loop, x - prev_x)

        x = self.norm_f(x)

        if full_logits and targets is None:
            return self._project_logits(x), None
        if targets is not None:
            logits = self._project_logits(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if self.training and self.mtp_proj is not None and targets.size(1) > 1:
                h_mtp = self.mtp_norm(x[:, :-1, :] + F.silu(self.mtp_proj(x[:, :-1, :])))
                logits_mtp = self._project_logits(h_mtp)
                loss_mtp = F.cross_entropy(logits_mtp.reshape(-1, logits_mtp.size(-1)), targets[:, 1:].reshape(-1))
                loss = loss + self.cfg.mtp_weight * loss_mtp
            return logits, loss

        logits = self._project_logits(x[:, [-1], :])
        return logits, None

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 80, temperature: float = 0.8, top_k: int = 40) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)
        return idx

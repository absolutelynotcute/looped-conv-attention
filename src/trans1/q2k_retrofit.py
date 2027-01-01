"""Surgical zero-init `q2k_half_lowfreq_post` retrofit for HF Attention modules (LFM3 & Qwen3).

Implements `black`'s Discovery Lab Win A (`q2k_half_lowfreq_post`) directly inside
HuggingFace `Lfm3Attention` and `Qwen3Attention` layers right after `q_norm`/`k_norm`
and before `apply_rotary_pos_emb`:

  K_t[:H/2, low-freq] <- RMSNorm(K_t + alpha_h * Q_{t-1})

Properties:
  - Exact identity at step 0 when `init_alpha = 0.0`
  - Works seamlessly with GQA (group-means Q to n_kv_head), BF16, gradient checkpointing,
    and incremental `DynamicCache` decoding (separate `prev_q` per cache object, so
    Procrustes Pass 1 and Pass 2 caches never collide!).
"""
from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def _apply_q2k_half_lowfreq_post(
    attn: nn.Module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cache: Any | None,
) -> torch.Tensor:
    B, n_q, T, head_dim = query_states.shape
    n_kv = key_states.shape[1]
    nh = attn.n_q2k_heads
    if nh <= 0:
        return key_states

    # Group-mean Q to match n_kv_head for GQA
    if n_q != n_kv:
        q_kv = query_states.view(B, n_kv, n_q // n_kv, T, head_dim).mean(dim=2)
    else:
        q_kv = query_states
    q_sub = q_kv[:, :nh, :, :]

    # Incremental KV-cache support (keyed on cache object so Pass 1 and Pass 2 stay isolated)
    prev_q = None
    if cache is not None:
        store = getattr(cache, "_q2k_prev_q", None)
        if store is None:
            store = {}
            cache._q2k_prev_q = store
        prev_q = store.get(attn.layer_idx)

    if prev_q is not None and prev_q.shape[0] == B:
        q_prev = prev_q if T == 1 else torch.cat((prev_q, q_sub[:, :, :-1, :]), dim=2)
    else:
        q_prev = F.pad(q_sub[:, :, :-1, :], (0, 0, 1, 0))

    if cache is not None:
        cache._q2k_prev_q[attn.layer_idx] = q_sub[:, :, -1:, :].detach()

    # Low-frequency RoPE half of head_dim (higher index = lower RoPE frequency)
    a = attn.q2k_alpha.to(key_states.dtype)
    if not torch.is_grad_enabled() and float(a.abs().max().item()) == 0.0:
        return key_states

    d = head_dim // 2
    lo = d // 2
    k = key_states.clone()
    k[:, :nh, :, lo:d] = k[:, :nh, :, lo:d] + a * q_prev[:, :, :, lo:d]
    k[:, :nh, :, d + lo :] = k[:, :nh, :, d + lo :] + a * q_prev[:, :, :, d + lo :]
    eps = getattr(attn.k_norm, "eps", 1e-6)
    # Post-QK-Norm ONLY on the modified heads to preserve exact identity when alpha == 0
    k[:, :nh, :, :] = F.rms_norm(k[:, :nh, :, :], (head_dim,), eps=eps)
    return k


def retrofit_q2k_lfm3(model: nn.Module, init_alpha: float = 0.0) -> list[nn.Parameter]:
    """Attach `q2k_half_lowfreq_post` to all attention layers of an Lfm3ForCausalLM."""
    from transformers.models.lfm3.modeling_lfm3 import apply_rotary_pos_emb, eager_attention_forward

    params: list[nn.Parameter] = []
    for layer in model.model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "q_proj"):
            continue
        n_kv = attn.config.num_key_value_heads
        nh = n_kv // 2
        device = attn.q_proj.weight.device
        attn.n_q2k_heads = nh
        attn.q2k_alpha = nn.Parameter(torch.full((1, nh, 1, 1), float(init_alpha), device=device, dtype=torch.float32))
        params.append(attn.q2k_alpha)

        def _lfm3_q2k_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            cache=None,
            past_key_values=None,
            **kwargs,
        ):
            if cache is None and past_key_values is not None:
                cache = past_key_values
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            key_states = _apply_q2k_half_lowfreq_post(self, query_states, key_states, cache)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            if self.g_proj is not None:
                attn_output = attn_output * torch.sigmoid(self.g_proj(hidden_states)).unsqueeze(-1)
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        attn.forward = types.MethodType(_lfm3_q2k_forward, attn)
    return params


def retrofit_q2k_qwen3(model: nn.Module, init_alpha: float = 0.0) -> list[nn.Parameter]:
    """Attach `q2k_half_lowfreq_post` to all attention layers of a Qwen3ForCausalLM."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

    params: list[nn.Parameter] = []
    for layer in model.model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "q_proj"):
            continue
        n_kv = attn.config.num_key_value_heads
        nh = n_kv // 2
        device = attn.q_proj.weight.device
        attn.n_q2k_heads = nh
        attn.q2k_alpha = nn.Parameter(torch.full((1, nh, 1, 1), float(init_alpha), device=device, dtype=torch.float32))
        params.append(attn.q2k_alpha)

        def _qwen3_q2k_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            cache=None,
            past_key_values=None,
            **kwargs,
        ):
            if cache is None and past_key_values is not None:
                cache = past_key_values
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            key_states = _apply_q2k_half_lowfreq_post(self, query_states, key_states, cache)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        attn.forward = types.MethodType(_qwen3_q2k_forward, attn)
    return params

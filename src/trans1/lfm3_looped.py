"""Zero-init mid-block weight-shared recurrence retrofit for pretrained LiquidAI/LFM3-1.7B-Base.

Wraps LFM3's symmetric 8-layer middle tri-hybrid core (layers 8..15: 2x [sliding, conv, full_attn, conv])
in a second weight-shared pass gated by a zero-initialized residual:

    h2 = h1 + tanh(loop_gate) * (Core(loop_norm(h1) + loop_emb) - h1)

At initialization (`loop_gate = 0`), the model is 100% bit-for-bit identical to pretrained
LFM3-1.7B-Base (preserving all 22T tokens of pretraining with zero shock). During fine-tuning /
RLVR, `loop_gate` opens smoothly to provide 32 executed layers at zero extra backbone weight memory,
with a dedicated Pass-2 `DynamicCache` for exact incremental KV + conv decoding.
"""

from __future__ import annotations

import types
import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import BaseModelOutputWithPast


def retrofit_lfm3_loop(
    causal_lm: nn.Module,
    start_layer: int = 8,
    end_layer: int = 16,
    init_gate: float = 0.0,
) -> nn.Module:
    """Attach zero-init mid-block recurrence to an `Lfm3ForCausalLM` in-place."""
    core = causal_lm.model
    device = next(core.parameters()).device
    dtype = next(core.parameters()).dtype
    d = core.config.hidden_size

    core.loop_start = start_layer
    core.loop_end = end_layer
    core.loop_gate = nn.Parameter(torch.full((1,), float(init_gate), device=device, dtype=torch.float32))
    core.loop_emb = nn.Parameter(torch.zeros((1, 1, d), device=device, dtype=dtype))
    core.loop_norm = nn.RMSNorm(d, eps=core.config.norm_eps).to(device=device, dtype=dtype)

    def _looped_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        # Maintain an independent DynamicCache for Pass 2 so Pass 1 & Pass 2 never collide
        loop2_cache = None
        if cache is not None:
            loop2_cache = getattr(cache, "_loop2_cache", None)
            if loop2_cache is None:
                loop2_cache = DynamicCache(config=self.config)
                cache._loop2_cache = loop2_cache

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            mask_creation_functions = {
                "full_attention": lambda: create_causal_mask(**mask_kwargs),
                "sliding_attention": lambda: create_sliding_window_causal_mask(**mask_kwargs),
                "conv": lambda: create_recurrent_attention_mask(**mask_kwargs),
            }
            causal_mask_mapping = {lt: mask_creation_functions[lt]() for lt in set(self.config.layer_types)}

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids=position_ids, layer_type=layer_type)
            for layer_type in self.rotary_emb.layer_types
        }

        layers = self.layers[: self.config.num_hidden_layers]

        # Prelude: layers 0 .. loop_start - 1
        for i in range(0, self.loop_start):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[lt],
                position_embeddings=position_embeddings.get(lt),
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        # Pass 1 of Middle Core: layers loop_start .. loop_end - 1
        for i in range(self.loop_start, self.loop_end):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[lt],
                position_embeddings=position_embeddings.get(lt),
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        # Pass 2 of Middle Core (weight-shared, zero-init gated residual)
        h1 = hidden_states
        h2 = self.loop_norm(h1) + self.loop_emb.to(h1.dtype)
        for i in range(self.loop_start, self.loop_end):
            lt = self.config.layer_types[i]
            h2 = layers[i](
                h2,
                attention_mask=causal_mask_mapping[lt],
                position_embeddings=position_embeddings.get(lt),
                position_ids=position_ids,
                cache=loop2_cache,
                **kwargs,
            )
        gate = torch.tanh(self.loop_gate).to(h1.dtype)
        hidden_states = h1 + gate * (h2 - h1)

        # Coda: layers loop_end .. num_hidden_layers - 1
        for i in range(self.loop_end, len(layers)):
            lt = self.config.layer_types[i]
            hidden_states = layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[lt],
                position_embeddings=position_embeddings.get(lt),
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        hidden_states = self.embedding_norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    core.forward = types.MethodType(_looped_forward, core)
    return causal_lm


def save_lfm3_checkpoint(causal_lm: nn.Module, out_dir: str, meta: dict | None = None) -> None:
    """Save weights + optional loop adapter metadata cleanly."""
    import json
    from pathlib import Path

    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    causal_lm.save_pretrained(p)
    core = causal_lm.model
    if hasattr(core, "loop_gate"):
        torch.save(
            {
                "loop_start": core.loop_start,
                "loop_end": core.loop_end,
                "loop_gate": core.loop_gate.detach().cpu(),
                "loop_emb": core.loop_emb.detach().cpu(),
                "loop_norm": core.loop_norm.state_dict(),
            },
            p / "loop_adapter.pt",
        )
    if meta:
        (p / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_lfm3_checkpoint(model_or_dir: str, device: str = "cuda", dtype=torch.bfloat16) -> nn.Module:
    """Load either base HF LFM3 or a fine-tuned / looped-core checkpoint."""
    from pathlib import Path
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(model_or_dir, dtype=dtype).to(device)
    adapter_path = Path(model_or_dir) / "loop_adapter.pt"
    if adapter_path.exists():
        ad = torch.load(adapter_path, map_location="cpu", weights_only=True)
        retrofit_lfm3_loop(m, start_layer=ad["loop_start"], end_layer=ad["loop_end"], init_gate=0.0)
        with torch.no_grad():
            m.model.loop_gate.copy_(ad["loop_gate"].to(device=device, dtype=torch.float32))
            m.model.loop_emb.copy_(ad["loop_emb"].to(device=device, dtype=dtype))
            m.model.loop_norm.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in ad["loop_norm"].items()})
    return m

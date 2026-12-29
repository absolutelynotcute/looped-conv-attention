from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 50304  # GPT-2 50257 padded to multiple of 64 for Tensor Cores
    seq_len: int = 1024
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    d_model: int = 576
    mlp_ratio: float = 4.0  # 4.0 for ReLU² (2 GEMMs, faster), ~8/3 for SwiGLU (3 GEMMs)
    mixer: str = "attention"  # Swappable in Phase 2: "attention", "gated_deltanet", "mamba2", "hybrid_3_1", etc.
    mlp_type: str = "relu2"  # "relu2" (modded-nanogpt/nanochat SOTA) or "swiglu"
    qk_norm: bool = True
    rope_theta: float = 10000.0
    tie_embeddings: bool = False  # Untied + zero-init lm_head (modded-nanogpt / nanochat)
    logit_softcap: float = 15.0  # 0.0 to disable; caps logits via softcap * tanh(logits / softcap)
    use_x0_skip: bool = True  # Learnable per-layer residual + x0 embedding skip scaling
    use_unet_skips: bool = True  # Encoder->decoder U-Net skip connections across middle
    use_value_residual: bool = True  # ResFormer v0 value-residual mixing across attention layers
    n_loops: int = 1  # Recurrent-depth looping (>1 loops the block stack with learned loop embeddings)
    mixer_spec: str = ""  # Optional JSON program spec for EvolvedMixer (Angle B)
    parallel_block: bool = False  # PaLM/GPT-J style parallel mixer + MLP (faster!)
    mtp_weight: float = 0.0  # DeepSeek-V3 style Multi-Token Prediction (t+2) aux loss weight
    norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"
        return self.d_model // self.n_head

    @property
    def mlp_hidden(self) -> int:
        raw = int(self.d_model * self.mlp_ratio)
        return ((raw + 63) // 64) * 64


MODEL_PRESETS: dict[str, dict] = {
    # ~45M params (untied): ultra-fast debugging & ablations (~15-30 min on 3090)
    "micro": dict(n_layer=8, n_head=6, n_kv_head=6, d_model=384, seq_len=1024),
    # ~106M params (untied, ~48M non-emb): sweet spot for fast 3090 experiments
    "tiny": dict(n_layer=12, n_head=6, n_kv_head=6, d_model=576, seq_len=1024),
    # ~162M params (untied, ~85M non-emb): GPT-2 small backbone width (d=768, L=12)
    "small": dict(n_layer=12, n_head=12, n_kv_head=12, d_model=768, seq_len=1024),
    # ~350M-400M params: mid-scale H100 / 24GB-single-GPU validation
    "medium": dict(n_layer=24, n_head=16, n_kv_head=16, d_model=1024, seq_len=2048),
    # ~311M physical / ~493M effective at 12x2 looped (IDEAS.txt 0.5B proposal for RTX 3090)
    "0.5b": dict(n_layer=12, n_head=10, n_kv_head=10, d_model=1280, seq_len=4096),
    # ~681M physical / ~1.24B effective at 16x2 looped (Lua 5.5 specialist 32k BPE; fits 3090 24GB train & 3060 8GB BF16)
    "lualoop-1.2b": dict(n_layer=16, n_head=14, n_kv_head=14, d_model=1792, seq_len=4096, vocab_size=32768),
    # ~1B params (e.g. 24x1 unlooped or 12x2 looped on H100 cluster)
    "1b": dict(n_layer=24, n_head=16, n_kv_head=16, d_model=1792, seq_len=4096),
}


def get_model_config(preset: str, **overrides) -> ModelConfig:
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(MODEL_PRESETS)}")
    params = {**MODEL_PRESETS[preset], **overrides}
    return ModelConfig(**params)


@dataclass
class TrainConfig:
    data_dir: str = "data/climbmix"
    out_dir: str = "runs/sota_attn"
    preset: str = "tiny"
    mixer: str = "attention"
    seq_len: int = 1024

    # Batching (effective batch = micro_batch_size * grad_accum * seq_len tokens)
    # Default: 16 * 4 * 1024 = 65,536 tokens/step
    micro_batch_size: int = 16
    grad_accum_steps: int = 4

    # Training length
    max_steps: int = 4000  # 4000 * 65536 ~= 262M tokens

    # Optimizer: Muon (2D hidden weights) + AdamW (embeddings, head, 1D/scalar params)
    muon_lr: float = 0.025
    muon_momentum_start: float = 0.85
    muon_momentum_end: float = 0.95
    muon_momentum_warmup: int = 300
    emb_lr: float = 0.01  # Higher LR for token embeddings (nanochat / modded-nanogpt)
    head_lr: float = 0.004  # Moderate LR for untied lm_head & scalars
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    # WSD (Warmup - Stable - Decay) schedule
    warmup_steps: int = 100
    decay_steps: int = 600
    min_lr_ratio: float = 0.05

    # System / Speed
    compile: bool = True
    seed: int = 42

    # Eval / Logging / Checkpointing
    log_interval: int = 20
    eval_interval: int = 250
    eval_steps: int = 20
    save_interval: int = 1000
    sample_prompt: str = "The key difference between a transformer and a state space model is"

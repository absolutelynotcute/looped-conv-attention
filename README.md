# `looped-conv-attention`

**Two theses, tested on a single RTX 3090 (and $11/hr spot 8×A100s):**
1. **Stack the best late-2026 pretraining research** (Muon, 3:1 Hybrid Conv-Attention, QK-Norm, RoPE, `ReLU²`, logit soft-capping, WSD, DAPO RLVR) into one clean, pure-PyTorch codebase.
2. **Find even more compute & quality wins by experimenting aggressively — and hitting every surprise with a ruthless control.**

*(Full chronological experiment log lives in [REPORT.md](REPORT.md).)*

---

## 1. Baseline Stack Adopted from Research

Every model in `trans1` starts from a modern, zero-bloat backbone (`src/trans1/model.py`, `src/trans1/mixers.py`, `src/trans1/optim.py`):

- **3:1 Hybrid Conv-Attention (`hybrid_conv_3_1`):** 3 causal `GatedConv` layers per 1 full `CausalSelfAttention` layer (75% smaller KV-cache than a dense Transformer).
- **Architecture:** Pre-RMSNorm, RoPE, QK-Norm, ResFormer `v0` value skips, `x0` + U-Net residual skips, untied zero-init `lm_head`, `tanh` logit soft-capping, `ReLU²` MLP.
- **Optimizer & Schedule:** **Muon** (Newton-Schulz orthogonalized updates on 2D hidden weights) + fused **AdamW** (embeddings, head, 1D/scalars) + **WSD** (Warmup–Stable–Decay).
- **Post-Training:** Assistant-masked 4096-ctx Chat/Tool SFT (`scripts/sft.py`) + **bubblewrap-sandboxed DAPO RLVR** (`scripts/rlvr_dapo.py`, `src/trans1/rlvr_verifier.py` across Python, Rust, C, Lua).

---

## 2. What We Found by Experimenting (Verified Gains)

### Win 1 — Looped `hybrid_conv_3_1` (`6×2` / `12×2`) + Confound Control
Weight-tying a `hybrid_conv_3_1` backbone across 2 passes (`x = x + loop_emb[k]`) cuts backbone parameters by **50%** and KV-cache by **83%** (vs. a dense Transformer) while triggering a sharp jump in zero-shot associative recall (MQAR) and long-range Needle-in-a-Haystack.

To rule out the attention-placement confound (`6×2` executes `CCCACCCCCACC`, Attention at layers 4 & 10, vs. `12×1`'s `CCCACCCACCCA`), we ran **Control 1**: an untied 12-layer model (`hybrid_conv_4_10`) with the **exact same `CCCACCCCCACC` layout**, seed, optimizer, and 500M ClimbMix budget (`results/control1_cccacccccacc.json`):

| Model (`tiny`, 500M ClimbMix, identical eval) | Layout | Tied? | Backbone | `val_loss` | **MQAR-16** | **MQAR-32** | **Needle-64** | **Needle-256** | **Needle-512** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12×1` Hybrid | `CCCACCCACCCA` | No | 36.9M | 3.2170 | 32.8% | 28.1% | 19.5% | 7.8% | 2.3% |
| **Control 1 (Untied)** | **`CCCACCCCCACC`** | **No** | **36.5M** | **3.2129** | 31.6% | 23.0% | 17.2% | 5.5% | **0.0%** |
| **`6×2` Looped Hybrid** | **`CCCACCCCCACC`** | **Yes** | **18.3M** | 3.2820 | **47.3%** | **42.6%** | **28.1%** | **18.8%** | **14.1%** |

**Gain:** Untied `CCCACCCCCACC` gets **`0.0%` Needle-512**; weight-looping the exact same layout delivers **+19.6 pts MQAR-32**, **3.4× Needle-256**, and **14.1% Needle-512** with **half the backbone parameters**. *(In our full 2×2 ablation in `results/ablation_2x2.json`, looping pure Attention hurt MQAR-32 by -10.5 pts and scored 0.0% Needle-512, confirming the synergy is specific to Conv+Attention hybrids.)*

---

### Win 2 — Pass-1 Gradient Truncation (`--loop-schedule trunc100_late`)
Running pass 1 under `torch.no_grad()` (while keeping the `x0` embedding skip differentiable into pass 2) for the first **75%** of training, then unfreezing full 2-pass gradients for the final **25%** cooldown, saves both backward FLOPs and activation VRAM **without breaking loop specialization**.

Controlled 7-way pilot on **Stack-Edu FIM** (`Python`/`Rust`/`C`, 50% PSM FIM, `small 6×2`, `seq_len=1024`, RTX 3090, `results/adaptive_depth_pilot.json`):

| Run | GPU Time | Tokens | **2-Pass Val** | **2-Pass FIM** | **MQAR-32** | **1-Pass Val** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Full `6×2`** *(baseline)* | 25.8m | 100.0M | 1.1464 | 1.1463 | 4.7% | 1.9171 |
| B: Mixed 62.5% 1-pass *(OmegaLoop-style)* | 20.6m | 100.0M | 1.2199 | 1.2216 | 3.1% | **1.2217** |
| C: Late 60/40 *(1-pass → 2-pass)* | 20.8m | 100.0M | 1.2084 | 1.2076 | 3.1% | 1.2449 |
| D: Trunc50 pass-1 *(50% pass-1 `no_grad`)* | 23.0m | 100.0M | 1.1642 | 1.1691 | 3.1% | 1.9286 |
| E: Combined schedule *(100→75→25→0% 1p)* | 20.8m | 100.0M | 1.2176 | 1.2244 | 3.1% | 1.2243 |
| F: Trunc100→Full *(75% `trunc1` → 25% full)* | **21.4m** | 100.0M | 1.1615 | 1.1671 | 5.5% | 1.3939 |
| **F*: Trunc100→Full (Equal Time)** | **25.8m** | **120.4M** | **1.1382** | **1.1369** | **7.0%** | 1.3768 |

**Gain:**
- At **equal GPU time (25.8 min)**, `trunc100_late` processes **+20.4% more tokens** and **strictly beats Full `6×2`** on Code Val Loss (`-0.0082`), FIM Middle-Span Loss (`-0.0094`), and MQAR-32 (`7.0%` vs `4.7%`).
- Scaled to **`0.5B 12×2` (`d=1280`, 4096 ctx, 311M phys / 493M eff)** on a single RTX 3090 (`mb=2, accum=8`): `trunc1` boosts throughput **+38.4%** (`18,258 → 25,273 tok/s`) and cuts peak VRAM by **4.36 GiB** (`16.42 → 12.06 GiB`).

---

### Win 3 — Evolved Spectral-Muon + Scaling to `0.5B 12×2` (4096 ctx)
Evolutionary search over optimizer scaling and block ratios selected **Spectral-Muon** (`scale_mode="spectral"`, `muon_lr=0.045`, `mom=0.90`, `ReLU² × 3.0`, `logit_softcap=30`):

- **Single RTX 3090 (`small 12×1` HybridConv, 1.05B ClimbMix):** Hit **`val_loss = 3.0417`** (`ppl = 20.95`, beating 2019 GPT-2 Small's `~3.28`) in **4h 40m** (~$0.40 electricity).
- **8×A100 Spot (`p4d.24xlarge`, `0.5B 12×2`, 4096 ctx, 1.0B tokens):** 75% Stack-Edu FIM (`Python`/`Rust`/`C`) + 25% ClimbMix replay, full 2-pass, **50.1 min** at **332,951 tok/s** (~$11.50 spot) → **`val_loss = 0.7010` (`ppl = 2.02`)** (`results/0.5b_looped12x2_p4d_1b_summary.json`).

---

## 3. What Didn't Work (Honest Negative Results)

- **Direct 1-pass supervision (`B`, `C`, `E` above):** Supervising `lm_head` directly on pass-1 states pulls pass 1 into logit space, collapsing loop-2's refinement gain from `-0.77` down to `-0.002` and costing `+0.062` to `+0.074` 2-pass `val_loss`.
- **Shallow random optimizer / cross-loop transition mutations:** 144 random optimizer mutants and parameter-free inter-loop transitions did not beat Spectral-Muon + vanilla `x0`/U-Net skips beyond ±0.002 noise.

---

## 4. Quickstart

```bash
uv venv --python 3.12 --python-preference only-managed && uv sync --python-preference only-managed

# 1. Stream Stack-Edu FIM (Python/Rust/C) + ClimbMix shards
.venv/bin/python scripts/stream_stack_edu_fim.py --languages Python Rust C --tokens 200000000 --fim-rate 0.5
.venv/bin/python scripts/prepare_data.py --dataset climbmix --tokens 200000000

# 2. Pretrain 0.5B 12x2 (4096 ctx) on 1x RTX 3090 with trunc100_late (or torchrun --nproc_per_node=8 on 8xA100)
.venv/bin/python scripts/train.py \
  --data-dir data/stack_edu_fim --replay-data-dir data/climbmix --replay-ratio 0.25 \
  --preset 0.5b --mixer hybrid_conv_3_1 --n-layer 12 --n-loops 2 --seq-len 4096 \
  --mlp-type relu2 --mlp-ratio 3.0 --logit-softcap 30.0 --scale-mode spectral \
  --micro-batch-size 2 --grad-accum-steps 8 --loop-schedule trunc100_late

# 3. Assistant-masked SFT -> Sandboxed DAPO RLVR (Python/Rust/C/Lua via bwrap)
.venv/bin/python scripts/sft.py --ckpt runs/0.5b/best.pt --out-dir runs/0.5b_sft
.venv/bin/python scripts/prepare_rlvr_tasks.py --out-dir data/rlvr_tasks
.venv/bin/python scripts/rlvr_dapo.py --init-from runs/0.5b_sft/best.pt --tasks data/rlvr_tasks/rlvr_train.jsonl
```

For AWS Trainium (`trn1`/`trn2`) PyTorch/XLA training with async S3 backups and spot-interruption handling, see `scripts/train_trn2.py` and `scripts/run_trn2.sh`.

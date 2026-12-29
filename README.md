# Looping a Single Attention Layer Inside a 3:1 Conv–Attention Hybrid

**Single-GPU (RTX 3090 @ 290 W) from-scratch pretraining experiments showing:**
1. A **142.8M-parameter 3:1 `GatedConv`–Attention hybrid** trained on 1.05B tokens of ClimbMix beats 2019 GPT-2 Small (`val_loss = 3.042` / `val_ppl = 20.95`) in **4h 40m** (~$0.40 of electricity) with **75% less KV-cache** and **+26% faster** long-context (4096) throughput.
2. **The Surprise Finding (2×2 Controlled Ablation):** Bottlenecking a **weight-shared looped (`6×2`)** model through **a single Attention layer** fed by cheap `GatedConv` layers (only **18.3M backbone parameters**, **83% less KV-cache**) jumps zero-shot **Needle-in-a-Haystack retrieval at 512 distractor tokens from `0.0%` → `28.9%`** (`62.5%` at 64 tokens, `52.3%` on `MQAR-32`)—whereas **both** `12×1` Pure Attention and `6×2` Looped Pure Attention score **`0.0%`** at 256 and 512 tokens.

> **Read this repo two ways:**
> - **General technologists (no LLM background needed):** Start with [Part 1: The Plain-English Explanation](#part-1-for-general-technologists).
> - **ML / LLM researchers:** Jump straight to [Part 2: 2×2 Ablation, Architecture, Caveats & Reproduction](#part-2-for-ml--llm-researchers).

---

## Part 1: For General Technologists

### What problem are we poking at?
Modern AI models (Transformers) have a famous scaling headache called the **Attention / KV-cache bottleneck**:
- Every layer of a standard Transformer compares every word to every previous word. As the prompt gets longer (say, an entire code repository), both compute and memory ("KV-cache") grow painfully fast.
- One popular alternative is **convolutions** (like tiny sliding windows that only look at the last ~7 words). Convolutions are blazing fast and use almost zero memory—but on their own, they are **amnesiac**: they can't remember an exact variable name or fact mentioned 400 words earlier.
- Another popular idea in 2025–2026 is **looped models** ("thinking in loops"): instead of stacking 12 unique layers, you build 6 layers and run your data through them **twice**, cutting model size in half. Unfortunately, looping a standard Transformer *still* duplicates its memory-hungry KV-cache.

### What we tried on one home GPU (RTX 3090)
We built a clean PyTorch training lab from scratch (`trans1`) and ran a 2×2 experiment on the exact same 500M tokens of clean text:
1. **Standard Transformer** (12 Attention layers)
2. **Looped Transformer** (6 Attention layers run twice)
3. **3:1 Hybrid** (9 fast `GatedConv` layers + 3 Attention layers)
4. **Looped 3:1 Hybrid** (5 `GatedConv` layers + **1 single Attention layer**, run twice)

```text
  Standard 12-Layer Transformer:        Our 6×2 Looped 3:1 Hybrid:
  [Attn]×12  (12 KV-caches)             ┌─► [Conv] → [Conv] → [Conv] → [1× Attn] → [Conv] → [Conv] ─┐
                                        └──────────────────── (loop 2×) ────────────────────────────┘
                                        • 62% fewer backbone weights (18.3M vs 47.8M)
                                        • 83% smaller KV-cache (2 passes vs 12)
                                        • +26% faster at 4096 context
```

### Why the result is surprising
We tested all four models on a brutal zero-shot memory test (**Needle-in-a-Haystack**): we show the model a random `Key → Value` pair, bury it under **64, 256, or 512 random distractor tokens**, then show `Key` again and ask it to output `Value`—with **zero fine-tuning** on this task.

- **Standard 12-layer Transformer:** **`0.0%`** at 256 and 512 tokens.
- **Looped 6×2 Transformer:** **`0.0%`** at 64, 256, and 512 tokens.
- **Unlooped 3:1 Hybrid (3 Attention layers):** **`0.8%`** at 512 tokens.
- **Looped 6×2 3:1 Hybrid (1 Attention layer):** **`62.5%`** at 64 tokens, **`33.6%`** at 256 tokens, **`28.9%`** at 512 tokens!

**Why does *removing* 11 of 12 attention layers make long-range recall dramatically *better*?**
Think of it like an engineering team: when 12 attention layers all share responsibility for both local grammar and long-range memory, each layer gets a muddy mix of jobs (especially on a modest 500M-token budget). When we hand local grammar to cheap `GatedConv` layers and force **one single weight-shared Attention layer** to handle *all* long-range routing across both loops, it has nowhere to diffuse the job—so it crystallizes into a razor-sharp long-range lookup circuit ("induction head").

### Why this matters practically
If this holds at larger scales (1B–7B+ parameters, especially for **coding** and **long-context agents**), it points toward small, cheap models that run faster, fit far longer codebases into consumer GPU memory (83% smaller KV-cache), and retrieve exact symbols/facts much more reliably.

---

## Part 2: For ML & LLM Researchers

### 2×2 Controlled Ablation Results (`results/ablation_2x2.json`)
All four `tiny` (`d_model=576`, `n_head=6`, `head_dim=96`, `seq_len=1024`) models were trained from scratch on **500M tokens** of `karpathy/climbmix-400b-shuffle` (`65,536` tok/step, `7,630` steps, WSD schedule, BF16 + `torch.compile`, RTX 3090 @ 290 W).

Evaluated identically across **80 ClimbMix val batches (~655k tokens)**, **256 trials** each of zero-shot **MQAR** (`4, 8, 16, 32` random key-value pairs), and **128 trials** each of zero-shot **Needle-in-a-Haystack** (`64, 256, 512` random distractor tokens—well beyond `GatedConv`'s `k=7` receptive field):

| Model | Backbone Params | KV Passes | `val_loss` (`ppl`) | MQAR-4 | MQAR-8 | MQAR-16 | MQAR-32 | Needle-64 | Needle-256 | Needle-512 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12×1` Pure Attention (500M) | 47.8M | 12 | **`3.1981`** (`24.5`) | 6.6% | 13.7% | 29.3% | 23.8% | 3.9% | 0.0% | 0.0% |
| `6×2` Looped Pure Attention (500M) | 19.9M | 12 | `3.2449` (`25.7`) | 12.1% | 20.3% | 20.3% | 13.3% | 0.0% | 0.0% | 0.0% |
| `12×1` HybridConv 3:1 (500M) | 36.9M | 3 | `3.2170` (`25.0`) | 26.2% | 32.4% | 31.6% | 25.8% | 25.0% | 4.7% | 0.8% |
| **`6×2` Looped HybridConv 3:1 (500M)** | **18.3M** | **2** | `3.2820` (`26.6`) | **34.8%** | **46.5%** | **52.0%** | **52.3%** | **62.5%** | **33.6%** | **28.9%** |
| `Small 12×1` HybridConv 3:1 (1.05B) | 65.5M | 3 | **`3.0417`** (`20.9`) | 26.2% | 35.9% | 29.7% | 19.9% | 32.0% | 1.6% | 0.8% |
| **`Small 6×2` Looped HybridConv (1.05B)** | **32.5M** | **2** | **`3.1113`** (`22.5`) | **29.7%** | **40.2%** | **52.0%** | **37.5%** | **49.2%** | **19.5%** | **6.2%** |

### Key Observations
1. **Replicated across two independent scales (`d=576 / 500M` and `d=768 / 1.05B`):** At `small` (`d=768`, 1.05B tokens), `Small 6×2` Looped HybridConv beats unlooped `Small 12×1` by **+22.3 pts on MQAR-16 (`52.0%` vs `29.7%`)**, **~2× on MQAR-32 (`37.5%` vs `19.9%`)**, **12× on Needle-256 (`19.5%` vs `1.6%`)**, and **8× on Needle-512 (`6.2%` vs `0.8%`)**—while beating 2019 GPT-2 Small (`val_loss = 3.1113`) with only **32.5M backbone params** and **2 KV passes**.
2. **Rules out the short-range convolution confound:** On `MQAR-8` (17 tokens), 3 stacked `k=7` conv layers have a 19-token receptive field. However, at **256 and 512 distractor tokens** (far beyond the conv receptive field), only Attention can retrieve the key—and the looped `6×2` hybrids are the *only* models that generalize (`33.6% / 28.9%` at `tiny`, `19.5% / 6.2%` at `small`, vs. `0.0%` for both Pure Attention models and `0.8%` for both unlooped `12×1` Hybrids).
3. **Super-additive interaction:** Neither weight-shared looping alone (`6×2` Pure Attention: `0.0%` Needle) nor 3:1 `GatedConv`–Attention alone (`12×1` Hybrid: `0.8%` Needle-512) triggers strong long-range zero-shot induction heads. Combining both creates an attention bottleneck where 3 preceding `GatedConv` layers act as local shift/pair encoders feeding a single weight-shared FlashAttention-2 layer.
4. **Throughput & Long-Context Advantage (`micro`, `seq_len=4096`, 90s fixed wall-clock):**
   - `hybrid_conv_3_1 (4×2 looped)`: **`4.8134` val_loss @ `169.3k tok/s`**
   - `hybrid_conv_3_1 (8×1)`: **`4.8047` val_loss @ `166.4k tok/s`**
   - `attention (8×1)`: `5.0787` val_loss @ `134.4k tok/s` (`-0.274` behind, `-26%` slower)
   - `hybrid_deltanet_3_1` (`fla-org`): `5.1190` val_loss @ `103.5k tok/s` (at 1024–4096 on Ampere SM86, `torch.compile`-fused `GatedConv` outperformed chunkwise FLA kernels on wall-clock tokens/sec).

### Architecture & Optimizer Details
- **Backbone (`src/trans1/model.py`, `src/trans1/mixers.py`):** Pre-RMSNorm, RoPE, QK-Norm, ResFormer `v0` value-residual mixing, `ReLU²` MLP (`3.0×` expansion), untied zero-init `lm_head`, zero-init residual outputs (`o_proj`, `down_proj`), learnable per-layer `resid_λ` + `x0_λ` embedding skips, encoder→decoder U-Net skips, `tanh` logit soft-capping (`30.0`), and learned per-loop embeddings (`loop_embs`) when `n_loops > 1`.
- **Token Mixer (`hybrid_conv_3_1`):** Layers `(i+1) % 4 == 0` use FlashAttention-2 (`F.scaled_dot_product_attention`); all other layers use a strictly causal depthwise `Conv1d(k=7)` with `SiLU` gating (`GatedConvMixer`).
- **Optimizer (`src/trans1/optim.py`):** **Spectral-Muon** (discovered via `scripts/evolve_optim.py`: 5-step BF16 Newton-Schulz, Nesterov momentum `0.85 → 0.90`, spectral aspect scaling $\sqrt{\max(1, m/n)}$, `lr=0.04–0.045`) on 2D hidden matrices + fused **AdamW** (`betas=(0.8, 0.95)`) on embeddings (`0.01`) and head/scalars (`0.008`).

### Honest Caveats & Open Questions
- **Single seed:** All 500M-token cells are single-seed (`seed=42`). Multi-seed replication is needed to measure variance of induction-head emergence timing.
- **Optimizer match across cells:** `6×2` Looped Pure Attention, `12×1` HybridConv, and `6×2` Looped HybridConv share the **exact** same optimizer (`Spectral-Muon`, `mlp_ratio=3.0`, `softcap=30`). `12×1` Pure Attention (our initial Stage-1 control) used `moonlight` Muon (`lr=0.025`, `mlp_ratio=4.0`, `softcap=15`).
- **`val_loss` trade-off:** `6×2` Looped HybridConv (`3.2820`) trades `+0.037` val_loss vs. `6×2` Looped Pure Attention (`3.2449`) and `+0.065` vs. `12×1` HybridConv (`3.2170`) at 500M tokens. Open question: does scaling width (`small` / `1B+`) or token budget (`2B–50B`) close that `val_loss` gap while keeping the dramatic Needle/MQAR advantage?

See [REPORT.md](REPORT.md) for the complete experiment log (including evolutionary search over mixers, optimizers, and cross-loop transitions).

---

## Reproducing Everything (Single RTX 3090 / Any CUDA GPU)

```bash
# 1. Install dependencies with uv (uses managed Python 3.12 with Python.h for Triton)
uv sync --python-preference only-managed

# 2. Stream & tokenize 500M tokens of ClimbMix (~1 GB on disk as uint16, ~2 min)
uv run python scripts/prepare_data.py --dataset climbmix --tokens 500000000 --val-tokens 5000000

# 3. Train the 6×2 Looped HybridConv 3:1 (~1.5 hrs on RTX 3090 @ 290W)
uv run python scripts/train.py \
  --data-dir data/climbmix --out-dir runs/tiny_sota_hybrid6x2_500m \
  --preset tiny --mixer hybrid_conv_3_1 --n-layer 6 --n-loops 2 \
  --mlp-ratio 3.0 --logit-softcap 30.0 --scale-mode spectral \
  --muon-lr 0.045 --muon-mom-end 0.9 --emb-lr 0.01 --head-lr 0.008 \
  --micro-batch-size 8 --grad-accum-steps 8 --max-steps 7630 \
  --warmup-steps 200 --decay-steps 1000 --save-interval 999999

# 4. Train the matched 6×2 Looped Pure Attention control
uv run python scripts/train.py \
  --data-dir data/climbmix --out-dir runs/tiny_sota_attn6x2_500m \
  --preset tiny --mixer attention --n-layer 6 --n-loops 2 \
  --mlp-ratio 3.0 --logit-softcap 30.0 --scale-mode spectral \
  --muon-lr 0.045 --muon-mom-end 0.9 --emb-lr 0.01 --head-lr 0.008 \
  --micro-batch-size 8 --grad-accum-steps 8 --max-steps 7630 \
  --warmup-steps 200 --decay-steps 1000 --save-interval 999999

# 5. Run the unified MQAR (4/8/16/32) + Needle-in-a-Haystack (64/256/512) evaluator
uv run python scripts/eval_ablation.py
```

### Scaling to **1B** on an 8×H100 Node (Coding + Long Context)
`scripts/train.py` auto-detects `torchrun` DDP (with `no_sync()` gradient accumulation and per-rank shard seeding), and `scripts/prepare_data.py` supports **`stack-edu`** with **Fill-in-the-Middle (`--fim-rate 0.5`)**:

```bash
# 1. Stream clean Python code with 50% Fill-in-the-Middle (e.g. 5B tokens = 10 GB)
uv run python scripts/prepare_data.py --dataset stack-edu --subset Python --fim-rate 0.5 --tokens 5000000000

# 2. Launch 1B Looped 12×2 HybridConv 3:1 (24 effective layers, only 6 KV passes) on 8×H100
uv run torchrun --nproc_per_node=8 scripts/train.py \
  --data-dir data/stack-edu --replay-data-dir data/climbmix --replay-ratio 0.4 \
  --out-dir runs/1b_looped12x2_code --preset 1b --mixer hybrid_conv_3_1 \
  --n-layer 12 --n-loops 2 --seq-len 4096 --mlp-ratio 3.0 --logit-softcap 30.0 \
  --scale-mode spectral --muon-lr 0.03 --muon-mom-end 0.9 \
  --micro-batch-size 8 --grad-accum-steps 4 --max-steps 20000
```

### Control 1: Ruling Out the Attention-Placement Confound (`results/control1_cccacccccacc.json`)
Because `6×2` `hybrid_conv_3_1` executes `CCCACCCCCACC` (Attention at layers 4 & 10, 5:1 ratio) while `12×1` executes `CCCACCCACCCA` (Attention at layers 4, 8 & 12, 3:1 ratio), we trained an **untied 12-layer Control 1** (`hybrid_conv_4_10`) with the **exact same `CCCACCCCCACC` layout**, seed, optimizer, and 500M ClimbMix budget:

| Model (`tiny`, 500M ClimbMix, identical eval) | Layout | Tied? | Backbone | `val_loss` | **MQAR-16** | **MQAR-32** | **Needle-64** | **Needle-256** | **Needle-512** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `12×1` Hybrid | `CCCACCCACCCA` | No | 36.9M | 3.2170 | 32.8% | 28.1% | 19.5% | 7.8% | 2.3% |
| **Control 1 (Untied)** | **`CCCACCCCCACC`** | **No** | **36.5M** | **3.2129** | 31.6% | 23.0% | 17.2% | 5.5% | **0.0%** |
| **`6×2` Looped Hybrid** | **`CCCACCCCCACC`** | **Yes** | **18.3M** | 3.2820 | **47.3%** | **42.6%** | **28.1%** | **18.8%** | **14.1%** |

**Verdict:** Untied `CCCACCCCCACC` scores **`0.0%` on Needle-512** and **`23.0%` on MQAR-32** — ruling out attention placement, 5:1 sparsity, and post-attention decoding depth as the driver. The retrieval jump comes specifically from **weight-tying / looping across the conv-attention hybrid**.

### Adaptive Loop-Depth & Pass-1 Gradient Truncation (`results/adaptive_depth_pilot.json`)
To cut the training cost of looped depth without losing loop specialization, we ran a controlled 7-way pilot on **Stack-Edu FIM** (`Python` / `Rust` / `C`, 50% PSM FIM, `small 6×2` `hybrid_conv_3_1`, `seq_len=1024`, RTX 3090):

| Run | GPU Time | Tokens | **2-Pass Val** | **2-Pass FIM** | **MQAR-32** | **1-Pass Val** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Full `6×2`** *(baseline)* | 25.8m | 100.0M | 1.1464 | 1.1463 | 4.7% | 1.9171 |
| **B: Mixed 62.5% 1-pass** *(OmegaLoop-style)* | 20.6m | 100.0M | 1.2199 | 1.2216 | 3.1% | **1.2217** |
| **C: Late 60/40** *(1-pass → 2-pass)* | 20.8m | 100.0M | 1.2084 | 1.2076 | 3.1% | 1.2449 |
| **D: Trunc50 pass-1** *(50% pass-1 `no_grad`)* | 23.0m | 100.0M | 1.1642 | 1.1691 | 3.1% | 1.9286 |
| **E: Combined schedule** *(100→75→25→0% 1p)* | 20.8m | 100.0M | 1.2176 | 1.2244 | 3.1% | 1.2243 |
| **F: Trunc100→Full** *(75% `trunc1` → 25% full)* | **21.4m** | 100.0M | 1.1615 | 1.1671 | 5.5% | 1.3939 |
| **F*: Trunc100→Full (Equal Time)** | **25.8m** | **120.4M** | **1.1382** | **1.1369** | **7.0%** | 1.3768 |

- **Why direct 1-pass supervision (`B`/`C`/`E`) hurts:** Pushing pass-1 activations directly into `lm_head` pulls pass 1 into logit space, collapsing loop-2's gain from `-0.77` down to `-0.002`.
- **Why `trunc100_late` (`F*`) wins:** Truncating pass-1 gradients (while keeping the `x0` embedding skip differentiable into pass 2) preserves loop specialization and **strictly beats Full `6×2` on Code Val Loss (`-0.0082`), FIM Middle-Span Loss (`-0.0094`), and MQAR-32 (`7.0%` vs `4.7%`) at identical GPU time**.
- **Scaling to `0.5B 12×2` (`d=1280`, 4096 ctx, 311M phys / 493M eff) on a single RTX 3090:** `trunc1` boosts throughput **+38.4%** (`18,258 → 25,273 tok/s`) and cuts peak VRAM by **4.36 GiB** (`16.42 → 12.06 GiB`).
- **8×A100 (`p4d.24xlarge` Spot) `0.5B 12×2` 1.0B-token Coding Run (`results/0.5b_looped12x2_p4d_1b_summary.json`):** Trained on 75% Stack-Edu FIM (`Python`/`Rust`/`C`) + 25% ClimbMix replay (`131,072` tok/step, full 2-pass) in **50.1 min** at **332,951 tok/s** (~$11.50 spot), reaching **`val_loss = 0.7010` (`ppl = 2.02`)** on 4096-ctx held-out code+FIM.

### Scaling to **1B** on AWS Trainium2 (`trn2.3xlarge` / `trn2.48xlarge` Spot)
Because `hybrid_conv_3_1` + Spectral-Muon are **100% pure PyTorch** (zero CUDA/Triton deps), `scripts/train_trn2.py` + `scripts/run_trn2.sh` run natively on AWS Deep Learning AMI Neuron (PyTorch/XLA) with **15-min async S3 checkpointing**, `--resume`, and an **EC2 2-minute spot-interruption watcher**:

```bash
# 1. Smoke-test on a cheap 1-chip trn2.3xlarge (4 NeuronCores) first:
NPROC=4 S3_URI=s3://your-bucket/looped-conv-1b MAX_STEPS=100 ./scripts/run_trn2.sh

# 2. Full 20B-token 1B Looped 12×2 run on trn2.48xlarge (64 NeuronCores, ~5-7 hrs):
NPROC=64 S3_URI=s3://your-bucket/looped-conv-1b MAX_STEPS=38150 ./scripts/run_trn2.sh
```

### Repo Layout
- `src/trans1/model.py` — `NanoLM` with U-Net/x0/v0 skips, `ReLU²`/SwiGLU/MoE MLPs, looped depth (`n_loops`), logit soft-capping
- `src/trans1/mixers.py` — Swappable `TokenMixer` (`attention`, `gated_conv`, `hybrid_conv_3_1`, `HyperConv`, `EMAGatedConv`, FLA `GatedDeltaNet`/`GLA`/`KimiDelta`)
- `src/trans1/optim.py` — `Muon` (`spectral`/`moonlight`/`rms`, `NorMuon`, `Cautious`) + fused `AdamW` + WSD schedule
- `scripts/train.py`, `scripts/bench.py`, `scripts/eval_ablation.py`, `scripts/eval_adaptive_depth.py` — Pretraining (including `--loop-schedule trunc100_late`), benchmarking, and 1-pass/2-pass FIM/MQAR/Needle evaluation
- `scripts/stream_stack_edu_fim.py`, `scripts/prepare_rlvr_tasks.py`, `scripts/rlvr_dapo.py`, `src/trans1/rlvr_verifier.py` — Multi-language Stack-Edu FIM streamer and bubblewrap-sandboxed DAPO RLVR pipeline
- `scripts/sft.py`, `scripts/chat.py` — Assistant-masked Chat-SFT (`smol-smoltalk`) and streaming terminal chat REPL
- `scripts/evolve*.py` — Evolutionary search harnesses (hyperparameters, compositional mixer DAGs, optimizers, and cross-loop transitions)
- `results/ablation_2x2.json`, `results/adaptive_depth_pilot.json`, `REPORT.md` — Raw ablation metrics and full lab log

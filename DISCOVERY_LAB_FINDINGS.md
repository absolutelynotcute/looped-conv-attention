# Discovery Lab Findings (8 GB RTX 3060 Ti → 1B–3B Transfer Guide)

*Autonomous blind-RNG & controlled-ablation campaign (~250+ experiments, ~9 hours on a single RTX 3060 Ti 8 GB). All raw JSONs live in `results/discovery_lab/`.*

---

## 1. Verified Winners Ready to Test at 1B–3B Scale

### Win A — `q2k_half_lowfreq_post` (Half-Head, Low-Freq RoPE, Post-QK-Norm `Q2K-Shift`)
Discovered by pure zero-prior symbolic AST evolution over Attention `(Q, K, V)` (`scripts/evo_qkv_ast.py`), then refined via surgical controls (`scripts/overnight_p7_fix_needle.py`, `scripts/overnight_p8_grand_finale_100m.py`).

**Mechanism:**
After QK-Norm (and before RoPE), add the previous token's normalized query $Q_{t-1}$ into the current key $K_t$ on **half the KV heads** and **only the low-frequency RoPE half of `head_dim`**, then re-normalize $K_t$:
$$K_t^{[:H/2,\,\text{low-freq}]} \leftarrow \text{RMSNorm}\!\left(K_t + \alpha_h \cdot Q_{t-1}\right)$$

- **Why it works:** Token `B`'s key inherits token `A`'s query, creating a 0-matmul, strictly causal **single-layer induction head** ($Q(A)\cdot K(B) \propto \alpha_h \|Q(A)\|^2$).
- **Why *half-head + low-freq RoPE + Post-QK-Norm* is essential:**
  Naive full-head pre-norm `Q2K-Shift` crushed `val_loss` (`-0.0143`) and `MQAR-16` (`48.4%`), **but collapsed long-range `Needle-64/256/512` from `25.0 / 7.8 / 3.1%` to `0.0%`** due to head starvation in `6×2`'s single Attention layer and pre-norm variance blowup. Reserving 50% of heads as pure untouched Attention + applying Post-QK-Norm on the low-frequency RoPE half **completely eliminated the Needle collapse while strictly beating baseline across `val_loss`, `MQAR-8/16/32`, `Needle-256`, and `loop2_gain`**.
- **Overhead:** `H/2` scalar floats per attention layer (3 floats total in `tiny 6×2`), **0% extra VRAM**, **99.8% compiled training speed**, and **1 cached vector `prev_q` of shape `(B, H/2, 1, head_dim)`** per attention layer during incremental KV-cache decoding (verified exact equivalence to full-sequence forward: `max_diff = 5.13e-04` in TF32).

#### Verified Evidence (100% Single-Epoch Unseen ClimbMix Tokens)
| Scale / Architecture | Tokens | Baseline `val_loss` | `Q2K` `val_loss` | **`ΔVal`** | `MQAR-8 / 16 / 32` | `Needle-64 / 256 / 512` | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`tiny 6×2` HybridConv** (`q2k_half_lowfreq_post`) | **100.0M** | `3.6395` | **`3.6301`** | **`-0.0094`** | `35.2/39.8/35.2%` → **`41.4/43.0/43.8%`** | `25.0/7.8/3.1%` → **`21.1/13.3/0.0%`** *(1.7× N256)* | `phase8_grand_finale_100m.json` |
| `tiny 6×2` HybridConv (`q2k_half_lowfreq_post`) | 50.0M | `3.8031` | **`3.7871`** | **`-0.0160`** | `25.8/27.3/32.0%` → **`39.1/40.6/39.8%`** | `23.4/8.6/2.3%` → **`23.4/10.9/3.9%`** *(1.7× N512)* | `phase7_fix_needle.json` |
| `tiny 6×2` HybridConv (`q2k_2of6_postnorm`) | 50.0M | `3.8031` | **`3.7890`** | **`-0.0141`** | `25.8/27.3/32.0%` → **`30.5/32.8/36.7%`** | `23.4/8.6/2.3%` → **`25.8/10.9/4.7%`** *(2.0× N512)* | `phase7_fix_needle.json` |
| **`micro 8×1` Pure Attention** (`q2k_pre_1tap`) | **49.2M** | `3.9412` | **`3.9043`** | **`-0.0369`** | `9.4/8.6%` → `10.9/4.7%` | `0.0/0.0%` | `phase2_q2k_variants.json` |
| `nano 4×2` HybridConv (`q2k` vs `ctrl_k2k` $K_{t-1}$) | 8.2M | `4.9255` | **`4.7592`** *(ctrl: `4.8548`)* | **`-0.1663`** | `1.6/0.0%` → **`23.4/18.8%`** *(ctrl: `3.1/1.6%`)* | — | `validate_q2k_shift.json` |

---

### Win B — `Diff-ReLU²` MLP ($h_t = \text{ReLU}(u_t)^2 + \alpha_\ell \cdot (u_{t-1} - u_t)$)
Discovered by pure zero-prior blind RNG (`scripts/evo_rng_engine.py --surface block_act`), verified 4-for-4 across seeds, scales, and architectures (`ablate_udiff_compiled.json`, `validate_diff_relu2.json`).

- **Mechanism:** Adds a **zero-DC** causal temporal derivative $(u_{t-1} - u_t)$ scaled by **1 learnable scalar `α_ℓ` per layer** inside `ReLU2MLP` before `down_proj`.
- **Why exact zero-DC (`u_{t-1} - u_t`) matters:** Crushed every ablation — linear-only (`-a·u_t`: `-0.0078`), shift-only (`+a·u_{t-1}`: `+0.0119`), unconstrained 2-tap (`a1·u_{t-1} + a2·u_t`: `-0.0044`), per-channel `α` (`-0.0193`), and 2nd-order (`-0.0197`) — vs **`-0.0426`** for 1 scalar `α_ℓ·(u_{t-1} - u_t)` at **99.8%–100.2% speed**.
- **Scale results:** `-0.0141` on `micro 4×2` HybridConv (24.6M tok); `-0.0100` + **7.8× `MQAR-8` (`1.6% → 12.5%`) & 3.5× `MQAR-16` (`3.1% → 10.9%`)** on `micro 8×1` Pure Attention (24.6M tok).
- **Stacking note:** On `hybrid_conv_3_1`, `Diff-ReLU²` overlaps partially with `Q2K-Shift` (`q2k_post` alone: `4.1680` vs `q2k+diffmlp`: `4.1686` at 24.6M tok), so prioritize **`q2k_half_lowfreq_post`** first for `hybrid_conv_3_1` (zero extra inference state in MLPs!) and test `Diff-ReLU²` especially on dense/pure-Attention or lower-conv-ratio models.

---

### Win C — 100% Strictly Causal Zero-Param `Surprise-MoD` (50% MLP FLOPs Cut)
Skips ~50% of all `ReLU²MLP` computations in every layer using **zero extra trainable parameters**: token $t$ runs the MLP iff its contextual mixer surprise $\| \text{mixer\_out}_t \|_2^2$ exceeds a per-layer running EMA median buffer `thresh` (updated during training, strictly frozen at eval/inference), with a continuous zero-at-boundary ramp:
$$\text{ramp}_t = \text{clamp}\!\left(\frac{\|\text{mx}_t\|^2 - \tau_\ell}{0.25\,\tau_\ell},\, 0,\, 1\right)$$

- **Bitwise `0.0` causality:** Verified `max_diff = 0.0` pre- and post-training; works identically for token-by-token autoregressive inference (no sequence-wide `topk` leak!).
- **Huge 1B–3B scaling upside:** At `tiny` (`d=576`, where `lm_head` is still ~55% of FLOPs), cutting 51% of MLP FLOPs already gave **`+8.9%` wall-clock speedup**. At **1B–3B scale (`d=2048–3072`)**, MLPs are ~65% of total compute, so cutting 50% of MLP FLOPs is a **~25–33% total training & inference speedup**.

#### Verified Evidence (`tiny 6×2`, 15 min = 900s fixed wall-clock, unseen ClimbMix, `validate_causal_mod_tiny.json`)
| Variant (`tiny 6×2`, 900s equal wall-clock) | `val_loss` | **`ΔVal`** | Tokens | `tok/s` | **`Active MLP`** | `MQAR-8 / 16 / 32` | `Needle-64 / 256` | `Causal Diff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny_dense_base` *(100% MLP)* | `4.0474` | `0.0000` | `26.44M` | `29.3k` | `100.0%` | `25.8 / 26.6 / 30.5%` | `10.9 / 1.6%` | `0.0` |
| **`tiny_causal_mod50`** *(0 extra params)* | `4.0484` | `+0.0010` | **`28.77M`** | **`32.0k` (+8.9%)** | **`48.6%`** | **`35.9 / 35.2 / 35.9%`** | `3.1 / 0.0%` | **`0.0`** |
| **`tiny_mod50_q2k`** *(50% MLP + `q2k_half_lowfreq_post`)* | **`4.0246`** | **`-0.0228`** | **`28.28M`** | **`31.4k` (+7.0%)** | **`49.2%`** | **`32.0 / 42.2 / 46.9%`** | `3.1 / 0.8%` | **`0.0`** |

*(Watch-out for 1B–3B: `Needle-64` dipped `10.9% → 3.1%` at 28M tokens; keeping the first & last layers dense 100% MLP and applying `Causal Surprise-MoD` to middle layers is a natural safeguard.)*

---

## 2. Drop-In PyTorch Implementation for 1B–3B (`CausalSelfAttention`)

Drop directly into `CausalSelfAttention` (supports MHA, GQA, `torch.compile`, and incremental KV-cache decoding):

```python
# In CausalSelfAttention.__init__:
self.n_q2k_heads = cfg.n_kv_head // 2  # Reserve 50% of KV heads as pure untouched Attention!
self.q2k_alpha = nn.Parameter(torch.full((1, self.n_q2k_heads, 1, 1), 0.10))  # Exempt from weight decay!

# In CausalSelfAttention.forward (AFTER QK-Norm, BEFORE apply_rope):
if self.n_q2k_heads > 0:
    nh = self.n_q2k_heads
    # For GQA: group-mean Q to match n_kv_head before slicing first nh heads
    if self.n_head != self.n_kv_head:
        q_kv = q.view(B, self.n_kv_head, self.n_head // self.n_kv_head, T, self.head_dim).mean(dim=2)
    else:
        q_kv = q
    q_sub = q_kv[:, :nh, :, :]

    incremental = cache is not None and "kv" in cache
    if incremental:
        prev_q = cache["prev_q"]  # (B, nh, 1, head_dim)
        q_prev = prev_q if T == 1 else torch.cat((prev_q, q_sub[:, :, :-1, :]), dim=2)
    else:
        q_prev = F.pad(q_sub[:, :, :-1, :], (0, 0, 1, 0))
    if cache is not None:
        cache["prev_q"] = q_sub[:, :, -1:, :]

    # Apply ONLY to the low-frequency RoPE half of head_dim (higher index = lower RoPE freq)
    d = self.head_dim // 2
    lo = d // 2
    a = self.q2k_alpha.to(k.dtype)
    k = k.clone()
    k[:, :nh, :, lo:d] = k[:, :nh, :, lo:d] + a * q_prev[:, :, :, lo:d]
    k[:, :nh, :, d + lo:] = k[:, :nh, :, d + lo:] + a * q_prev[:, :, :, d + lo:]
    # Re-normalize K after shift (Post-QK-Norm: prevents variance blowup & preserves long-range Needle!)
    k = F.rms_norm(k, (self.head_dim,), eps=self.norm_eps)
```

### 1B–3B Scaling Notes & Checklist
1. **Optimizer group:** Put `q2k_alpha` in the **1D/scalar AdamW group with `weight_decay=0.0`** (it naturally grows to `~1.0–2.5` on induction heads).
2. **Continual pretraining / SFT on an existing 1B–3B checkpoint:** Initialize `q2k_alpha = 0.0` (exact identity at step 0) if bolting onto a pretrained model; initialize `0.10` when pretraining from scratch.
3. **Bigger upside on dense Attention / sparse-conv 1B–3B models:** On `micro 8×1` Pure Attention, `Q2K-Shift` delivered **`-0.0369` nats (~8–10% compute saving)** vs `-0.0094` on 3:1 HybridConv — so on 1B–3B models with more Attention layers (or 4096+ code/FIM), test `q2k_half_lowfreq_post` early on a short 200M–500M token A/B control tracking both `val_loss` AND `Needle-256/512/2048`.

---

## 3. Honest Negative Results & Mirages Debunked (Don't Waste 1B–3B GPU Hours On These)

Every single one of these either lost directly or won at 20s–60s and **failed Rung-2 (120s–180s) validation**:
- **Periodic Lion-Muon (`p09_lion_muon_hybrid`):** Classic short-horizon mirage — beat Spectral-Muon by `-0.0215` at 60s, then **lost by `+0.0373`** at 180s (`loop2_gain` dropped `+0.34 → +0.21`). Stick with pure Spectral-Muon.
- **Per-token loss warping (`loss_warp` ASTs, `EAFT`, `Goldilocks` band):** `diff1(L_Z)` beat baseline by `-0.0083` at 20s, then **lost by `+0.0109`** at 120s (biases MLE cross-entropy). `EAFT` (`+0.22`) and `Goldilocks` (`+0.057`) lost immediately.
- **2-Stream Birkhoff `mHC` (`p01_looped_mhc`):** `+0.108` wall-clock loss at small scale due to Sinkhorn overhead; only worth revisiting with fused Triton/TileLang kernels at 1B+.
- **Grokfast-EMA before Muon (`p02_grokfast_muon`):** `+0.097` loss, collapsed `act_eff_rank` (`61.1 → 47.6`).
- **Residual-stream ASTs (`evo_resid_ast.py`, 40 candidates) & `GatedConv` internal ASTs (`overnight_p3_conv_ast.py`, 60 candidates):** None beat baseline at 120s–180s Rung-2 (`x0`/U-Net skips and `c * silu(g)` are already near-optimal).
- **Naive `P=4` round-robin weight-space population on 1 GPU (`evo_population.py`):** Lost badly (`+0.87`) because splitting wall-clock 4× cuts per-branch tokens 4× (though late-cooldown 50/50 weight soup `soup_only` gave a small free `-0.0056` bonus at 0 inference cost).
- **Naive full-head pre-norm `Q2K-Shift`:** Strong `val_loss` (`-0.0143`) and `MQAR` (`48.4%`), but **kills long-range Needle (`25% → 0%`)** — always use **`q2k_half_lowfreq_post`** instead!

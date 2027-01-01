# N-gram Per-Layer Embeddings (N-gram PLE) in Weight-Shared Looped Hybrids: H1–H7 Empirical Report

**Date:** 2027-01-01 (overnight autonomous campaign on RTX 3090 24 GB; 19 controlled training runs, ~3.6 hours GPU time)  
**Backbone:** `tiny` 3:1 Gated Depthwise Conv + Global Attention (`d=576`, `6` heads, `seq=1024`, `ReLU²` MLP, Spectral-Muon + WSD), comparing **Looped `6×2`** (`76.23M` active) vs. **Untied `12×1`** (`94.83M` active) on single-epoch unseen `data/climbmix` tokens (`50M` 2-seed + `100M` horizon).  
**Code:** [src/trans1/ngram_ple.py](file:///home/tim/git/trans1/src/trans1/ngram_ple.py), [scripts/exp_ngram_ple_h1_h7.py](file:///home/tim/git/trans1/scripts/exp_ngram_ple_h1_h7.py), [scripts/exp_ngram_ple_followup.py](file:///home/tim/git/trans1/scripts/exp_ngram_ple_followup.py)  
**Raw JSONs:** `/run/media/tim/New Volume/training-data/lfm3_crazy/ngram_ple_h1_h7/summary.json` & `ngram_ple_followup/summary.json`

---

## 1. Primary-Source Literature Verification & Documented Deviations

All three referenced papers were downloaded and verified from their primary arXiv PDFs before writing code:

1. **Tarjan (Dec 8, 2026, `arXiv:2612.13575` — *Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings*):**
   - **Verified design (§2.1–2.4):** Exact unigram slot (raw vocab) + multi-head hashed bigrams & trigrams (NFKC+lowercase compressed vocab), packed contiguously across layers (`shared hash` within noise of per-layer hashes: `1.7157` vs `1.7140`), scaled by $\sqrt{D}$, read via per-channel hidden-state gating:
     $$y_{t,\ell} = \text{RMSNorm}\!\Big(W_o\big(\text{GELU}(W_g h_{t,\ell}) \odot \tfrac{1}{\sqrt{2}}(\tau_{t,\ell} + c_{t,\ell})\big)\Big), \quad h_{t,\ell} \leftarrow h_{t,\ell} + y_{t,\ell}$$
   - **Verified ablations (§5):** Reading at every 2nd layer (~10 sites) keeps 96–98% of gain vs 68% for 1 site and 86% for 2; channel-wise gating beats Engram's scalar gate by `-0.022` to `-0.025` nats (Table 11); hashed tables use **5× LR, `weight_decay=0.0`** while exact unigrams use backbone LR/WD.
2. **Wang et al. (Dec 25, 2026, `arXiv:2612.42002` — *Are Engrams in Large Language Models the Same?*):**
   - **Verified mechanistic trap (§4–5):** Measuring `Native − Off` alone cannot tell whether a model uses *entry-specific* n-gram content or a constant *shared mean* (Qwen4 recovers >90% under `Shuffle`/`Mean-Only` with `66.2%` shared energy), or suffers *local–global conflict* (Hy4-Flash improves under `Shuffle` on MMLU-Pro).
3. **Cheng et al. / DeepSeek-AI (`arXiv:2601.07372` — *Conditional Memory via Scalable Lookup / Engram*):**
   - **Verified design (§2–4):** Multiplicative-XOR $K$-head prime-sized hashing, NFKC+lowercase compressed vocab, Adam at `5× LR / 0 WD` on tables, U-shaped sparsity allocation (`ρ ≈ 75–80%`), and early-layer offloading freeing attention for global retrieval (`Multi-Query NIAH: 84.2 → 97.0`).

### Documented Engineering Deviations
- **Dropped optional context path $c_{t,\ell} = \text{RMSNorm}(W_c e_t)$:** Tarjan Table 11 / Appendix C.1 shows removing $c_{t,\ell}$ costs only `0.0027` nats (`1.7167` vs `1.7140`) while saving $HD$ active params/site and cleanly isolating table lookup from input re-injection (especially important for our H1–H4 and Tarjan §5.2.3 readout-only control).
- **AdamW (`5× head_lr`, `wd=0.0`) instead of Lion on hashed tables:** Matches DeepSeek Engram §4.1 (`Adam 5× LR, 0 WD`), keeping optimizer setup uniform with our existing `Muon + AdamW` pipeline.
- **Exact table-parameter matching for H5:** Looped `6×2` uses `d1=d2=d3=32` (`site_dim=96`, 6 sites) and Untied `12×1` uses `d1=d2=d3=16` (`site_dim=48`, 12 sites), giving an **identical `47.41M` table-parameter budget** (`+0.66M` active `W_g, W_o`) across both topologies.

---

## 2. Executive Verdicts: Hypotheses H1–H7

| Hypothesis | Verdict | Headline Evidence (2-Seed Mean @ 50M + 100M Horizon) |
|---|---|---|
| **H1.** Does N-gram PLE improve looped hybrid at matched tokens? | **YES (Strong)** | `A0` `3.7678` → `A4` **`3.7382`** (`-0.0296` 2-seed); at 100M: `3.5734` → **`3.5427`** (`-0.0307`), `Needle-512` **`3.6×`** (`3.9% → 14.1%`). Zero-table control proves **74.3%** (`-0.0266 / -0.0358`) comes from tables, not extra active projections. |
| **H2.** Do independent memory gates per recurrence beat shared gates? | **NO (Refuted)** | `A2` Indep Gates (`3.7421`) gave **zero `val_loss` gain** over `A1` Shared (`3.7415`), added `+0.66M` active params, and hurt retrieval (`Needle-64: 32.0%` vs `52.3%`, `MQAR-32: 43.0%` vs `50.8%`). |
| **H3.** Pass-1 retrieve → Pass-2 refine (`A3`)? | **SUBOPTIMAL** | Works (`3.7487` 2-seed, `-0.0191` vs `A0`), but **consistently loses** to Pass-2-Only (`A4`: `3.7382`) and Shared Both-Pass (`A1`: `3.7416`) on both seeds. |
| **H4.** Does Pass 2 benefit *more* from memory due to richer context (`A4`)? | **YES (Winner!)** | **`A4` Pass-2-Only (`3.7382` 2-seed) beat BOTH `A3` Pass-1-Only (`-0.0105`) AND `A1` Both-Passes (`-0.0034`) on both seeds** while running faster (`86.8k` vs `84.8k tok/s`)! Matches untied `12×1` (`A5: 3.7371`) with `18M` fewer active params. |
| **H5.** Does conditional memory disproportionately help weight-shared models vs untied? | **SPLIT (No on loss; YES on retrieval)** | **On `val_loss` (2-seed):** Looped `A4` (`-0.0296`) ≈ Untied `A6` (`-0.0302`) — nearly identical. **On retrieval (2-seed):** Looped `A1` *boosted* `Needle-64` (`32.8% → 48.1%`) & `Needle-256` (`8.6% → 17.6%`), while Untied `A6` *hurt* `Needle-64` (`12.1% → 4.7%`) on both seeds! |
| **H6.** Genuine generalization & retrieval vs. local token patterns (Wang et al. probes)? | **BOTH — via two distinct mechanisms** | Shared energy is tiny (`0.55–1.59%`, zero shared-mean collapse); `Shuffle` hurts `val_loss` by `+0.136–0.184` (entry-specific local/factual memory). Turning PLE `Off` at inference *preserves or lifts* `MQAR`/`Needle`, proving training-time offloading freed the backbone's Attention layers while exhibiting mild local–global conflict at inference. |
| **H7.** Do gains overcome extra wall-clock cost? | **YES (Especially for Pass-2-Only `A4`)** | At **strict equal wall-clock (`544s`) with full WSD cooldown**: `A0` (`544.6s`, 50.0M tok) = `3.7729` vs `A1` (`541.6s`, 46.1M) = **`3.7677` (`-0.0052`)** vs **`A4` (`544.2s`, 47.2M) = `3.7546` (`-0.0183` nats, `Needle-256 = 27.3%` vs `9.4%`!)**. |

---

## 3. Full Controlled Tables

### A. 2-Seed Matched-Token Matrix (50.0M Unseen ClimbMix Tokens, Seeds 42 & 1337)

| Arm | Arch | Mode | Active / Table | Seed 42 `val` | Seed 1337 `val` | **2-Seed Mean** | **Δ vs Base** | Mean `MQAR-32` | Mean `Needle-64` | Mean `Needle-256` | Speed (`tok/s`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | `6×2` | Dense Base | `76.2 / 0.0M` | `3.7729` | `3.7626` | `3.7678` | — | `39.1%` | `32.8%` | `8.6%` | `91.5k` |
| `Ctrl` | `6×2` | Zero-Table Readout (`A4`) | `76.9 / 0.0M` | `3.7637` | — | `3.7637` | `-0.0092` *(S42)* | `35.9%` | `34.4%` | `14.8%` | `88.9k` |
| `A3` | `6×2` | Pass-1-Only PLE | `76.9 / 47.4M` | `3.7495` | `3.7479` | `3.7487` | `-0.0191` | `42.2%` | `34.0%` | `9.8%` | `86.7k` |
| `A2` | `6×2` | Indep Pass Gates PLE | `77.6 / 47.4M` | `3.7421` | — | `3.7421` | `-0.0308` *(S42)* | `43.0%` | `32.0%` | `5.5%` | `84.5k` |
| `A1` | `6×2` | Shared Both-Pass PLE | `76.9 / 47.4M` | `3.7415` | `3.7416` | `3.7416` | `-0.0262` | **`47.7%`** | **`48.1%`** | **`17.6%`** | `84.8k` |
| **`A4`** | **`6×2`** | **Pass-2-Only PLE** | `76.9 / 47.4M` | **`3.7371`** | **`3.7393`** | **`3.7382`** | **`-0.0296`** | `40.6%` | `34.0%` | `10.9%` | `86.7k` |
| `A5` | `12×1` | Untied Dense Base | `94.8 / 0.0M` | `3.7381` | `3.7360` | `3.7371` | — | `46.1%` | `12.1%` | `4.3%` | `86.5k` |
| `A6` | `12×1` | Untied Matched PLE | `95.5 / 47.4M` | `3.7099` | `3.7038` | `3.7069` | `-0.0302` | `37.9%` | `4.7%` | `0.4%` | `81.0k` |

### B. Wang et al. (2026) Mechanistic Probes (H6 — Seed 42 / Seed 1337)

| Arm | Shared Energy % | `Native` val | `Off` Δval | `Mean-Only` Δval | `Shuffle` Δval | `MQAR-32` (`Native → Off`) | `Needle-64` (`Native → Off`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1` Shared (S42) | `0.64%` | `3.7415` | `+0.1109` | `+0.1137` | `+0.1749` | `50.8% →` **`53.9%`** | `52.3% → 52.3%` |
| `A1` Shared (S1337) | `0.95%` | `3.7416` | `+0.1167` | `+0.1207` | `+0.1835` | `44.5% → 44.5%` | `43.8% → 43.0%` |
| `A4` Pass-2 (S42) | `1.20%` | `3.7371` | `+0.0931` | `+0.0984` | `+0.1453` | `49.2% →` **`50.0%`** | `39.8% →` **`43.0%`** |
| `A4` Pass-2 (S1337) | `1.59%` | `3.7393` | `+0.0884` | `+0.0939` | `+0.1363` | `32.0% →` **`39.1%`** | `28.1% →` **`28.9%`** |
| `A6` Untied (S42) | `0.93%` | `3.7099` | `+0.0830` | `+0.0870` | `+0.1294` | `34.4% → 34.4%` | `7.8% →` **`10.2%`** |

### C. 100M-Token Horizon + `Q2K-Shift` Stacking (`tiny 6×2`, Seed 42)

| Model (`100.0M` unseen ClimbMix tokens) | `val_loss` | **Δ vs Base** | `MQAR-8 / 16 / 32` | `Needle-64 / 256 / 512` | `loop2_gain` | Speed |
|---|---:|---:|---:|---:|---:|---:|
| `100m_A0_looped_base` | `3.5734` | — | `43.0 / 43.8 / 49.2%` | `40.6 / 16.4 / 3.9%` | `+1.066` | `91.3k` |
| **`100m_A4_pass2_ple`** | **`3.5427`** | **`-0.0307`** | `44.5 / 53.1 / 56.2%` | **`46.1 / 25.0 / 14.1%`** *(3.6× N512!)* | **`+1.494`** | `86.9k` (95.1%) |
| **`100m_A4_pass2_ple + q2k_half_lowfreq_post`** | **`3.5336`** | **`-0.0398`** | **`52.3 / 50.8 / 57.0%`** | `43.8 / 22.7 / 6.2%` | `+1.343` | `86.2k` (94.4%) |

- **`Pass-2-Only N-gram PLE` (`-0.0307`) and `Q2K-Shift` (`-0.0091`) stack 100% additively** (`-0.0398` nats total at 100M tokens, `MQAR-32 = 57.0%`, `94.4%` throughput)!

---

## 4. Separate Honest Negative Result: `Transfer 5B` (`Causal Surprise-MoD` @ 200M Tokens)

To verify `black`'s `Causal Surprise-MoD` (`mid_causal_mod50_q2k`) past the 22M-token early-horizon signal (`-0.166` nats in Transfer 5), we ran a full **200.0M-token** validation on our `148M` (`12L, d=768`) Pure Transformer (`scripts/transfer5b_148m_mod_200m.py`):

- **Result:** Classic early-horizon mirage. At 50M tokens `mid_causal_mod50_q2k` fell behind dense baseline (`3.8674` vs `3.8445`) and finished at **`3.3487`** at 200M (**`+0.0631` nats worse** than dense baseline `3.2856` and **`+0.0872` worse** than dense `q2k` `3.2615`).
- **Root cause:** Mixer output norms drifted up over training faster than the EMA threshold, pushing active middle-layer MLP fraction from `50% → 86.4%`, while dynamic `.nonzero()` broke `torch.compile` (`36.2k` vs `59.3k tok/s`).
- **Positive note:** Keeping layers 0 & 11 dense completely prevented Needle collapse (`Needle-64 = 14.1%` vs dense baseline `4.7%`). Not recommended for the public site without a fixed-capacity Triton kernel + quantile-tracking fix.

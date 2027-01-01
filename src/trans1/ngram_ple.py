"""N-gram Per-Layer Embeddings (N-gram PLE) for Looped & Untied Backbones.

Faithfully implements Tarjan (2026, arXiv:2612.13575) with DeepSeek Engram's
multi-head multiplicative-XOR hashing & compressed vocabulary (arXiv:2601.07372),
plus Wang et al. (2026, arXiv:2612.42002) diagnostic probes (Native / Off / Shuffle / Mean-Only).

Key design choices (verified against primary papers):
  - Keys: exact unigram slot (raw token IDs) + K-head multiplicative-XOR hashed
    bigrams and trigrams over NFKC+lowercase compressed token IDs (prime table sizes).
  - Read-out (Tarjan §2.2, without optional W_c e_t context path to isolate table lookup):
      y_{t,l} = RMSNorm(W_o(GELU(W_g h_{t,l}) * (sqrt(D) * tau_{t,l})))
      h_{t,l} <- h_{t,l} + y_{t,l}
  - Recurrence modes for looped models (H1-H4):
      * "shared"     : same tables & same (W_g, W_o) on Pass 1 and Pass 2
      * "loop_gates" : shared tables, INDEPENDENT (W_g^{(p)}, W_o^{(p)}) per pass p
      * "pass1_only" : memory injected on Pass 1 only; Pass 2 refines with no memory
      * "pass2_only" : Pass 1 runs pure backbone; memory injected on Pass 2 only
"""
from __future__ import annotations

import math
import unicodedata
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from trans1.model import NanoLM


def build_compressed_vocab_lut(vocab_size: int = 50304) -> tuple[torch.Tensor, int]:
    """Build deterministic NFKC+lowercase+whitespace-stripped surjective map P: V -> V'."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        n_real = enc.n_vocab
        norm_to_id: dict[str, int] = {}
        lut = []
        for tid in range(vocab_size):
            if tid < n_real:
                try:
                    s = enc.decode([tid])
                    s = unicodedata.normalize("NFKC", s).lower().strip()
                except Exception:
                    s = f"__raw_{tid}__"
            else:
                s = f"__pad_{tid}__"
            if s not in norm_to_id:
                norm_to_id[s] = len(norm_to_id)
            lut.append(norm_to_id[s])
        return torch.tensor(lut, dtype=torch.long), len(norm_to_id)
    except Exception:
        return torch.arange(vocab_size, dtype=torch.long), vocab_size


class NgramPLETables(nn.Module):
    """Shared packed N-gram PLE tables across all sites (Tarjan §2.1 & §2.5)."""

    def __init__(
        self,
        num_sites: int,
        vocab_size: int = 50304,
        d1: int = 32,
        d2: int = 32,
        d3: int = 32,
        n_hashes: int = 2,
        m2: int = 65537,   # prime table size per bigram hash head
        m3: int = 131071,  # prime table size per trigram hash head
    ):
        super().__init__()
        self.num_sites = num_sites
        self.vocab_size = vocab_size
        self.d1, self.d2, self.d3 = d1, d2, d3
        self.n_hashes = n_hashes
        self.m2, self.m3 = m2, m3
        assert d2 % n_hashes == 0 and d3 % n_hashes == 0
        self.d2_h = d2 // n_hashes
        self.d3_h = d3 // n_hashes
        self.site_dim = d1 + d2 + d3

        lut, comp_v = build_compressed_vocab_lut(vocab_size)
        self.register_buffer("comp_lut", lut, persistent=False)
        self.compressed_vocab_size = comp_v

        # Exact unigram table: packed across all sites (vocab_size, num_sites * d1)
        self.uni_table = nn.Embedding(vocab_size, num_sites * d1)
        # Hashed bigram & trigram tables: K heads each, packed across all sites
        self.bi_tables = nn.ModuleList([nn.Embedding(m2, num_sites * self.d2_h) for _ in range(n_hashes)])
        self.tri_tables = nn.ModuleList([nn.Embedding(m3, num_sites * self.d3_h) for _ in range(n_hashes)])

        # Distinct large odd multipliers per hash head (DeepSeek Engram multiplicative-XOR hash)
        self.bi_mults = [(2654435761 + 2 * k * 97531, 2246822519 + 2 * k * 54321) for k in range(n_hashes)]
        self.tri_mults = [(3266489917 + 2 * k * 13579, 668265263 + 2 * k * 24681, 374761393 + 2 * k * 35791) for k in range(n_hashes)]

        # Init from normal std=0.02 matching backbone embeddings (Tarjan §3.3)
        nn.init.normal_(self.uni_table.weight, std=0.02)
        for t in self.bi_tables:
            nn.init.normal_(t.weight, std=0.02)
        for t in self.tri_tables:
            nn.init.normal_(t.weight, std=0.02)

        # Optional diagnostic permutation buffers for Wang et al. Shuffle probe
        self.shuffle_enabled = False
        self._shuffle_perms: dict[str, torch.Tensor] = {}

    def set_shuffle(self, enabled: bool, seed: int = 12345) -> None:
        self.shuffle_enabled = enabled
        if enabled and not self._shuffle_perms:
            g = torch.Generator(device=self.uni_table.weight.device).manual_seed(seed)
            self._shuffle_perms["uni"] = torch.randperm(self.vocab_size, generator=g, device=self.uni_table.weight.device)
            for k in range(self.n_hashes):
                self._shuffle_perms[f"bi_{k}"] = torch.randperm(self.m2, generator=g, device=self.uni_table.weight.device)
                self._shuffle_perms[f"tri_{k}"] = torch.randperm(self.m3, generator=g, device=self.uni_table.weight.device)

    def lookup_all_sites(self, idx: torch.Tensor) -> torch.Tensor:
        """Return packed per-site slices of shape (B, T, num_sites, site_dim), scaled by sqrt(D)."""
        B, T = idx.shape
        # Strictly causal shifted token IDs (0-padded on left)
        x0 = idx
        c0 = self.comp_lut[x0]
        c1 = F.pad(c0[:, :-1], (1, 0), value=0)
        c2 = F.pad(c0[:, :-2], (2, 0), value=0)

        # Unigram lookup
        u_idx = self._shuffle_perms["uni"][x0] if self.shuffle_enabled else x0
        u = self.uni_table(u_idx).view(B, T, self.num_sites, self.d1)

        # Bigram multi-head hash lookup
        bi_parts = []
        for k, tbl in enumerate(self.bi_tables):
            a, b = self.bi_mults[k]
            h = ((c0 * a) ^ (c1 * b)) % self.m2
            if self.shuffle_enabled:
                h = self._shuffle_perms[f"bi_{k}"][h]
            bi_parts.append(tbl(h).view(B, T, self.num_sites, self.d2_h))
        bi = torch.cat(bi_parts, dim=-1)

        # Trigram multi-head hash lookup
        tri_parts = []
        for k, tbl in enumerate(self.tri_tables):
            a, b, c = self.tri_mults[k]
            h = ((c0 * a) ^ (c1 * b) ^ (c2 * c)) % self.m3
            if self.shuffle_enabled:
                h = self._shuffle_perms[f"tri_{k}"][h]
            tri_parts.append(tbl(h).view(B, T, self.num_sites, self.d3_h))
        tri = torch.cat(tri_parts, dim=-1)

        tau = torch.cat([u, bi, tri], dim=-1)
        return tau * math.sqrt(self.site_dim)

    def hashed_params(self) -> list[nn.Parameter]:
        out: list[nn.Parameter] = []
        for t in self.bi_tables:
            out.append(t.weight)
        for t in self.tri_tables:
            out.append(t.weight)
        return out

    def unigram_params(self) -> list[nn.Parameter]:
        return [self.uni_table.weight]


class PLEReadout(nn.Module):
    """Per-site channel-gated read-out (Tarjan §2.2): RMSNorm(W_o(GELU(W_g h) * tau))."""

    def __init__(self, d_model: int, site_dim: int, norm_eps: float = 1e-6):
        super().__init__()
        self.wg = nn.Linear(d_model, site_dim, bias=False)
        self.wo = nn.Linear(site_dim, d_model, bias=False)
        self.norm_eps = norm_eps
        nn.init.normal_(self.wg.weight, std=0.02)
        nn.init.zeros_(self.wo.weight)  # clean identity start

    def forward(self, h: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        gate = F.gelu(self.wg(h))
        y = self.wo(gate * tau.to(h.dtype))
        return F.rms_norm(y, (y.shape[-1],), eps=self.norm_eps)


class NgramPLELM(nn.Module):
    """Wraps NanoLM with per-layer N-gram PLE supporting all H1-H5 modes & Wang et al. probes."""

    def __init__(
        self,
        backbone: NanoLM,
        ple_mode: Literal["none", "shared", "loop_gates", "pass1_only", "pass2_only", "untied"] = "none",
        d1: int = 32,
        d2: int = 32,
        d3: int = 32,
        n_hashes: int = 2,
        m2: int = 65537,
        m3: int = 131071,
    ):
        super().__init__()
        self.backbone = backbone
        self.cfg = backbone.cfg
        self.ple_mode = ple_mode
        self.probe_mode: Literal["native", "off", "shuffle", "mean_only"] = "native"
        self.mean_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._collect_stats = False
        self._stats_sum: dict[tuple[int, int], torch.Tensor] = {}
        self._stats_sq: dict[tuple[int, int], float] = {}
        self._stats_cnt: dict[tuple[int, int], int] = {}

        if ple_mode != "none":
            L = self.cfg.n_layer
            self.tables = NgramPLETables(L, self.cfg.vocab_size, d1=d1, d2=d2, d3=d3, n_hashes=n_hashes, m2=m2, m3=m3)
            n_readout_passes = self.cfg.n_loops if ple_mode == "loop_gates" else 1
            self.readouts = nn.ModuleList([
                nn.ModuleList([PLEReadout(self.cfg.d_model, self.tables.site_dim, self.cfg.norm_eps) for _ in range(L)])
                for _ in range(n_readout_passes)
            ])
        else:
            self.tables = None
            self.readouts = None

    def set_probe(self, mode: Literal["native", "off", "shuffle", "mean_only"], seed: int = 12345) -> None:
        self.probe_mode = mode
        if self.tables is not None:
            self.tables.set_shuffle(mode == "shuffle", seed=seed)

    def _should_inject(self, loop_idx: int) -> bool:
        if self.ple_mode == "none" or self.probe_mode == "off":
            return False
        if self.ple_mode == "pass1_only":
            return loop_idx == 0
        if self.ple_mode == "pass2_only":
            return loop_idx == 1
        return True

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, n_loops_override: int | None = None):
        bb = self.backbone
        B, T = idx.shape
        x = bb.tok_emb(idx)
        x = bb.emb_norm(x)
        x0 = x
        rope = (bb.rope_cos[:T], bb.rope_sin[:T])

        tau_all = None
        if self.tables is not None and self.probe_mode != "off":
            tau_all = self.tables.lookup_all_sites(idx)  # (B, T, L, D)

        n_loops = n_loops_override if n_loops_override is not None else bb.cfg.n_loops
        for loop_idx in range(n_loops):
            if bb.loop_embs is not None:
                x = x + bb.loop_embs[loop_idx].to(x.dtype)
            v0 = None
            skips: list[torch.Tensor] = []
            for i, block in enumerate(bb.blocks):
                if bb.resid_lambdas is not None:
                    x = bb.resid_lambdas[i].to(x.dtype) * x + bb.x0_lambdas[i].to(x.dtype) * x0
                if bb.skip_weights is not None and i >= bb.n_encoder:
                    skip_idx = bb.n_encoder - 1 - (i - bb.n_encoder)
                    if 0 <= skip_idx < len(skips):
                        x = x + bb.skip_weights[i - bb.n_encoder].to(x.dtype) * skips[skip_idx]
                x, v0 = block(x, rope, v0=v0)

                # N-gram PLE residual injection after layer i (Tarjan Fig. 3a)
                if self._should_inject(loop_idx):
                    key = (loop_idx, i)
                    if self.probe_mode == "mean_only" and key in self.mean_cache:
                        y = self.mean_cache[key].to(x.dtype).view(1, 1, -1)
                    else:
                        r_idx = loop_idx if self.ple_mode == "loop_gates" else 0
                        y = self.readouts[r_idx][i](x, tau_all[:, :, i, :])
                        if self._collect_stats:
                            yf = y.detach().float().reshape(-1, y.size(-1))
                            self._stats_sum[key] = self._stats_sum.get(key, torch.zeros(y.size(-1), device=y.device)) + yf.sum(dim=0)
                            self._stats_sq[key] = self._stats_sq.get(key, 0.0) + float(yf.pow(2).sum().item())
                            self._stats_cnt[key] = self._stats_cnt.get(key, 0) + yf.size(0)
                    x = x + y

                if bb.skip_weights is not None and i < bb.n_encoder:
                    skips.append(x)

        x = bb.norm_f(x)
        logits = bb.lm_head(x)
        if bb.cfg.logit_softcap > 0.0:
            logits = bb.cfg.logit_softcap * torch.tanh(logits / bb.cfg.logit_softcap)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def compute_mean_and_shared_energy(self, val_loader, device: torch.device, n_batches: int = 16) -> float:
        """Compute Wang et al. (§5.1) empirical mean mu_l and shared-energy % across all active sites."""
        if self.tables is None:
            return 0.0
        self.eval()
        self.set_probe("native")
        self._collect_stats = True
        self._stats_sum.clear()
        self._stats_sq.clear()
        self._stats_cnt.clear()
        val_loader.reset()
        for _ in range(n_batches):
            x, y = val_loader.next_batch(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                self(x, y)
        self._collect_stats = False

        self.mean_cache.clear()
        energies = []
        for key, s in self._stats_sum.items():
            cnt = max(1, self._stats_cnt[key])
            mu = s / cnt
            self.mean_cache[key] = mu.detach().clone()
            # Shared energy = ||mu||^2 / E[||y||^2] = 1 - E[||y - mu||^2] / E[||y||^2]
            mean_sq = float(mu.pow(2).sum().item())
            tot_sq = self._stats_sq[key] / cnt
            energies.append(100.0 * mean_sq / max(tot_sq, 1e-12))
        return round(sum(energies) / max(1, len(energies)), 2)

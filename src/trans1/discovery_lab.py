"""
Discovery Lab: Code-as-Genotype plugin interface, strict causality gate,
rich mechanistic telemetry, and MAP-Elites / Pareto Quality-Diversity archive.

Designed for 8 GB VRAM rapid lottery-ticket discovery on RTX 3060 Ti.
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import PackedShardLoader, eval_associative_recall
from .model import NanoLM


class ExperimentPlugin:
    """
    Base class for code-as-genotype training/architecture/data experiments.
    Any candidate Python file should define `Plugin(ExperimentPlugin)` (or a subclass).
    All hooks are optional; override only what the experiment mutates.
    """

    name: str = "baseline"
    category: str = "baseline"
    description: str = "Unmodified 4x2 Looped HybridConv + Evolved Spectral-Muon baseline"

    def patch_model(self, model: NanoLM) -> None:
        """Optionally patch/augment model architecture before compilation & optimizer build."""
        return None

    def transform_batch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        step: int,
        progress: float,
        rng: random.Random,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optionally mutate training batches (curriculum, synthetic induction injection, noise)."""
        return x, y

    def compute_loss(
        self,
        model: NanoLM,
        x: torch.Tensor,
        y: torch.Tensor,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        base_loss: torch.Tensor,
        step: int,
        progress: float,
    ) -> torch.Tensor:
        """Optionally replace or augment the training loss. Validation always uses standard CE."""
        return base_loss

    def transform_grads(
        self,
        model: NanoLM,
        step: int,
        progress: float,
    ) -> None:
        """Optionally transform gradients after backward + unscale, before clipping/step."""
        return None

    def post_step(
        self,
        model: NanoLM,
        optimizers: list[torch.optim.Optimizer],
        step: int,
        progress: float,
        train_loss: float,
    ) -> None:
        """Optionally run weight-space / population / shadow-EMA / evolutionary ops after optimizer step."""
        return None

    def on_eval_start(self, model: NanoLM) -> None:
        """Optional hook before final validation (e.g. swap in EMA/merged weights)."""
        return None

    def extra_metrics(self) -> dict[str, Any]:
        """Optional custom scalar telemetry emitted into LAB_RESULT."""
        return {}


def load_plugin(plugin_path: str | Path | None) -> ExperimentPlugin:
    if not plugin_path:
        return ExperimentPlugin()
    path = Path(plugin_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Plugin file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"lab_plugin_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load plugin spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "Plugin"):
        cls = mod.Plugin
        return cls() if isinstance(cls, type) else cls
    for obj in vars(mod).values():
        if isinstance(obj, type) and issubclass(obj, ExperimentPlugin) and obj is not ExperimentPlugin:
            return obj()
    raise ValueError(f"No ExperimentPlugin subclass found in {path}")


@torch.no_grad()
def forward_with_hidden(
    model: NanoLM,
    idx: torch.Tensor,
    n_loops_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Clean forward pass returning (logits, final_hidden_after_norm_f) for custom losses & telemetry.
    Supports any monkey-patched `_run_one_loop` or `loop_transition` on `model`.
    """
    B, T = idx.shape
    x = model.emb_norm(model.tok_emb(idx))
    x0 = x
    h_loop = x
    rope = (model.rope_cos, model.rope_sin)
    active_loops = model.cfg.n_loops if n_loops_override is None else n_loops_override

    for loop_idx in range(active_loops):
        prev_x = x
        x = model._run_one_loop(x, x0, rope, loop_idx)
        if model.loop_transition is not None and loop_idx < active_loops - 1:
            x, h_loop = model.loop_transition(x, x0, h_loop, x - prev_x)

    x = model.norm_f(x)
    logits = model._project_logits(x)
    return logits, x


@torch.no_grad()
def check_strict_causality(model: NanoLM, device: torch.device) -> tuple[bool, float]:
    """
    Anti-cheat gate: verify mutating tokens >= T//2 never alters logits at positions < T//2.
    """
    model.eval()
    T = min(64, model.cfg.seq_len)
    pivot = T // 2
    g = torch.Generator(device=device)
    g.manual_seed(999)
    x1 = torch.randint(10, 1000, (1, T), generator=g, device=device)
    x2 = x1.clone()
    x2[0, pivot:] = (x2[0, pivot:] + 173) % 1000 + 10

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits1, _ = model(x1, x1)
        logits2, _ = model(x2, x2)

    max_diff = float((logits1[:, :pivot, :] - logits2[:, :pivot, :]).abs().max().item())
    model.train()
    return (math.isfinite(max_diff) and max_diff < 2e-3), max_diff


@torch.no_grad()
def eval_needle(
    model: NanoLM,
    device: torch.device,
    distractors: int = 64,
    n_samples: int = 64,
    vocab_low: int = 1000,
    vocab_high: int = 5000,
) -> float:
    """Zero-shot Needle-in-a-Haystack retrieval over random distractor tokens."""
    model.eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(2026 + distractors)
    correct = 0
    for _ in range(n_samples):
        needle = torch.randint(vocab_low, vocab_high, (2,), generator=rng, device=device)
        k, v = needle[0:1], needle[1:2]
        hay = torch.randint(vocab_low, vocab_high, (distractors,), generator=rng, device=device)
        # Avoid accidental key collisions in haystack
        hay = torch.where(hay == k, (hay + 1) % (vocab_high - vocab_low) + vocab_low, hay)
        inp = torch.cat((k, v, hay, k)).unsqueeze(0)
        if inp.size(1) > model.cfg.seq_len:
            inp = inp[:, -model.cfg.seq_len :]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(inp)
        if int(logits[0, -1].argmax().item()) == int(v.item()):
            correct += 1
    model.train()
    return 100.0 * correct / max(1, n_samples)


@torch.no_grad()
def collect_rich_telemetry(
    model: NanoLM,
    val_loader: PackedShardLoader,
    device: torch.device,
    eval_steps: int = 20,
) -> dict[str, Any]:
    """
    Evaluate standard CE val_loss AND rich mechanistic diagnostics:
      - val_loss, val_ppl
      - loss_by_pos: [early_third, mid_third, late_third]
      - loss_by_entropy: [low_ent, mid_ent, high_ent]
      - act_eff_rank: spectral entropy effective rank of final hidden states
      - loop2_gain & pass1_pass2_cosine (when n_loops > 1)
      - mqar_8, mqar_16, needle_64, needle_256
    """
    model.eval()
    val_loader.reset()

    total_loss = 0.0
    pos_losses = [0.0, 0.0, 0.0]
    ent_losses = [0.0, 0.0, 0.0]
    ent_counts = [0, 0, 0]
    eff_ranks: list[float] = []
    pass1_losses: list[float] = []
    loop_cosines: list[float] = []

    for step_i in range(eval_steps):
        x, y = val_loader.next_batch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, hidden = forward_with_hidden(model, x)
            B, T, V = logits.shape
            tok_loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").reshape(B, T)
            total_loss += float(tok_loss.mean().item())

            # Position buckets
            t1, t2 = T // 3, (2 * T) // 3
            pos_losses[0] += float(tok_loss[:, :t1].mean().item())
            pos_losses[1] += float(tok_loss[:, t1:t2].mean().item())
            pos_losses[2] += float(tok_loss[:, t2:].mean().item())

            # Diagnostic batch (first 4 batches to keep eval fast on 8GB)
            if step_i < 4:
                # Token predictive entropy buckets
                probs = F.softmax(logits.float(), dim=-1)
                ent = -(probs * (probs.clamp_min(1e-9).log())).sum(dim=-1)  # (B, T)
                q1, q2 = torch.quantile(ent.reshape(-1), torch.tensor([0.33, 0.67], device=device))
                m0 = ent <= q1
                m1 = (ent > q1) & (ent <= q2)
                m2 = ent > q2
                for bi, m in enumerate((m0, m1, m2)):
                    cnt = int(m.sum().item())
                    if cnt > 0:
                        ent_losses[bi] += float(tok_loss[m].sum().item())
                        ent_counts[bi] += cnt

                # Effective rank of hidden states (subsample 256 tokens)
                h_flat = hidden.float().reshape(-1, hidden.size(-1))
                if h_flat.size(0) > 256:
                    h_flat = h_flat[:256]
                h_flat = h_flat - h_flat.mean(dim=0, keepdim=True)
                s = torch.linalg.svdvals(h_flat)
                p_s = (s.square() / s.square().sum().clamp_min(1e-12)).clamp_min(1e-12)
                eff_rank = float(torch.exp(-(p_s * p_s.log()).sum()).item())
                eff_ranks.append(eff_rank)

                if model.cfg.n_loops > 1:
                    logits_1p, h_1p = forward_with_hidden(model, x, n_loops_override=1)
                    l1 = F.cross_entropy(logits_1p.reshape(-1, V), y.reshape(-1))
                    pass1_losses.append(float(l1.item()))
                    cos = F.cosine_similarity(h_1p.float(), hidden.float(), dim=-1).mean()
                    loop_cosines.append(float(cos.item()))

    val_loss = total_loss / max(1, eval_steps)
    val_ppl = math.exp(min(20.0, val_loss))
    loss_by_pos = [round(v / max(1, eval_steps), 4) for v in pos_losses]
    loss_by_entropy = [
        round(ent_losses[i] / max(1, ent_counts[i]), 4) for i in range(3)
    ]

    mqar_8 = eval_associative_recall(model, device, n_pairs=8, n_samples=64)
    mqar_16 = eval_associative_recall(model, device, n_pairs=16, n_samples=64)
    needle_64 = eval_needle(model, device, distractors=64, n_samples=64)
    needle_256 = eval_needle(model, device, distractors=256, n_samples=64)

    out: dict[str, Any] = {
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
        "loss_by_pos": loss_by_pos,
        "pos_gain_late_vs_early": round(loss_by_pos[0] - loss_by_pos[2], 4),
        "loss_by_entropy": loss_by_entropy,
        "act_eff_rank": round(sum(eff_ranks) / max(1, len(eff_ranks)), 2),
        "mqar_8": round(mqar_8, 1),
        "mqar_16": round(mqar_16, 1),
        "needle_64": round(needle_64, 1),
        "needle_256": round(needle_256, 1),
        "retrieval_score": round(0.25 * mqar_8 + 0.35 * mqar_16 + 0.2 * needle_64 + 0.2 * needle_256, 2),
    }
    if pass1_losses:
        v1 = sum(pass1_losses) / len(pass1_losses)
        out["val_loss_1pass"] = round(v1, 4)
        out["loop2_gain"] = round(v1 - val_loss, 4)
        out["pass1_pass2_cosine"] = round(sum(loop_cosines) / len(loop_cosines), 4)
    model.train()
    return out


class QDArchive:
    """
    Quality-Diversity / MAP-Elites + Pareto archive stored in JSONL.
    Preserves weird breakthroughs that win on retrieval, late-context, loop-gain, or speed
    even if raw val_loss isn't #1 yet.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.records.append(json.loads(line))

    def add(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def valid_records(self) -> list[dict[str, Any]]:
        return [r for r in self.records if r.get("status") == "ok" and math.isfinite(r.get("val_loss", float("inf")))]

    def niches(self) -> dict[str, dict[str, Any]]:
        valid = self.valid_records()
        if not valid:
            return {}
        return {
            "best_val_loss": min(valid, key=lambda r: r["val_loss"]),
            "best_retrieval": max(valid, key=lambda r: (r.get("retrieval_score", 0.0), -r["val_loss"])),
            "best_late_pos": min(valid, key=lambda r: r["loss_by_pos"][2]),
            "best_loop2_gain": max(valid, key=lambda r: r.get("loop2_gain", -999.0)),
            "best_speed_adjusted": min(valid, key=lambda r: r["val_loss"] - 0.05 * (r.get("tok_per_sec", 0.0) / 100_000.0)),
            "highest_eff_rank": max(valid, key=lambda r: (r.get("act_eff_rank", 0.0), -r["val_loss"])),
        }

    def pareto_front(self) -> list[dict[str, Any]]:
        """Non-dominated front on (minimize val_loss, maximize retrieval_score, maximize tok_per_sec)."""
        valid = self.valid_records()
        front = []
        for a in valid:
            dominated = False
            for b in valid:
                if b is a:
                    continue
                if (
                    b["val_loss"] <= a["val_loss"]
                    and b.get("retrieval_score", 0.0) >= a.get("retrieval_score", 0.0)
                    and b.get("tok_per_sec", 0.0) >= a.get("tok_per_sec", 0.0)
                    and (
                        b["val_loss"] < a["val_loss"]
                        or b.get("retrieval_score", 0.0) > a.get("retrieval_score", 0.0)
                        or b.get("tok_per_sec", 0.0) > a.get("tok_per_sec", 0.0)
                    )
                ):
                    dominated = True
                    break
            if not dominated:
                front.append(a)
        return sorted(front, key=lambda r: r["val_loss"])

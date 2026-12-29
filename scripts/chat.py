#!/usr/bin/env python3
"""
Interactive terminal chat REPL for your SFT-tuned trans1 hybrid model.

Usage:
  uv run python scripts/chat.py
  uv run python scripts/chat.py --ckpt runs/small_grand_finale_sft/best.pt --temp 0.7
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F

from trans1.config import ModelConfig
from trans1.model import NanoLM
from trans1.tokenizer import UnifiedTokenizer, load_tokenizer


@torch.no_grad()
def stream_reply(
    model: NanoLM,
    prompt_ids: list[int],
    enc: UnifiedTokenizer,
    device: torch.device,
    max_new_tokens: int = 220,
    temperature: float = 0.7,
    top_k: int = 40,
    rep_penalty: float = 1.1,
) -> tuple[str, list[int]]:
    eot = enc.eot_id
    idx = torch.tensor([prompt_ids[-model.cfg.seq_len :]], dtype=torch.long, device=device)
    gen_ids: list[int] = []
    printed = ""

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.seq_len :]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(idx_cond)
        logits = logits[:, -1, :].float()
        if rep_penalty > 1.0 and gen_ids:
            seen = torch.tensor(list(set(gen_ids[-128:])), dtype=torch.long, device=device)
            seen_logits = logits[0, seen]
            logits[0, seen] = torch.where(seen_logits > 0, seen_logits / rep_penalty, seen_logits * rep_penalty)
        logits = logits / max(temperature, 1e-5)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        next_tok = int(torch.multinomial(probs, num_samples=1).item())
        if next_tok == eot:
            break
        gen_ids.append(next_tok)
        idx = torch.cat((idx, torch.tensor([[next_tok]], dtype=torch.long, device=device)), dim=1)

        decoded = enc.decode(gen_ids)
        delta = decoded[len(printed) :]
        if delta:
            print(delta, end="", flush=True)
            printed = decoded

    print()
    return printed, gen_ids


def main() -> None:
    p = argparse.ArgumentParser(description="Chat with your trans1 SFT hybrid model.")
    p.add_argument("--ckpt", type=str, default="runs/small_grand_finale_sft/best.pt")
    p.add_argument("--tokenizer-path", type=str, default="", help="Optional custom HF tokenizers JSON path")
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--rep-penalty", type=float, default=1.1)
    p.add_argument("--max-tokens", type=int, default=220)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    mcfg = ModelConfig(**ckpt["mcfg"])
    model = NanoLM(mcfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    enc = load_tokenizer(args.tokenizer_path, ckpt=ckpt)
    eot = enc.eot_id

    print(f"Loaded {args.ckpt} ({mcfg.mixer}, {model.num_parameters() / 1e6:.1f}M params, vocab={mcfg.vocab_size})")
    print("Type your message, '/reset' to clear history, or 'quit' to exit.\n")

    history_ids: list[int] = []
    while True:
        try:
            user_msg = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_msg:
            continue
        if user_msg.lower() in {"quit", "exit", "/quit"}:
            break
        if user_msg == "/reset":
            history_ids = []
            print("[Conversation cleared]\n")
            continue

        turn_ids = enc.encode(f"User: {user_msg}\nAssistant:")
        history_ids.extend(turn_ids)

        print("Bot> ", end="", flush=True)
        _, reply_ids = stream_reply(
            model,
            history_ids,
            enc,
            device,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_k=args.top_k,
            rep_penalty=args.rep_penalty,
        )
        history_ids.extend(reply_ids + [eot] + enc.encode("\n"))
        print()


if __name__ == "__main__":
    main()

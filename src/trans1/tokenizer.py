from __future__ import annotations

import json
from pathlib import Path


class UnifiedTokenizer:
    """Thin wrapper over either tiktoken (GPT-2) or a custom HF tokenizers JSON file."""

    def __init__(self, tokenizer_path: str = ""):
        self.tokenizer_path = tokenizer_path or ""
        if self.tokenizer_path:
            from tokenizers import Tokenizer

            p = Path(self.tokenizer_path)
            if not p.exists():
                raise FileNotFoundError(f"Tokenizer file not found: {p}")
            self._hf = Tokenizer.from_file(str(p))
            self._tt = None
            if hasattr(self._hf, "get_vocab_size"):
                self.vocab_size = int(self._hf.get_vocab_size())
            elif hasattr(self._hf, "vocab_size"):
                self.vocab_size = int(self._hf.vocab_size)
            elif hasattr(self._hf, "get_vocab"):
                self.vocab_size = int(len(self._hf.get_vocab()))
            else:
                raw = json.loads(p.read_text(encoding="utf-8"))
                self.vocab_size = int(len(raw.get("model", {}).get("vocab", {})) + len(raw.get("added_tokens", [])))
            eot = self._hf.token_to_id("<|endoftext|>") if hasattr(self._hf, "token_to_id") else 0
            self.eot_id = int(eot) if eot is not None else 0
        else:
            import tiktoken

            self._hf = None
            self._tt = tiktoken.get_encoding("gpt2")
            self.vocab_size = 50304  # padded GPT-2 vocab
            self.eot_id = int(self._tt._special_tokens["<|endoftext|>"])

    def encode(self, text: str) -> list[int]:
        if self._hf is not None:
            return self._hf.encode(text).ids
        return self._tt.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        if self._hf is not None:
            return self._hf.decode(ids, skip_special_tokens=False)
        return self._tt.decode(ids)


def load_tokenizer(tokenizer_path: str = "", ckpt: dict | None = None) -> UnifiedTokenizer:
    """Resolve tokenizer from explicit CLI path, checkpoint metadata, or default GPT-2."""
    path = tokenizer_path or (ckpt.get("tokenizer_path", "") if isinstance(ckpt, dict) else "")
    return UnifiedTokenizer(path)

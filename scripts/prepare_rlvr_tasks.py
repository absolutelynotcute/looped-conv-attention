#!/usr/bin/env python3
"""Prepare verifiable RLVR coding task bank (prompt + hidden unit tests).

Downloads `google-research-datasets/mbpp` (sanitized Python tasks with hidden
assertions) and writes a starter multi-language (Rust, C, Lua, Python) task pack
into `/run/media/tim/New Volume/training-data/rlvr_tasks/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


STARTER_MULTILANG_TASKS = [
    {
        "id": "starter_rust_ringbuf",
        "language": "rust",
        "prompt": (
            "Implement `struct RingBuf<T>` in Rust with `new(cap: usize) -> Self`, "
            "`push(&mut self, val: T) -> bool` (returns false if full), `pop(&mut self) -> Option<T>`, "
            "and `len(&self) -> usize`. Put only the struct and impl in a ```rust``` block (no `fn main`)."
        ),
        "test_code": (
            "fn main() {\n"
            "    let mut rb = RingBuf::new(3);\n"
            "    assert_eq!(rb.len(), 0);\n"
            "    assert_eq!(rb.pop(), None);\n"
            "    assert!(rb.push(10)); assert!(rb.push(20)); assert!(rb.push(30));\n"
            "    assert!(!rb.push(40));\n"
            "    assert_eq!(rb.len(), 3);\n"
            "    assert_eq!(rb.pop(), Some(10));\n"
            "    assert!(rb.push(40));\n"
            "    assert_eq!(rb.pop(), Some(20));\n"
            "    assert_eq!(rb.pop(), Some(30));\n"
            "    assert_eq!(rb.pop(), Some(40));\n"
            "    assert_eq!(rb.pop(), None);\n"
            "}\n"
        ),
    },
    {
        "id": "starter_c_varint",
        "language": "c",
        "prompt": (
            "Implement unsigned LEB128 varint functions in C11: "
            "`size_t uleb128_encode(uint64_t val, uint8_t *out)` and "
            "`int uleb128_decode(const uint8_t *in, size_t len, uint64_t *val, size_t *consumed)` "
            "(returns 0 on success, -1 on truncated/overflow). Include needed std headers, no `main()`."
        ),
        "test_code": (
            "#include <assert.h>\n"
            "int main(void) {\n"
            "    uint64_t vals[] = {0, 1, 127, 128, 16384, 1000000ULL, 0xFFFFFFFFFFFFFFFFULL};\n"
            "    uint8_t buf[16];\n"
            "    for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); i++) {\n"
            "        size_t n = uleb128_encode(vals[i], buf);\n"
            "        uint64_t out = 0; size_t c = 0;\n"
            "        assert(uleb128_decode(buf, n, &out, &c) == 0);\n"
            "        assert(c == n && out == vals[i]);\n"
            "    }\n"
            "    uint8_t trunc[1] = {0x80};\n"
            "    uint64_t out = 0; size_t c = 0;\n"
            "    assert(uleb128_decode(trunc, 1, &out, &c) != 0);\n"
            "    return 0;\n"
            "}\n"
        ),
    },
    {
        "id": "starter_lua_glob",
        "language": "lua",
        "prompt": (
            "Write a Lua function `glob_match(pattern, text)` supporting `*` (0 or more chars) "
            "and `?` (single char), returning a boolean. Put it in a ```lua``` block."
        ),
        "test_code": (
            "assert(glob_match('*.lua', 'init.lua') == true)\n"
            "assert(glob_match('*.lua', 'init.py') == false)\n"
            "assert(glob_match('a?c*e', 'abcdefe') == true)\n"
            "assert(glob_match('a?c*e', 'acde') == false)\n"
            "assert(glob_match('***', '') == true)\n"
            "assert(glob_match('', '') == true)\n"
            "assert(glob_match('', 'x') == false)\n"
        ),
    },
    {
        "id": "starter_python_lru",
        "language": "python",
        "prompt": (
            "Implement `class LRUCache` in Python with `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (returns -1 if absent), and `put(self, key: int, value: int) -> None` "
            "in O(1) time. Put only the class in a ```python``` block."
        ),
        "test_code": (
            "c = LRUCache(2)\n"
            "c.put(1, 10); c.put(2, 20)\n"
            "assert c.get(1) == 10\n"
            "c.put(3, 30)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 40)\n"
            "assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40\n"
        ),
    },
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build RLVR coding task bank with hidden unit tests.")
    ap.add_argument("--out-dir", default="/run/media/tim/New Volume/training-data/rlvr_tasks")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_tasks = list(STARTER_MULTILANG_TASKS)
    val_tasks = []

    try:
        ds = load_dataset("google-research-datasets/mbpp", "sanitized")
        for split_name, target_list in [("train", train_tasks), ("prompt", train_tasks), ("validation", val_tasks), ("test", val_tasks)]:
            if split_name not in ds:
                continue
            for row in ds[split_name]:
                tests = "\n".join(row.get("test_list") or [])
                if not tests.strip():
                    continue
                target_list.append({
                    "id": f"mbpp_{split_name}_{row['task_id']}",
                    "language": "python",
                    "prompt": (
                        f"{row['prompt'].strip()}\n\n"
                        "Write the complete Python function in a ```python``` code block."
                    ),
                    "test_code": tests,
                })
    except Exception as e:
        print(f"[warn] Could not download MBPP from HF ({e}); writing starter multi-lang tasks only.")

    (out_dir / "rlvr_train.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in train_tasks), encoding="utf-8"
    )
    (out_dir / "rlvr_val.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in val_tasks), encoding="utf-8"
    )
    print(f"Wrote {len(train_tasks)} train tasks and {len(val_tasks)} val tasks -> {out_dir}")


if __name__ == "__main__":
    main()

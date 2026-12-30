"""Generate short Lua exercises. One durable reservation per Flash call, no retries."""

import argparse
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trans1.restricted_lua import check_lua, preflight

TOPICS = [
    "strings",
    "arrays",
    "integers",
    "whitespace",
    "sorting",
    "bytes",
    "words",
    "geometry",
    "time",
    "frequencies",
    "booleans",
    "digits",
    "dates",
    "ranges",
    "coordinates",
    "scores",
    "fractions",
    "paths",
    "colors",
    "matrices",
    "sets",
    "rounding",
    "prices",
    "passwords",
    "filenames",
    "timestamps",
    "queues",
    "temperatures",
    "distances",
    "dictionaries",
    "sequences",
    "pairs",
    "logs",
    "delimiters",
    "binary",
    "angles",
    "vectors",
    "runs",
    "patterns",
    "formatting",
    "counters",
    "statistics",
    "indices",
    "conversions",
]
ACTIONS = [
    "count",
    "find",
    "filter",
    "check",
    "transform",
    "calculate",
    "normalize",
    "extract",
    "compare",
    "combine",
    "split",
    "replace",
    "summarize",
    "validate",
    "decode",
]


def generate(i, key, root):
    rng = random.Random(i)
    topic = TOPICS[i % len(TOPICS)]
    action = rng.choice(ACTIONS)
    level = rng.choice(
        [
            "very easy, one expression",
            "easy, one loop",
            "easy, one loop",
            "moderate, 8-16 lines",
        ]
    )
    prompt = f"""Design an original {level} Lua 5.5 exercise on {topic}, theme {action}, seed {i}.
Return only JSON with string keys prompt, solution, tests. prompt: concise English spec under 65 words naming M.descriptive_name(args) with a unique meaningful name, inputs, edge cases and return value. Single deterministic function returning one scalar, ASCII only. solution: plain Lua starting local M = {{}}, define function M.name, end with return M. tests: plain Lua, M already local, at least five distinct direct assert(M.name(...) == expected) including boundaries and different outputs. No markdown, globals, IO, require, or external dependencies."""
    assert len(prompt.encode()) < 1000
    payload = {
        "model": "deepseek-flash",
        "thinking": {"type": "disabled"},
        "max_tokens": 900,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }
    path = root / f"{i:04}.json"
    if path.exists():
        if not path.stat().st_size or path.with_suffix(".task").exists():
            return
        data = json.loads(path.read_text())
    else:
        path.touch(exist_ok=False)
        request = urllib.request.Request(
            "https://api.deepseek.com/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            data = json.load(response)
        path.write_text(json.dumps(data))
    try:
        item = json.loads(data["choices"][0]["message"]["content"])
        code, tests, spec = (item[k].strip() for k in ("solution", "tests", "prompt"))
    except (ValueError, KeyError, TypeError, AttributeError):
        return
    match = re.search(r"function M\.(\w+)\s*\(", code)
    if not match or len(code) > 650 or len(spec) > 480 or tests.count("assert(") < 5:
        return
    name = match[1]
    if "M." + name not in spec or not check_lua(code, tests)[1]:
        return
    for value in ("nil", "0", "true"):
        if check_lua(f"return {{ {name} = function() return {value} end }}", tests)[1]:
            return
    task = {
        "id": f"flash-{i}",
        "language": "lua",
        "topic": topic,
        "name": name,
        "prompt": f"{spec} Return only one ```lua code block defining local M = {{}} and ending with return M.",
        "test_code": tests,
    }
    path.with_suffix(".task").write_text(json.dumps(task))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--root", type=Path, default=Path("data/flash-short"))
    args = ap.parse_args()
    # At $0.30/M input and $1.20/M output, reserve 2k input and 900 output each.
    preflight()
    if not 1 <= args.count <= 2000:
        ap.error("requires 1..2000 total calls per directory")
    args.root.mkdir(parents=True, exist_ok=True)
    key = (
        (Path.home() / ".deepseek")
        .read_text()
        .strip()
        .split("=", 1)[-1]
        .strip()
        .strip("\"'")
    )
    with ThreadPoolExecutor(12) as pool:
        for _ in pool.map(lambda i: generate(i, key, args.root), range(args.start, args.start + args.count)):
            pass
    seen = set()
    for split in ["train", "val"]:
        with (args.root / f"{split}.jsonl").open("w") as out:
            for p in sorted(args.root.glob("*.task")):
                t = json.loads(p.read_text())
                if (t["topic"] in TOPICS[::9]) != (split == "val") or t["name"] in seen:
                    continue
                seen.add(t["name"])
                print(json.dumps(t), file=out)
            print(split, out.tell(), "bytes")

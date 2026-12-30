"""Offline only. Reserve 432 verified examples for SFT, leaving RL and evaluation disjoint."""

import json
from pathlib import Path

root = Path("data/flash-short")
train = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
candidates = [t for t in train if int(t["id"].split("-")[1]) >= 44]
if len(candidates) < 432:
    raise SystemExit("Need at least 432 non-pilot examples")
reserved = set()
for filename, rows in [("sft", candidates[:400]), ("sft-val", candidates[400:432])]:
    with (root / f"{filename}.jsonl").open("w") as out:
        for task in rows:
            reserved.add(task["id"])
            raw = root / f"{int(task['id'].split('-')[1]):04}.json"
            content = json.loads(raw.read_text())["choices"][0]["message"]["content"]
            code = json.loads(content)["solution"].strip()
            messages = [
                {"role": "user", "content": task["prompt"]},
                {"role": "assistant", "content": f"```lua\n{code}\n```"},
            ]
            print(json.dumps({"id": task["id"], "messages": messages}), file=out)
with (root / "rl.jsonl").open("w") as out:
    for task in train:
        if task["id"] not in reserved:
            print(json.dumps(task), file=out)

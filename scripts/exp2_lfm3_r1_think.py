#!/usr/bin/env python3
"""CRAZY EXP 2: DeepSeek-R1-Style <think> Scratchpad + 100-Step Gentle DAPO RLVR on LFM3-1.7B.

1. Uses DeepSeek Flash (~$0.50-$0.80) to synthesize concise <think>...</think> reasoning traces
   (<75 words: inputs, edge cases, exact Lua 5.5 algorithm) for 500 verified Lua 5.5 tasks
   (400 sft.jsonl + 100 rl_expanded.jsonl, strictly disjoint from the 137 val tasks!).
2. SFTs LFM3-1.7B-Base to think before coding (`<think>...</think>\n```lua\n...\n````).
3. Runs 100 steps of gentle DAPO RLVR (lr=8e-7, max_new_tokens=384) where reward ONLY checks
   whether the final Lua code passes hidden tests — letting the 1.7B tri-hybrid evolve its own CoT!
4. Benchmarks on all 137 unseen reserved-topic Lua 5.5 tasks (K=8, seed=43).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from eval_lfm3_lua import evaluate_tasks
from train_lfm3_lua import collate_sft, compute_token_logprobs_and_entropy, eval_sft_loss
from transformers import AutoModelForCausalLM, AutoTokenizer

from trans1.restricted_lua import preflight
from trans1.rlvr_verifier import VerifyConfig, verify_batch


THINK_SYS = "Think concisely inside <think>...</think> (under 70 words: trace edge cases and algorithm), then output only one ```lua code block defining local M = {} and ending with return M."


def format_think_prompt(prompt: str) -> str:
    return f"System: {THINK_SYS}\nUser: {prompt}\nAssistant:\n"


def generate_think_dataset(out_jsonl: Path, max_n: int = 500) -> list[dict]:
    if out_jsonl.exists() and len(out_jsonl.read_text().splitlines()) >= 350:
        return [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]

    key = (Path.home() / ".deepseek").read_text().strip().split("=", 1)[-1].strip().strip("\"'")
    src_rows = [json.loads(l) for l in Path("data/flash-short/sft.jsonl").read_text().splitlines() if l.strip()]
    src_rows = src_rows[:max_n]

    def call_one(row):
        spec = row["messages"][0]["content"]
        sol = row["messages"][1]["content"]
        prompt = (
            f"Write a concise <think>...</think> reasoning block (40-70 words max, plain ASCII) "
            f"that plans the Lua 5.5 algorithm and edge cases for this spec, leading directly to the given solution.\n"
            f"SPEC: {spec}\nSOLUTION:\n{sol}\n"
            f"Return ONLY the <think>...</think> block."
        )
        payload = {
            "model": "deepseek-flash",
            "thinking": {"type": "disabled"},
            "max_tokens": 180,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            req = urllib.request.Request(
                "https://api.deepseek.com/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.load(resp)
            txt = data["choices"][0]["message"]["content"].strip()
            if "<think>" not in txt:
                txt = f"<think>\n{txt}\n</think>"
            return {"id": row["id"], "prompt": spec, "target": f"{txt}\n{sol}"}
        except Exception:
            return None

    out = []
    with ThreadPoolExecutor(12) as pool:
        for res in pool.map(call_one, src_rows):
            if res is not None:
                out.append(res)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"[Exp2] Generated {len(out)} <think> SFT traces -> {out_jsonl}", flush=True)
    return out


@torch.no_grad()
def eval_think_tasks(model, tok, tasks: list[dict], k: int = 8, max_new: int = 384, temp: float = 0.7, seed: int = 43) -> dict:
    model.eval()
    device = next(model.parameters()).device
    vcfg = VerifyConfig(restricted_lua=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tot_comp, tot_trunc, tot_pass, tot_roll, solved = 0, 0, 0, 0, 0
    think_lens = []
    t0 = time.perf_counter()
    for idx, task in enumerate(tasks, 1):
        enc = tok(format_think_prompt(task["prompt"]), return_tensors="pt").to(device)
        p_len = enc["input_ids"].shape[1]
        seq = model.generate(
            input_ids=enc["input_ids"].expand(k, -1),
            attention_mask=enc["attention_mask"].expand(k, -1),
            max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.95,
            use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        )
        gen = seq[:, p_len:]
        comps = tok.batch_decode(gen, skip_special_tokens=True)
        hit = [int((gen[i] != tok.eos_token_id).sum().item()) >= max_new for i in range(k)]
        v_res = verify_batch([(task["language"], comps[i], task["test_code"], hit[i]) for i in range(k)], vcfg, max_workers=8)
        p = sum(1 for r in v_res if r.passed)
        tot_pass += p
        tot_comp += sum(1 for r in v_res if r.compiled)
        tot_trunc += sum(1 for h in hit if h)
        tot_roll += k
        if p > 0:
            solved += 1
        for c in comps:
            if "</think>" in c:
                think_lens.append(len(c.split("</think>")[0].split()))
        if idx % 35 == 0 or idx == len(tasks):
            print(f"[Exp2 Eval {idx:3d}/{len(tasks)}] compile={100*tot_comp/tot_roll:.1f}% pass@1={100*tot_pass/tot_roll:.2f}% pass@8={100*solved/idx:.2f}% ({solved}/{idx}) | {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "tasks": len(tasks), "k": k,
        "compiled": round(100.0 * tot_comp / max(1, tot_roll), 2),
        "truncated": round(100.0 * tot_trunc / max(1, tot_roll), 2),
        "pass_at_1": round(100.0 * tot_pass / max(1, tot_roll), 2),
        "pass_at_k": round(100.0 * solved / max(1, len(tasks)), 2),
        "solved_tasks": solved,
        "mean_think_words": round(sum(think_lens) / max(1, len(think_lens)), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    preflight()
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = random.Random(42)
    out_dir = Path("/run/media/tim/New Volume/training-data/lfm3_crazy/exp2_r1_think")
    out_dir.mkdir(parents=True, exist_ok=True)

    think_rows = generate_think_dataset(out_dir / "think_sft.jsonl", max_n=400)
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B-Base", dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # Tokenize <think> SFT rows
    tok_rows = []
    for r in think_rows:
        p_ids = tok.encode(format_think_prompt(r["prompt"]), add_special_tokens=True)
        a_ids = tok.encode(r["target"], add_special_tokens=False) + [tok.eos_token_id]
        ids = p_ids + a_ids
        if len(ids) <= 896:
            tok_rows.append((ids[:-1], [-100] * (len(p_ids) - 1) + a_ids))

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)
    mb, accum = 2, 4
    eff_bs = mb * accum
    steps_per_ep = len(tok_rows) // eff_bs
    total_steps = steps_per_ep * 2  # 2 clean epochs of <think> SFT
    gstep = 0
    for ep in range(1, 3):
        rng.shuffle(tok_rows)
        for s in range(steps_per_ep):
            gstep += 1
            prog = gstep / max(1, total_steps)
            opt.param_groups[0]["lr"] = 2e-5 * min(1.0, gstep / 10.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.zero_grad(set_to_none=True)
            for mi in range(accum):
                x, y = collate_sft(tok_rows[s * eff_bs + mi * mb : s * eff_bs + (mi + 1) * mb], tok.eos_token_id, device)
                out = model(input_ids=x, use_cache=False)
                loss = F.cross_entropy(out.logits.float().view(-1, out.logits.size(-1)), y.view(-1), ignore_index=-100)
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print(f"[Exp2 <think> SFT] finished ep {ep}/2", flush=True)

    del opt
    torch.cuda.empty_cache()

    val_tasks = [json.loads(l) for l in Path("data/flash-short/val.jsonl").read_text().splitlines() if l.strip()]
    sft_eval = eval_think_tasks(model, tok, val_tasks, k=8, max_new=384, temp=0.7, seed=43)
    print("[Exp2 AFTER <think> SFT]", json.dumps(sft_eval), flush=True)

    # 100-step gentle R1-style DAPO RLVR (lr=8e-7)
    rl_tasks = [json.loads(l) for l in Path("data/flash-short/rl_expanded.jsonl").read_text().splitlines() if l.strip()]
    vcfg = VerifyConfig(restricted_lua=True)
    rl_opt = torch.optim.AdamW(model.parameters(), lr=8e-7, betas=(0.9, 0.95), weight_decay=0.01)

    best_p1 = sft_eval["pass_at_1"]
    best_eval = sft_eval
    for step in range(1, 101):
        t0 = time.perf_counter()
        groups, attempted, all_passes = [], 0, []
        model.eval()
        while len(groups) < 4 and attempted < 32:
            task = rng.choice(rl_tasks)
            attempted += 1
            enc = tok(format_think_prompt(task["prompt"]), return_tensors="pt").to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                seq = model.generate(
                    input_ids=enc["input_ids"].expand(8, -1),
                    attention_mask=enc["attention_mask"].expand(8, -1),
                    max_new_tokens=384, do_sample=True, temperature=0.75, top_p=0.95,
                    use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                )
            gen = seq[:, p_len:]
            comps = tok.batch_decode(gen, skip_special_tokens=True)
            comp_lens, hit = [], []
            for i in range(8):
                row = gen[i].tolist()
                if tok.eos_token_id in row:
                    comp_lens.append(row.index(tok.eos_token_id) + 1)
                    hit.append(False)
                else:
                    comp_lens.append(len(row))
                    hit.append(len(row) >= 384)
            v_res = verify_batch([(task["language"], comps[i], task["test_code"], hit[i]) for i in range(8)], vcfg, max_workers=8)
            rewards = torch.tensor([1.0 if r.passed else 0.0 for r in v_res], dtype=torch.float32, device=device)
            all_passes.extend(int(r.passed) for r in v_res)
            if rewards.min().item() == rewards.max().item():
                continue
            mask = torch.zeros_like(seq, dtype=torch.bool)
            for i in range(8):
                mask[i, p_len : p_len + comp_lens[i]] = True
            adv = rewards - rewards.mean()
            with torch.no_grad():
                old_lp = torch.cat([compute_token_logprobs_and_entropy(model, seq[j : j + 2], mask[j : j + 2])[0] for j in range(0, 8, 2)], dim=0)
            groups.append((seq, mask, old_lp.detach(), adv))
        if not groups:
            break
        model.train()
        rl_opt.zero_grad(set_to_none=True)
        total_toks = sum(int(g[1][:, 1:].sum().item()) for g in groups)
        for seq, mask, old_lp, adv in groups:
            for j in range(0, 8, 2):
                new_lp, _ = compute_token_logprobs_and_entropy(model, seq[j : j + 2], mask[j : j + 2])
                m = mask[j : j + 2, 1:]
                ratio = torch.exp((new_lp - old_lp[j : j + 2]).clamp(-10.0, 10.0))
                pg = torch.minimum(ratio * adv[j : j + 2].unsqueeze(1), torch.clamp(ratio, 0.80, 1.28) * adv[j : j + 2].unsqueeze(1))
                (-(pg * m).sum() / max(1, total_toks)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rl_opt.step()
        if step % 10 == 0 or step == 100:
            print(f"[Exp2 R1-RLVR] step {step:3d}/100 | p1={100*sum(all_passes)/max(1,len(all_passes)):5.1f}% | {time.perf_counter()-t0:.1f}s", flush=True)
        if step in (50, 100):
            ev = eval_think_tasks(model, tok, val_tasks, k=8, max_new=384, temp=0.7, seed=43)
            print(f"[Exp2 EVAL step {step}]", json.dumps(ev), flush=True)
            if ev["pass_at_1"] > best_p1:
                best_p1 = ev["pass_at_1"]
                best_eval = ev
                model.save_pretrained(out_dir / "best_model")

    summary = {"exp": "exp2_r1_think_rlvr", "after_sft": sft_eval, "best_rlvr": best_eval}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[EXP2 DONE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

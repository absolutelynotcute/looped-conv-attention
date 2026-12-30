# LuaLoop short-task experiments

The original Stage 3 checkpoint and the old 459 module tasks are unchanged. All new data and weights are local under the ignored directories `data/flash-short/` and `runs/`. The scripts alone do not include those artifacts.

## What changed

A mixed group contains both a passing and a failing solution to the same prompt. Only these groups update weights. The group advantage is binary test success minus the group's mean success. A syntax-only improvement cannot earn a positive advantage in an all-fail group. The trainer stops after six attempts per requested group if none qualify. The trainer uses a fixed validation seed and saves a best checkpoint only for a strict validation pass@1 improvement over the starting point. Without validation it writes a latest checkpoint only.

Incremental decoding keeps separate attention keys and values and convolution history for each layer and loop of hybrid_conv_3_1. The full forward pass still handles gradients. The tests compare cached logits with full-prefix logits on a small random model.

## Data and verification

1,800 DeepSeek Flash responses produced 1,213 exercises with distinct function names. Each reference passed its tests and constant nil, zero and true implementations failed. The same generator wrote the tests and references, so these checks cannot establish semantic correctness. For example, flash-0 has ambiguous wording. Audit examples before treating these numbers as benchmark scores.

The generator archives responses by index and reserves an index before issuing a request. It skips existing files, including empty reservations. The recorded 299,939 input and 576,340 output tokens cost at most about $0.79 at the [published peak rates](https://api-docs.deepseek.com/quick_start/pricing/). No billing statement was retrieved.

The 137 validation tasks use five reserved topics. Among the remaining 1,076 examples, 400 are for supervised training, 32 for supervised validation and 644 for RL. Use `rl.jsonl` for RL after warm-up. The raw `train.jsonl` includes the supervised examples. The splits exclude identical names but similar algorithms can recur.

Bubblewrap could not create namespaces here. The short-task wrapper uses a restricted Lua 5.5 process with text-only loading, separate environments for tests and submissions, no IO or OS library in either environment, and CPU, memory and wall limits. This is language-level isolation. Use OS isolation for hostile code. The positive and negative controls must pass before sampling.

## Reproducing the local experiments

Run from the repository root. The wrapper uses the training-data mount from NOTE.txt unless TRAINING_DATA is set. These commands do not call Flash.

```bash
.venv/bin/python scripts/split_short_lua.py
bash scripts/short_lua_run.sh eval
bash scripts/short_lua_run.sh warmup runs/short-warmup-repeat
CKPT=runs/short-warmup/best.pt bash scripts/short_lua_run.sh eval
CKPT=runs/short-warmup/best.pt bash scripts/short_lua_run.sh train \
  --val-tasks data/pilot-val.jsonl --eval-interval 3
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest discover tests
```

Only `scripts/short_lua_tasks.py` makes paid requests. Its count is a total per directory, including previous reservations. The pilot used eight initial calls before the generator prompt was refined. Preserve the archived responses for exact replay.

## Results

The initial six training-side pilot prompts produced 2/48 successes. Supplying boilerplate and the public signature with `--lua-prefix` produced 4/48. The original Stage 3 one-update smoke test on two selected tasks left the four-task validation score at 2/32. Logs are in `runs/pilot1`, `runs/pilot2` and `runs/short-smoke`.

The warm-up ran one epoch, 50 optimizer steps. Assistant-token validation loss on 32 short examples fell from 0.4453 to 0.2889. The checkpoint is `runs/short-warmup/best.pt`.

The following comparison used the same first 12 held-out prompts, eight completions each, no supplied code, seed 43 for sampling, temperature 0.7, top-p 0.95 and a 256-token limit. Standalone evaluation uses BF16 weights on CUDA. Training-time validation uses FP32 weights with BF16 autocast. Compare like runs.

| Run | Compiled | Hit limit | Passed tests | Tasks solved at least once |
|---|---:|---:|---:|---:|
| runs/short-base12 | 26/96 | 52/96 | 0/96 | 0/12 |
| runs/short-warm12 | 94/96 | 1/96 | 5/96 | 2/12 |

This measures short Lua functions only. There is no evidence here of improvement on the original long modules or general chat. The remaining validation prompts can support a larger comparison. Keep the validation prompts out of training even when the model produces mixed groups on them.

The three-update run from the warm-up used 644 available RL tasks and the same four validation tasks as the one-update smoke test. It held steady at 10/32 passing completions and 2/4 tasks solved before and after RL. No RL checkpoint was promoted. See `runs/short-rl3/`. Keep the warm-up as the experimental starting point. Screen training prompts for mixed results before spending time on a longer run.

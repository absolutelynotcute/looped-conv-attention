#!/usr/bin/env bash
# Local GPU only. No API requests.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${TRAINING_DATA:-"/run/media/tim/New Volume/training-data"}
stage3="$base/runs/lualoop_1.2b_stage3_sft/best.pt"
tok="$base/lua55/tokenizer/lua55_bpe_32k.json"
bank=data/flash-short
py=.venv/bin/python
case ${1:-} in
  warmup)
    "$py" scripts/sft.py --ckpt "$stage3" --tokenizer-path "$tok" \
      --local-jsonl "$bank/sft.jsonl" --local-val-jsonl "$bank/sft-val.jsonl" \
      --examples 0 --epochs 1 --local-upsample 1 --micro-batch-size 4 --grad-accum-steps 2 \
      --grad-checkpoint --muon-lr 0.001 --emb-lr 0.0001 --head-lr 0.0001 \
      --out-dir "${2:-runs/short-warmup}"
    ;;
  eval|train)
    mode=$1
    shift
    opts=(--eval-only --tasks "$bank/val.jsonl" --eval-limit 12)
    if [[ $mode == train ]]; then
      opts=(--tasks "$bank/rl.jsonl" --val-tasks "$bank/val.jsonl" --eval-limit 12
            --steps 3 --prompts-per-step 2 --ppo-epochs 1)
    fi
    "$py" -u scripts/rlvr_dapo.py --init-from "${CKPT:-$stage3}" --tokenizer-path "$tok" \
      --temperature 0.7 --max-new-tokens 256 --restricted-lua --grad-checkpoint --lr 1e-6 \
      --out-dir "runs/short-$mode-$(date +%s)" "${opts[@]}" "$@"
    ;;
  *) echo "Usage: bash scripts/short_lua_run.sh warmup|eval|train [options]" >&2; exit 2 ;;
esac

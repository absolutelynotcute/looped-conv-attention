#!/usr/bin/env bash
# Quick launch wrapper for AWS Trainium2 (Deep Learning AMI Neuron PyTorch)
#
# 1. Debug/smoke test first on a cheap 1-chip trn2.3xlarge (4 NeuronCores):
#      NPROC=4 S3_URI=s3://your-bucket/looped-conv-1b MAX_STEPS=100 ./scripts/run_trn2.sh
#
# 2. Full 20B-token 1B Looped 12x2 coding run on trn2.48xlarge (64 NeuronCores, ~$8.92/hr spot):
#      NPROC=64 S3_URI=s3://your-bucket/looped-conv-1b MAX_STEPS=38150 ./scripts/run_trn2.sh
set -euo pipefail

NPROC="${NPROC:-64}"
S3_URI="${S3_URI:-}"
DATA_DIR="${DATA_DIR:-data/stack-edu}"
REPLAY_DIR="${REPLAY_DIR:-data/climbmix}"
OUT_DIR="${OUT_DIR:-runs/1b_looped12x2_trn2}"
MAX_STEPS="${MAX_STEPS:-38150}"   # 38,150 * 524,288 tok/step ~= 20B tokens on 64 cores

export XLA_USE_BF16=1
export TRANS1_NO_COMPILE=1
export NEURON_CC_FLAGS="--model-type=transformer --distribution-strategy=llm-training --enable-saturate-infinity"
export NEURON_RT_STOCHASTIC_ROUNDING_EN=1
export MALLOC_ARENA_MAX=64

S3_FLAG=()
if [[ -n "$S3_URI" ]]; then
  S3_FLAG=(--s3-uri "$S3_URI" --resume)
fi

REPLAY_FLAG=()
if [[ -d "$REPLAY_DIR" ]]; then
  REPLAY_FLAG=(--replay-data-dir "$REPLAY_DIR" --replay-ratio 0.4)
fi

torchrun --nproc_per_node="$NPROC" scripts/train_trn2.py \
  --data-dir "$DATA_DIR" \
  "${REPLAY_FLAG[@]}" \
  --out-dir "$OUT_DIR" \
  "${S3_FLAG[@]}" \
  --preset 1b \
  --mixer hybrid_conv_3_1 \
  --n-layer 12 \
  --n-loops 2 \
  --seq-len 4096 \
  --mlp-ratio 3.0 \
  --logit-softcap 30.0 \
  --micro-batch-size 1 \
  --grad-accum-steps 2 \
  --max-steps "$MAX_STEPS" \
  --warmup-steps 400 \
  --decay-steps 4000 \
  --save-minutes 15

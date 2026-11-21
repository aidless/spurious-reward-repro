#!/usr/bin/env bash
# Submit the real GRPO smoke to Kaggle GPU (Tesla T4).
# Requires: kaggle CLI with ~/.kaggle/kaggle.json and GPU quota.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KDIR="$ROOT/kaggle-grpo-smoke"
echo "== submit Kaggle GPU GRPO smoke =="
kaggle kernels push -p "$KDIR" --accelerator nvidiaT4
REF="liuzewen123/rlvr-grpo-smoke-true-random-inverse-reward"
echo "kernel ref: $REF"
echo "status: $(kaggle kernels status "$REF" 2>/dev/null | tail -1)"
echo "fetch results after completion:"
echo "  kaggle kernels output $REF -p $ROOT/spurious-reward-repro/experiments/kaggle_gpu"

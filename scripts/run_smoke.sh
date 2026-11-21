#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== spurious-reward-repro smoke (simulated backend) =="
python3 -m src.run --config configs/true_reward.json
python3 -m src.run --config configs/random_reward.json
python3 -m src.run --config configs/inverse_reward.json
python3 -m src.aggregate --in experiments --out experiments/summary.json
echo "--- summary ---"
cat experiments/summary.json

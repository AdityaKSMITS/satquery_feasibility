#!/usr/bin/env bash
# SatQuery feasibility experiment runner — runs the §10 MUST+SHOULD steps in order.
# Run from the satquery_feasibility/ root.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
ACCEL="${ACCEL:-accelerate}"

echo "==> [1/8] Dataset verification"
$PYTHON scripts/verify_datasets.py

echo "==> [2/8] BigEarthNet preprocessing"
$PYTHON scripts/preprocess_bigearthnet.py

echo "==> [3/8] Zero-shot baseline"
$PYTHON scripts/zero_shot_test.py

echo "==> [4/8] RSVQA LoRA + eval"
$ACCEL launch scripts/train_vqa.py --dataset rsvqa --epochs 2 --max_samples 500 --gradient_checkpointing
$PYTHON scripts/evaluate_vqa.py --checkpoint checkpoints/rsvqa_vqa/best_model --dataset rsvqa

echo "==> [5/8] CDVQA LoRA + eval"
$ACCEL launch scripts/train_vqa.py --dataset cdvqa --epochs 1 --max_samples 500 --gradient_checkpointing
$PYTHON scripts/evaluate_vqa.py --checkpoint checkpoints/cdvqa_vqa/best_model --dataset cdvqa

echo "==> [6/8] VRSBench captioning LoRA + eval"
$ACCEL launch scripts/train_vqa.py --dataset vrsbench --task captioning --epochs 1 --gradient_checkpointing
$PYTHON scripts/evaluate_captioning.py --checkpoint checkpoints/vrsbench_captioning/best_model

echo "==> [7/8] Optical-SAR PoC"
$PYTHON scripts/optical_sar_poc.py

echo "==> [8/8] Agent routing"
$PYTHON scripts/agent_router.py

echo
echo "ALL EXPERIMENTS COMPLETE — collect results/ into playbook §12 tables."

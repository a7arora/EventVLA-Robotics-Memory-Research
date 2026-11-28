#!/usr/bin/env bash
# Estimate the two DAgger fine-tuning runs and Gemini video-labeling costs
# using a small sample from an already completed baseline evaluation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$ROBOTWIN_ROOT/.." && pwd)"
EVENTVLA_ROOT="$REPO_ROOT/EventVLA"

: "${BASELINE_EVAL_ROOT:?Set BASELINE_EVAL_ROOT to an existing eval_result/<RUN_TAG> directory}"
: "${INITIAL_CHECKPOINT:?Set INITIAL_CHECKPOINT to the checkpoint used for the baseline evaluation}"
: "${BASE_VLM:?Set BASE_VLM to the local base VLM directory}"
: "${ORIGINAL_LEROBOT_ROOT:?Set ORIGINAL_LEROBOT_ROOT to the original RoboTwin-Mem LeRobot data root}"
: "${EVENTVLA_PYTHON:?Set EVENTVLA_PYTHON to the EventVLA environment Python}"
: "${ROBOTWIN_MEM_PYTHON:?Set ROBOTWIN_MEM_PYTHON to the RoboTwin-Mem environment Python}"

BENCHMARK_TAG="${BENCHMARK_TAG:-dagger_cost_benchmark_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROBOTWIN_ROOT/experiments/$BENCHMARK_TAG}"
TRAIN_RUN_ROOT="${TRAIN_RUN_ROOT:-$EVENTVLA_ROOT/results/Checkpoints}"
BENCHMARK_STEPS="${BENCHMARK_STEPS:-200}"
SAMPLE_FAILURES_PER_TASK="${SAMPLE_FAILURES_PER_TASK:-2}"
PROJECT_TRAIN_STEPS="${PROJECT_TRAIN_STEPS:-10000}"
GPU_HOURLY_RATE="${GPU_HOURLY_RATE:-0.69}"
NUM_GPUS="${DAGGER_NUM_GPUS:-1}"
PER_DEVICE_BATCH_SIZE="${DAGGER_PER_DEVICE_BATCH_SIZE:-4}"
GEMINI_MODEL="${GEMINI_MODEL:-gemini-3.1-pro-preview}"
GEMINI_INPUT_PRICE="${GEMINI_INPUT_PRICE:-2.0}"
GEMINI_OUTPUT_PRICE="${GEMINI_OUTPUT_PRICE:-12.0}"
GEMINI_VIDEO_TOKENS_PER_SECOND="${GEMINI_VIDEO_TOKENS_PER_SECOND:-258}"

if [[ -n "${DAGGER_TASKS:-}" ]]; then
  read -r -a SELECTED_TASKS <<< "${DAGGER_TASKS//,/ }"
else
  SELECTED_TASKS=("cover_blocks_hard" "pick_the_unhidden_block" "find_seal_and_seal_stamp" "pick_objects_in_order" "put_back_block_hard" "press_button_keyframe" "rearrange_blocks_hard" "reproduce_route")
fi

export ROBOTWIN_MEM_DATA_ROOT="$ORIGINAL_LEROBOT_ROOT"
cd "$ROBOTWIN_ROOT"
"$ROBOTWIN_MEM_PYTHON" "$SCRIPT_DIR/run_experiment.py" "$BASELINE_EVAL_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --robotwin-python "$ROBOTWIN_MEM_PYTHON" \
  --eventvla-python "$EVENTVLA_PYTHON" \
  --tasks "${SELECTED_TASKS[@]}" \
  --action-horizon "${ACTION_HORIZON:-50}" \
  --model "$GEMINI_MODEL" \
  --benchmark-only \
  --benchmark-failures-per-task "$SAMPLE_FAILURES_PER_TASK" \
  --benchmark-train-steps "$BENCHMARK_STEPS" \
  --project-train-steps "$PROJECT_TRAIN_STEPS" \
  --global-batch-size 8 \
  --num-gpus "$NUM_GPUS" \
  --per-device-batch-size "$PER_DEVICE_BATCH_SIZE" \
  --gpu-hourly-rate "$GPU_HOURLY_RATE" \
  --gemini-input-price "$GEMINI_INPUT_PRICE" \
  --gemini-output-price "$GEMINI_OUTPUT_PRICE" \
  --gemini-video-tokens-per-second "$GEMINI_VIDEO_TOKENS_PER_SECOND" \
  --base-vlm "$BASE_VLM" \
  --initial-checkpoint "$INITIAL_CHECKPOINT" \
  --train-run-root "$TRAIN_RUN_ROOT"

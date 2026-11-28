#!/usr/bin/env bash
# Launch the README-style baseline evaluation, then run the selected-task
# DAgger repair/keyframe/train/evaluate pipeline. Set paths via env.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$ROBOTWIN_ROOT/.." && pwd)"
EVENTVLA_ROOT="$REPO_ROOT/EventVLA"
EVAL_BATCH="$EVENTVLA_ROOT/examples/RoboTwin-Mem/eval_batch/run_batch_eval.sh"

: "${BASELINE_EVAL_CONFIG:?Set BASELINE_EVAL_CONFIG to the 8-task weights config used by run_batch_eval.sh}"
: "${INITIAL_CHECKPOINT:?Set INITIAL_CHECKPOINT to the checkpoint used for baseline evaluation and each fine-tune}"
: "${BASE_VLM:?Set BASE_VLM to the local base VLM directory used by EventVLA}"
: "${ORIGINAL_LEROBOT_ROOT:?Set ORIGINAL_LEROBOT_ROOT to the original RoboTwin-Mem LeRobot training data root}"
: "${EVENTVLA_PYTHON:?Set EVENTVLA_PYTHON to the EventVLA environment Python}"
: "${ROBOTWIN_MEM_PYTHON:?Set ROBOTWIN_MEM_PYTHON to the RoboTwin-Mem environment Python}"

RUN_TAG="${RUN_TAG:-dagger_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROBOTWIN_ROOT/experiments/$RUN_TAG}"
EPISODES="${ROBOTWIN_EVAL_EPISODES:-100}"
SEED="${SEED:-0}"
ACTION_HORIZON="${ACTION_HORIZON:-50}"
GEMINI_MODEL="${GEMINI_MODEL:-gemini-3.1-pro-preview}"
INCLUDE_AUTHOR_KEYFRAME_EXPERIMENT="${INCLUDE_AUTHOR_KEYFRAME_EXPERIMENT:-0}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-10000}"
TRAIN_RUN_ROOT="${TRAIN_RUN_ROOT:-$EVENTVLA_ROOT/results/Checkpoints}"

export RUN_TAG EVENTVLA_EVAL_RUN_ID="$RUN_TAG"
export ROBOTWIN_EVAL_EPISODES="$EPISODES"
export ROBOTWIN_MEM_ROOT="$ROBOTWIN_ROOT"
export ROBOTWIN_MEM_PYTHON EVENTVLA_PYTHON
export ROBOTWIN_MEM_DATA_ROOT="$ORIGINAL_LEROBOT_ROOT"

mkdir -p "$OUTPUT_ROOT"
EVAL_CONFIG_FOR_RUN="$OUTPUT_ROOT/baseline_eval.sh"
python3 - "$BASELINE_EVAL_CONFIG" "$EVAL_CONFIG_FOR_RUN" "$INITIAL_CHECKPOINT" "${DAGGER_TASKS:-}" "$SCRIPT_DIR/task_specs.json" <<'PY'
from pathlib import Path
import json
import re
import sys

source, destination, checkpoint = map(Path, sys.argv[1:4])
requested = sys.argv[4].replace(",", " ").split()
spec_path = Path(sys.argv[5])
tasks = list(json.loads(spec_path.read_text(encoding="utf-8")))
if requested:
    unknown = [task for task in requested if task not in tasks]
    if unknown:
        raise SystemExit(f"Unknown DAGGER_TASKS: {unknown}. Choose from: {', '.join(tasks)}")
    tasks = list(dict.fromkeys(requested))
text = source.read_text(encoding="utf-8")
task_block = "TASKS=(\n" + "".join(f'  "{task}"\n' for task in tasks) + ")"
text, count = re.subn(r"^TASKS=\(.*?^\)", task_block, text, flags=re.M | re.S)
if count == 0:
    text += "\n" + task_block + "\n"
# run_batch_eval.sh requires one GPU and port slot per selected task. Keep the
# source config's ordering and trim unused slots; allow explicit overrides.
for name, default in (("GPU_SLOTS", "0 1 2 3 4 5 6 7"), ("PORT_SLOTS", "5902 5903 5904 5905 5906 5907 5908 5909")):
    match = re.search(rf"^{name}=\((.*?)^\)", text, flags=re.M | re.S)
    values = re.findall(r"[0-9]+", match.group(1)) if match else default.split()
    override = __import__("os").environ.get(f"DAGGER_{name}")
    if override:
        values = override.replace(",", " ").split()
    if len(values) < len(tasks):
        raise SystemExit(f"{name} needs at least {len(tasks)} entries for selected tasks")
    block = f"{name}=({' '.join(values[:len(tasks)])})"
    text, count = re.subn(rf"^{name}=\(.*?^\)", block, text, flags=re.M | re.S)
    if count == 0:
        text += "\n" + block + "\n"
for index in range(1, 9):
    text, count = re.subn(
        rf"^WEIGHT_TASK{index}=.*$",
        f'WEIGHT_TASK{index}="{checkpoint.resolve()}"',
        text,
        flags=re.M,
    )
    if count == 0:
        text += f'\nWEIGHT_TASK{index}="{checkpoint.resolve()}"\n'
destination.write_text(text, encoding="utf-8")
PY

if [[ "$INCLUDE_AUTHOR_KEYFRAME_EXPERIMENT" == "1" && -z "${AUTHOR_PROCESSED_ROOT:-}" ]]; then
  echo "[error] Set AUTHOR_PROCESSED_ROOT when INCLUDE_AUTHOR_KEYFRAME_EXPERIMENT=1" >&2
  exit 1
fi

printf '[dagger] Baseline evaluation: %s (%s episodes/task)\n' "$RUN_TAG" "$EPISODES"
bash "$EVAL_BATCH" "$EVAL_CONFIG_FOR_RUN"

BASELINE_ROOT="$ROBOTWIN_ROOT/eval_result/$RUN_TAG"
if [[ ! -d "$BASELINE_ROOT" ]]; then
  echo "[error] Expected baseline artifacts at $BASELINE_ROOT" >&2
  exit 1
fi

cd "$ROBOTWIN_ROOT"
if [[ -n "${DAGGER_TASKS:-}" ]]; then
  read -r -a SELECTED_TASKS <<< "${DAGGER_TASKS//,/ }"
else
  SELECTED_TASKS=("cover_blocks_hard" "pick_the_unhidden_block" "find_seal_and_seal_stamp" "pick_objects_in_order" "put_back_block_hard" "press_button_keyframe" "rearrange_blocks_hard" "reproduce_route")
fi
EXTRA_ARGS=(--tasks "${SELECTED_TASKS[@]}")
if [[ "$INCLUDE_AUTHOR_KEYFRAME_EXPERIMENT" == "1" ]]; then
  EXTRA_ARGS+=(--include-author-examples --processed-root "$AUTHOR_PROCESSED_ROOT")
fi
"$ROBOTWIN_MEM_PYTHON" "$SCRIPT_DIR/run_experiment.py" "$BASELINE_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --robotwin-python "$ROBOTWIN_MEM_PYTHON" \
  --eventvla-python "$EVENTVLA_PYTHON" \
  --eval-config "$EVAL_CONFIG_FOR_RUN" \
  --episodes "$EPISODES" \
  --seed "$SEED" \
  --action-horizon "$ACTION_HORIZON" \
  --model "$GEMINI_MODEL" \
  --max-train-steps "$MAX_TRAIN_STEPS" \
  --base-vlm "$BASE_VLM" \
  --initial-checkpoint "$INITIAL_CHECKPOINT" \
  --train-run-root "$TRAIN_RUN_ROOT" \
  "${EXTRA_ARGS[@]}"

#!/usr/bin/env bash
# Select one or more tasks and run the normal baseline + DAgger experiment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# == 0 )); then
  echo "Usage: $0 TASK [TASK ...]" >&2
  python3 - "$SCRIPT_DIR/task_specs.json" <<'PY'
import json, sys
print("Available tasks: " + ", ".join(json.load(open(sys.argv[1], encoding="utf-8"))))
PY
  exit 2
fi

export DAGGER_TASKS="$*"
exec "$SCRIPT_DIR/run_dagger_experiment.sh"

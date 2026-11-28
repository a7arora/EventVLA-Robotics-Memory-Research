"""Shared artifact and eligibility helpers for the RoboTwin-Mem DAgger loop."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def iter_rollouts(eval_run_dir: Path):
    for meta_path in sorted(eval_run_dir.glob("**/rollout.json")):
        episode_dir = meta_path.parent
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        yield episode_dir, metadata


def failed_rollouts(eval_run_dir: Path):
    return [(path, meta) for path, meta in iter_rollouts(eval_run_dir) if meta.get("success") is False or meta.get("result") == "failure"]


def latest_eligible_plan(episode_dir: Path, adjusted_step: int, expected_horizon: int = 50) -> dict | None:
    plans = []
    for metadata_path in episode_dir.glob("action*/memory.json"):
        try:
            plan = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        env_step = int(plan.get("env_step", -1))
        if env_step <= int(adjusted_step) and int(plan.get("action_count", 0)) == expected_horizon:
            plans.append((env_step, plan))
    return max(plans, key=lambda item: item[0])[1] if plans else None


def append_review(review_path: Path, task: str, episode_dir: Path, reason: str, stage: str) -> None:
    review_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"task": task, "episode": str(episode_dir), "stage": stage, "reason": reason}
    with review_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    episode_dir.mkdir(parents=True, exist_ok=True)
    (episode_dir / "review.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def review_counts(review_path: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    if not review_path.exists():
        return {}
    for line in review_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        counts[str(record.get("task", "unknown"))] += 1
    return dict(sorted(counts.items()))

#!/usr/bin/env python3
"""Find failed evaluation rollouts, localize first errors, and choose recovery anchors."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from common import append_review, failed_rollouts, latest_eligible_plan, review_counts
from first_mistake import DEFAULT_MODEL, localize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_run_dir", type=Path, help="RoboTwin-Mem eval_result/<RUN_TAG> directory")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--review-file", type=Path)
    parser.add_argument("--summary-output", type=Path,
                        help="Write the summary here instead of modifying the eval root")
    parser.add_argument("--tasks", nargs="+", help="Only localize failures for these tasks")
    parser.add_argument("--max-failures-per-task", type=int,
                        help="Limit localization to the first N failed rollouts per task")
    args = parser.parse_args()
    root = args.eval_run_dir.resolve()
    review_path = args.review_file.resolve() if args.review_file else root / "dagger_review.jsonl"
    counts = Counter()
    failures = list(failed_rollouts(root))
    if args.tasks:
        selected = set(args.tasks)
        failures = [(episode, meta) for episode, meta in failures
                    if str(meta.get("task", episode.parent.name)) in selected]
    if args.max_failures_per_task is not None:
        if args.max_failures_per_task < 1:
            raise ValueError("--max-failures-per-task must be positive")
        chosen, seen = [], Counter()
        for episode, meta in failures:
            task = str(meta.get("task", episode.parent.name))
            if seen[task] < args.max_failures_per_task:
                chosen.append((episode, meta))
                seen[task] += 1
        failures = chosen
    for episode_dir, rollout in failures:
        task = str(rollout.get("task", episode_dir.parent.name))
        counts[task] += 1
        if not (episode_dir / "recovery_context.json").exists() or not (episode_dir / "actions.jsonl").exists():
            append_review(review_path, task, episode_dir, "missing replay context or action log; rerun eval with DAgger recording enabled", "localization")
            continue
        try:
            localized = localize(episode_dir, args.model, args.confidence_threshold)
        except Exception as error:
            append_review(review_path, task, episode_dir, f"VLM localization error: {type(error).__name__}: {error}", "localization")
            continue
        if localized.get("review_reason"):
            append_review(review_path, task, episode_dir, localized["review_reason"], "localization")
            continue
        plan = latest_eligible_plan(episode_dir, localized["adjusted_action_step"], args.action_horizon)
        if plan is None:
            append_review(review_path, task, episode_dir, f"no {args.action_horizon}-action replan at or before adjusted first-mistake step", "anchor_selection")
            continue
        localized["recovery_anchor_step"] = int(plan["env_step"])
        localized["recovery_plan_index"] = int(plan["plan_index"])
        localized["recovery_plan_action_count"] = int(plan["action_count"])
        (episode_dir / "first_mistake.json").write_text(json.dumps(localized, indent=2), encoding="utf-8")
    summary = {
        "eval_run_dir": str(root),
        "failed_rollouts_found": len(failures),
        "failed_rollouts_by_task": dict(sorted(counts.items())),
        "review_counts_by_task": review_counts(review_path),
        "review_file": str(review_path),
    }
    summary_path = args.summary_output.resolve() if args.summary_output else root / "dagger_failure_analysis.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

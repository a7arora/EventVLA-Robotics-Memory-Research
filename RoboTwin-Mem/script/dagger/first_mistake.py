#!/usr/bin/env python3
"""Locate the first task-relevant mistake in a failed evaluation rollout."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from gemini_usage import usage_metadata


DEFAULT_MODEL = "gemini-3.1-pro-preview"


def load_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            if name.strip() == "GEMINI_API_KEY":
                return value.strip().strip("\"'")
    return None


def load_specs() -> dict:
    return json.loads((Path(__file__).with_name("task_specs.json")).read_text(encoding="utf-8"))


def build_prompt(task: str, instruction: str, spec: dict, rollout_meta: dict) -> str:
    return f"""You are reviewing a robot evaluation video to locate the FIRST mistake that contributed to task failure.

This video is from a FAILED rollout. The task did not complete successfully. Do not identify later mistakes, consequences, recovery attempts, or the final failure as the answer. Find the earliest moment when the robot first does something inconsistent with the task or misses the earliest necessary action, and that mistake contributes causally to the eventual failure. Ignore harmless motion that does not reduce the chance of success.

Task name: {task}
Task instruction: {instruction}
Task-specific conditions required for success: {spec['success_conditions']}
Task keyframe/evidence context: {spec['keyframe_definition']}
Recorded action steps: {rollout_meta.get('environment_steps', 'unknown')}
Video clock: 10 frames per second; one video frame corresponds to one policy action observation. Time zero is the first frame.

Inspect the full video chronologically. Return the first causal mistake only. If the exact instant is ambiguous, return the narrowest start/end time range that contains the first mistake. If the robot appears to make no task-relevant mistake before the rollout ends, mark the result uncertain; do not invent a timestamp.

Return JSON only:
{{"status":"located"|"uncertain"|"no_mistake_visible","mistake_start_seconds":number|null,"mistake_end_seconds":number|null,"confidence":number,"evidence":"brief visual evidence","task_condition_violated":"specific condition or null"}}

For a single instant, set start and end to the same timestamp. For a range, use both endpoints. Confidence must be from 0 to 1. No markdown."""


def _wait_for_file(client, name: str):
    uploaded = client.files.get(name=name)
    while getattr(getattr(uploaded, "state", None), "name", "") == "PROCESSING":
        time.sleep(2)
        uploaded = client.files.get(name=name)
    state = getattr(getattr(uploaded, "state", None), "name", "")
    if state and state != "ACTIVE":
        raise RuntimeError(f"Gemini video upload ended in state {state}")
    return uploaded


def localize(episode_dir: Path, model: str, confidence_threshold: float) -> dict:
    from google import genai

    context = json.loads((episode_dir / "recovery_context.json").read_text(encoding="utf-8"))
    rollout = json.loads((episode_dir / "rollout.json").read_text(encoding="utf-8"))
    task = context["task"]
    spec = load_specs()[task]
    # Prefer the evaluator's rendered video, with the synchronized head view
    # as a fallback when eval_video_log was disabled.
    video = episode_dir / "video.mp4"
    if not video.exists():
        video = episode_dir / "views" / "head_camera.mp4"
    if not video.exists():
        raise FileNotFoundError(f"Missing failed rollout video: {video}")
    api_key = load_api_key()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment or RoboTwin-Mem/.env")
    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(file=str(video))
    uploaded = _wait_for_file(client, uploaded.name)
    response = client.models.generate_content(
        model=model,
        contents=[uploaded, build_prompt(task, context["instruction"], spec, rollout)],
        config={"response_mime_type": "application/json"},
    )
    api_usage = usage_metadata(response)
    result = json.loads(response.text or "{}")
    status = result.get("status")
    start = result.get("mistake_start_seconds")
    end = result.get("mistake_end_seconds")
    confidence = float(result.get("confidence", 0.0))
    review_reason = None
    if status != "located" or start is None:
        review_reason = f"VLM status={status}"
        adjusted_seconds = None
    elif confidence < confidence_threshold:
        review_reason = f"low_confidence:{confidence:.3f}"
        adjusted_seconds = None
    else:
        selected_seconds = float(start if end is None else end)
        adjusted_seconds = selected_seconds + 1.0
    action_count = sum(1 for line in (episode_dir / "actions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    result.update(
        {
            "task": task,
            "rollout": rollout.get("rollout"),
            "video": str(video),
            "model": model,
            "api_usage": api_usage,
            "adjusted_seconds": adjusted_seconds,
            "adjusted_action_step": None if adjusted_seconds is None else min(action_count, round(adjusted_seconds * 10)),
            "review_reason": review_reason,
        }
    )
    (episode_dir / "first_mistake.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    try:
        client.files.delete(name=uploaded.name)
    except Exception:
        pass
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    args = parser.parse_args()
    print(json.dumps(localize(args.episode_dir.resolve(), args.model, args.confidence_threshold), indent=2))


if __name__ == "__main__":
    main()

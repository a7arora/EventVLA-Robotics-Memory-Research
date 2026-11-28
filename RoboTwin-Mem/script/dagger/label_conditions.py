#!/usr/bin/env python3
"""Generate keyframe annotations for repaired trajectories."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from paper_style_keyframe_labels import (
    DEFAULT_MODEL, SAMPLE_COUNT, _extract_json, _gemini_api_key,
    _load_example_steps, _sample_ids_for_steps, sample_episode,
)
from gemini_usage import usage_metadata

FPS = 10.0
CAMERAS = ("head_camera", "left_camera", "right_camera")


def _make_video(episode_dir: Path) -> tuple[Path, int, float]:
    """Create a synchronized, labeled triptych, one frame per action step."""
    view_paths = [episode_dir / "views" / f"{camera}.mp4" for camera in CAMERAS]
    captures = [cv2.VideoCapture(str(path)) for path in view_paths]
    if any(not capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise FileNotFoundError(f"Missing synchronized camera video(s) in {episode_dir / 'views'}")
    counts = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
    frame_count = min(counts)
    if frame_count < 1:
        for capture in captures:
            capture.release()
        raise ValueError(f"No decodable frames in {episode_dir / 'views'}")
    output_path = episode_dir / "vlm_label_video.mp4"
    writer = None
    try:
        for _ in range(frame_count):
            frames = []
            for capture in captures:
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("Camera streams ended before the synchronized frame count")
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (640, max(1, round(h * 640 / w))))
                frames.append(frame)
            target_h = min(frame.shape[0] for frame in frames)
            frames = [cv2.resize(frame, (640, target_h)) for frame in frames]
            for label, frame in zip(CAMERAS, frames):
                cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 2, cv2.LINE_AA)
            triptych = cv2.hconcat(frames)
            if writer is None:
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         FPS, (triptych.shape[1], triptych.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create {output_path}")
            writer.write(triptych)
    finally:
        for capture in captures:
            capture.release()
        if writer is not None:
            writer.release()
    return output_path, frame_count, frame_count / FPS


def _video_prompt(condition: str, args, duration: float) -> str:
    shared = f"""You are labeling key moments in a robot trajectory video.
Task: {args.task}
Task description: {args.task_description}
Conditions required for success: {args.success_conditions}
The attached video is a synchronized three-camera view of one trajectory. It is {duration:.2f} seconds long, recorded at 10 frames per second. Time 0 is its first frame. Return timestamps relative to the attached video, not wall-clock time. Use MM:SS.s (for example, 0:38.0 means 38 seconds).
Select the moments showing task-critical visual evidence the robot should retain or use for a later decision. Choose only meaningful task events, not generic motion. Return one individual timestamp for every keyframe, in chronological order. If two different moments are important, return two timestamps, even if they occur close together.
If the exact time of ONE keyframe is uncertain, you may give a narrow start/end range and mark its range_type as "single_moment_uncertainty"; the software will use that range's midpoint as the one keyframe. If a start/end range represents a span containing multiple key moments, mark range_type as "multiple_key_moments"; the software will label both endpoints as keyframes. When you can identify the individual moments, prefer listing each timestamp separately rather than giving a range.
Return JSON only: {{"keyframe_timestamps":["MM:SS.s", ...],"events":[{{"start_timestamp":"MM:SS.s","end_timestamp":"MM:SS.s","range_type":"single_moment_uncertainty"|"multiple_key_moments"}}]}}. Use keyframe_timestamps for known individual moments. Use events only for intervals with the semantics above. Include no prose."""
    if condition == "corrected_only":
        return shared + "\nYou see only a successful corrected trajectory. Treat it as an ordinary successful episode. Do not infer or discuss any prior failure, repair, or policy mistake. Label using only the task description and this video."
    if condition == "failure_aware":
        return shared + f"""
You will receive two videos in this order: (1) the original failed rollout, then (2) its corrected trajectory. The original rollout made its first task-relevant mistake. A privileged solver repaired the trajectory from action step {args.anchor_step}; the corrected video includes the original prefix and the successful continuation.
Use the first video only to understand what information was missed. Label moments only in the SECOND (corrected) video. All returned timestamps must be relative to the start of the SECOND video, not the failed video. Select corrected observations that contain information the robot should have had to improve its chance of choosing a correct action from the recovery point onward."""
    raise ValueError(f"Unknown video condition {condition}")


def _timestamp_seconds(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    value = str(value).strip()
    parts = value.split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"Invalid timestamp {value!r}; expected seconds, MM:SS, or HH:MM:SS")


def _wait_for_file(client, name: str):
    uploaded = client.files.get(name=name)
    while getattr(getattr(uploaded, "state", None), "name", "") == "PROCESSING":
        time.sleep(2)
        uploaded = client.files.get(name=name)
    state = getattr(getattr(uploaded, "state", None), "name", "")
    if state and state != "ACTIVE":
        raise RuntimeError(f"Gemini video upload ended in state {state}")
    return uploaded


def _run_video_condition(args, corrected_dir: Path) -> dict:
    from google import genai

    key = _gemini_api_key()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment or RoboTwin-Mem/.env")
    corrected_video, corrected_frames, duration = _make_video(corrected_dir)
    client = genai.Client(api_key=key)
    uploaded_files = []
    try:
        corrected_file = _wait_for_file(client, client.files.upload(file=str(corrected_video)).name)
        uploaded_files.append(corrected_file)
        contents = []
        if args.condition == "failure_aware":
            if not args.failed_episode:
                raise ValueError("failure_aware requires --failed-episode")
            failed_video, _, _ = _make_video(Path(args.failed_episode).resolve())
            failed_file = _wait_for_file(client, client.files.upload(file=str(failed_video)).name)
            uploaded_files.append(failed_file)
            contents.extend([failed_file, "Original failed rollout (context only)."])
        contents.extend([corrected_file, _video_prompt(args.condition, args, duration)])
        response = client.models.generate_content(
            model=args.model, contents=contents,
            config={"response_mime_type": "application/json"},
        )
        api_usage = usage_metadata(response)
        payload = _extract_json(response.text or "")
        # Prefer the individual-timestamp contract. Accept legacy range-shaped
        # output defensively, preserving both endpoints as separate keyframes.
        selected_seconds = []
        raw_timestamps = payload.get("keyframe_timestamps", payload.get("timestamps", []))
        for timestamp in raw_timestamps:
            selected_seconds.append(_timestamp_seconds(timestamp))
        events = payload.get("events", [])
        if not raw_timestamps and not events:
            raise ValueError("Gemini returned no keyframe events")
        for event in events:
            if not isinstance(event, dict):
                selected_seconds.append(_timestamp_seconds(event))
                continue
            start_value = event.get("start_timestamp", event.get("start_time", event.get("timestamp")))
            end_value = event.get("end_timestamp", event.get("end_time", start_value))
            if start_value is None or end_value is None:
                raise ValueError(f"Event is missing a timestamp: {event}")
            start, end = _timestamp_seconds(start_value), _timestamp_seconds(end_value)
            if end < start:
                raise ValueError(f"Timestamp range has end before start: {event}")
            range_type = event.get("range_type", "single_moment_uncertainty")
            if range_type == "single_moment_uncertainty":
                selected_seconds.append((start + end) / 2)
            elif range_type == "multiple_key_moments":
                selected_seconds.extend((start, end) if end != start else (start,))
            else:
                raise ValueError(f"Unknown range_type in keyframe event: {event}")
        if any(value < 0 or value > duration + 1 / FPS for value in selected_seconds):
            raise ValueError(f"A keyframe timestamp is outside video duration ({duration:.2f}s): {selected_seconds}")
        ordered_seconds = sorted(set(selected_seconds))
        steps = [min(corrected_frames - 1, max(0, round(value * FPS))) for value in ordered_seconds]
        # Two close timestamps may resolve to the same 10 fps action frame. A
        # frame is one training label, so store it once.
        steps = list(dict.fromkeys(steps))
        if not steps:
            raise ValueError("Gemini returned no usable keyframe timestamps")
        output = {
            "task": args.task, "condition": args.condition, "model": args.model,
            "api_usage": api_usage,
            "label_video": str(corrected_video), "fps": FPS,
            "video_frame_count": corrected_frames, "video_duration_seconds": duration,
            "selected_timestamps_seconds": ordered_seconds,
            "keyframe_video_frame_indices": steps,
            "keyframe_steps": steps,
            "raw_response": response.text,
        }
        out = Path(args.output) if args.output else corrected_dir / f"keyframes_{args.condition}.json"
        out.write_text(json.dumps(output, indent=2), encoding="utf-8")
        return output
    finally:
        for uploaded in uploaded_files:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


def _run_author_condition(args, corrected_dir: Path) -> dict:
    from google import genai

    key = _gemini_api_key()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment or RoboTwin-Mem/.env")
    corrected = sample_episode(corrected_dir)
    content = []
    example_specs = []
    for task, example_path in args.example:
        if task != args.task:
            continue
        example_path = example_path.resolve()
        example = sample_episode(example_path)
        author_steps = _load_example_steps(example_path)
        example_specs.append({"path": str(example_path),
                              "sample_ids": _sample_ids_for_steps(example, author_steps),
                              "keyframe_steps": author_steps, "sheets": example.sheets})
    if not example_specs:
        raise ValueError(f"No task-matched author examples for {args.task}")
    if args.keyframe_count is None or args.keyframe_count < 1:
        raise ValueError("paper_style_author_examples requires the task's keyframe count")
    prompt = (
        "You are an expert robot-video keyframe annotator. Follow the task-specific author definitions.\n"
        f"Task: {args.task}\nTask description: {args.task_description}\n"
        f"Author keyframe definition: {args.keyframe_definition}\n"
        "Each episode is represented by four contact sheets of 128 uniform samples; tiles are chronological, synchronized multi-view images labeled with sample and action step.\n"
        f"The next {len(example_specs)} episodes are annotated examples from the same task. The text before each example gives its author-labeled keyframe sample indices. Then the corrected target episode is shown.\n"
        f"For the corrected target, select exactly {args.keyframe_count} ordered sample indices matching the task instruction, author definition, and examples. Return only JSON: {{\"keyframe_sample_indices\":[int,...]}}. Indices must be unique, strictly increasing, and in [0,127]."
    )
    content.append(prompt)
    for index, example in enumerate(example_specs, start=1):
        content.append(f"Author-labeled example {index}: positive keyframe sample indices: {example['sample_ids']}.")
        content.extend(example["sheets"])
    content.append("Corrected target episode. Label this episode only.")
    content.extend(corrected.sheets)
    response = genai.Client(api_key=key).models.generate_content(
        model=args.model, contents=content,
        config={"response_mime_type": "application/json"},
    )
    api_usage = usage_metadata(response)
    payload = _extract_json(response.text or "")
    sample_ids = [int(value) for value in payload.get("keyframe_sample_indices", [])]
    if (len(sample_ids) != args.keyframe_count or sample_ids != sorted(set(sample_ids))
            or any(not 0 <= value < SAMPLE_COUNT for value in sample_ids)):
        raise ValueError(f"Expected {args.keyframe_count} unique ordered sample indices in [0,127], got {sample_ids}")
    output = {
        "task": args.task, "condition": args.condition, "model": args.model,
        "api_usage": api_usage,
        "sample_count": SAMPLE_COUNT, "source_action_steps": corrected.timesteps,
        "keyframe_sample_indices": sample_ids,
        "keyframe_steps": [int(corrected.timesteps[index]) for index in sample_ids],
        "few_shot_examples": [example["path"] for example in example_specs],
        "required_keyframe_count": args.keyframe_count, "raw_response": response.text,
    }
    out = Path(args.output) if args.output else corrected_dir / f"keyframes_{args.condition}.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def run_condition(args) -> dict:
    corrected_dir = Path(args.corrected_episode).resolve()
    if args.condition == "paper_style_author_examples":
        return _run_author_condition(args, corrected_dir)
    return _run_video_condition(args, corrected_dir)


def _example(value: str):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Examples must be TASK=EPISODE_DIR")
    task, path = value.split("=", 1)
    return task, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("paper_style_author_examples", "corrected_only", "failure_aware"), required=True)
    parser.add_argument("--corrected-episode", required=True)
    parser.add_argument("--failed-episode")
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-description", required=True)
    parser.add_argument("--keyframe-definition", default="")
    parser.add_argument("--keyframe-count", type=int)
    parser.add_argument("--success-conditions", default="")
    parser.add_argument("--anchor-step", type=int, default=0)
    parser.add_argument("--example", action="append", type=_example, default=[])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output")
    args = parser.parse_args()
    print(json.dumps(run_condition(args), indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Paper-style sparse keyframe labeling for corrected RoboTwin-Mem rollouts.

The EventVLA paper samples 128 uniformly spaced timesteps, presents multiple
camera views and a few annotated episodes, and asks a VLM for ordered event
indices. This module mirrors that protocol with Gemini and maps selected sample
indices back to the original action-step timeline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SAMPLE_COUNT = 128
SHEET_SIZE = 32
DEFAULT_MODEL = "gemini-3.1-pro-preview"
VIEWS = ("head_camera", "left_camera", "right_camera")


@dataclass
class SampledEpisode:
    directory: Path
    timesteps: list[int]
    sheets: list[Image.Image]


def _view_paths(episode_dir: Path) -> dict[str, Path]:
    paths = {}
    view_dir = episode_dir / "views"
    if view_dir.exists():
        paths = {path.stem: path for path in sorted(view_dir.glob("*.mp4"))}
    # Older or manually prepared episodes may only have the third-view movie.
    if not paths and (episode_dir / "video.mp4").exists():
        paths["third_view"] = episode_dir / "video.mp4"
    if not paths:
        raise FileNotFoundError(f"No video.mp4 or views/*.mp4 found in {episode_dir}")
    return paths


def _read_frame(capture: cv2.VideoCapture, index: int) -> Image.Image:
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, bgr = capture.read()
    if not ok:
        raise RuntimeError(f"Could not decode video frame {index}")
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _uniform_indices(frame_count: int, sample_count: int = SAMPLE_COUNT) -> list[int]:
    if frame_count < 1:
        raise ValueError("Episode video has no frames")
    if frame_count == 1:
        return [0] * sample_count
    return np.rint(np.linspace(0, frame_count - 1, sample_count)).astype(int).tolist()


def _make_tile(images: Sequence[tuple[str, Image.Image]], sample_id: int, step: int) -> Image.Image:
    target_h = 150
    resized = []
    for name, image in images:
        width = max(1, int(image.width * target_h / image.height))
        resized.append((name, image.resize((width, target_h), Image.Resampling.LANCZOS)))
    label_h = 28
    tile = Image.new("RGB", (sum(image.width for _, image in resized), target_h + label_h), "white")
    draw = ImageDraw.Draw(tile)
    draw.text((4, 4), f"sample={sample_id:03d} | action_step={step}", fill="black", font=ImageFont.load_default())
    x = 0
    for name, image in resized:
        tile.paste(image, (x, label_h))
        draw.text((x + 4, label_h + 3), name, fill="yellow", font=ImageFont.load_default(), stroke_width=1, stroke_fill="black")
        x += image.width
    return tile


def _contact_sheet(tiles: Sequence[Image.Image], first_index: int) -> Image.Image:
    columns = 4
    rows = (len(tiles) + columns - 1) // columns
    cell_w = max(tile.width for tile in tiles)
    cell_h = max(tile.height for tile in tiles)
    canvas = Image.new("RGB", (columns * cell_w, rows * cell_h), "#dddddd")
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % columns) * cell_w, (i // columns) * cell_h))
    canvas.info["first_sample_index"] = first_index
    return canvas


def sample_episode(episode_dir: Path) -> SampledEpisode:
    paths = _view_paths(episode_dir)
    captures = {name: cv2.VideoCapture(str(path)) for name, path in paths.items()}
    try:
        counts = {name: int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for name, capture in captures.items()}
        frame_count = min(counts.values())
        indices = _uniform_indices(frame_count)
        tiles = []
        for sample_id, frame_index in enumerate(indices):
            multi_view = [(name, _read_frame(capture, frame_index)) for name, capture in captures.items()]
            tiles.append(_make_tile(multi_view, sample_id, frame_index))
        sheets = [
            _contact_sheet(tiles[start : start + SHEET_SIZE], start)
            for start in range(0, SAMPLE_COUNT, SHEET_SIZE)
        ]
        return SampledEpisode(episode_dir, indices, sheets)
    finally:
        for capture in captures.values():
            capture.release()


def _load_example_steps(example_dir: Path) -> list[int]:
    for name in ("keyframes.json", "episode_info.json", "recovery_context.json"):
        path = example_dir / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        steps = payload.get("keyframe_steps")
        if steps is None:
            steps = payload.get("info", {}).get("keyframe_steps")
        if steps is None:
            steps = payload.get("expert_episode_info", {}).get("keyframe_steps")
        if steps is not None:
            return [int(step) for step in steps]
    raise ValueError(f"No keyframe_steps found in example episode {example_dir}")


def _sample_ids_for_steps(sampled: SampledEpisode, steps: Sequence[int]) -> list[int]:
    return [min(range(len(sampled.timesteps)), key=lambda i: abs(sampled.timesteps[i] - int(step))) for step in steps]


def _parse_example_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Example must be TASK=EPISODE_DIR")
    task, path = value.split("=", 1)
    return task, Path(path)


def build_prompt(task: str, task_description: str, keyframe_definitions: str, keyframe_count: int, examples: list[dict]) -> str:
    example_text = []
    for i, example in enumerate(examples, start=1):
        example_text.append(
            f"Example {i} has the same/similar task. Its four contact sheets show samples 0-127 in order. "
            f"Its author-labeled keyframe sample indices are {example['sample_ids']} "
            f"(original action timesteps {example['keyframe_steps']})."
        )
    return f"""You are an expert robot-video keyframe annotator. Follow the task instruction and the task-specific keyframe definition.\n
Task: {task}\nTask instruction: {task_description}\nTask-specific keyframe definition: {keyframe_definitions}\n
Each episode is represented by four contact sheets. Together they show 128 uniformly sampled timesteps in chronological order. Every tile is a synchronized multi-view observation and is labeled with a sample index and original action timestep.\n
{chr(10).join(example_text)}\n
        Annotate the corrected target episode shown last. Select exactly {keyframe_count} keyframe sample indices, matching the task instruction, task-specific author definition, and examples. Identify task-critical state transitions and transient evidence, and choose representative frames where the evidence is clear. Keep the indices unique and strictly ordered.\n
Return JSON only, exactly in this schema: {{"keyframe_sample_indices": [int, ...]}}. Return exactly {keyframe_count} indices in [0, 127]. No explanation or markdown."""


def _extract_json(text: str) -> dict:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("Gemini response did not contain a JSON object")
    return json.loads(match.group(0))


def _gemini_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == "GEMINI_API_KEY":
            return value.strip().strip("\"'")
    return None


def annotate(args) -> dict:
    from google import genai

    api_key = _gemini_api_key()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment or load it from your local .env file")
    target_dir = Path(args.corrected_episode).resolve()
    target = sample_episode(target_dir)
    examples = []
    content = []
    for task, example_dir in args.example:
        if task != args.task:
            continue
        episode = sample_episode(example_dir.resolve())
        steps = _load_example_steps(example_dir.resolve())
        examples.append({"sample_ids": _sample_ids_for_steps(episode, steps), "keyframe_steps": steps, "sheets": episode.sheets})
    if not examples:
        raise ValueError(f"No few-shot examples supplied for task {args.task}")
    content.append(build_prompt(args.task, args.task_description, args.keyframe_definitions, args.keyframe_count, examples))
    for index, example in enumerate(examples, start=1):
        content.append(
            f"Author-labeled example {index}: for its 128 samples, label only these indices as keyframes; all other samples are not keyframes: {example['sample_ids']}."
        )
        content.extend(example["sheets"])
    content.append("Corrected target episode. Label this episode only.")
    content.extend(target.sheets)
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=args.model, contents=content)
    result = _extract_json(response.text or "")
    sample_ids = [int(index) for index in result.get("keyframe_sample_indices", [])]
    if (len(sample_ids) != args.keyframe_count
            or sample_ids != sorted(set(sample_ids))
            or any(not 0 <= index < SAMPLE_COUNT for index in sample_ids)):
        raise ValueError(f"Invalid author-style sample indices: {sample_ids}")
    keyframe_steps = [int(target.timesteps[index]) for index in sample_ids]
    output = {
        "task": args.task,
        "condition": "paper_style_author_examples",
        "model": args.model,
        "sampling": "uniform",
        "sample_count": SAMPLE_COUNT,
        "source_action_steps": target.timesteps,
        "keyframe_sample_indices": sample_ids,
        "keyframe_steps": keyframe_steps,
        "few_shot_examples": [str(path) for task, path in args.example if task == args.task],
        "raw_response": response.text,
    }
    output_path = Path(args.output) if args.output else target_dir / "keyframes_author_style.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected-episode", required=True, help="Episode directory containing views/*.mp4 or video.mp4")
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-description", required=True)
    parser.add_argument("--keyframe-definitions", required=True, help="Task-specific event definitions, derived from the benchmark/paper")
    parser.add_argument("--keyframe-count", type=int, required=True)
    parser.add_argument("--example", action="append", type=_parse_example_spec, default=[], help="Repeat TASK=EPISODE_DIR for 2-3 annotated examples")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = annotate(args)
    print(json.dumps({key: result[key] for key in ("task", "keyframe_sample_indices", "keyframe_steps")}, indent=2))


if __name__ == "__main__":
    main()

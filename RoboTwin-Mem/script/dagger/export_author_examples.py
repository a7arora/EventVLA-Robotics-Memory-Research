#!/usr/bin/env python3
"""Export author-annotated HDF5 demonstrations as synchronized few-shot videos."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def decode_rgb(encoded) -> np.ndarray:
    with Image.open(io.BytesIO(bytes(encoded))) as image:
        array = np.asarray(image.convert("RGB"))
    # Existing RoboTwin HDF5 conversion stores BGR-encoded frames.
    return array[..., ::-1].copy()


def _episode_dirs(task_dir: Path):
    for candidate in sorted(task_dir.glob("episode_*")):
        try:
            episode_id = int(candidate.name.split("_")[-1])
        except ValueError:
            continue
        hdf5_path = candidate / f"episode_{episode_id}.hdf5"
        info_path = candidate / "episode_info.json"
        if hdf5_path.exists() and info_path.exists():
            yield episode_id, candidate, hdf5_path, info_path


def export_episode(episode_id: int, episode_dir: Path, hdf5_path: Path, info_path: Path, output_dir: Path, fps: int):
    import cv2

    info = json.loads(info_path.read_text(encoding="utf-8"))
    keyframe_steps = [int(step) for step in info.get("keyframe_steps", [])]
    if not keyframe_steps:
        raise ValueError(f"Episode {episode_id} has no author keyframe_steps")
    target_dir = output_dir / f"episode_{episode_id:04d}"
    view_dir = target_dir / "views"
    view_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf5_path, "r") as h5:
        image_group = h5["observations/images"]
        image_keys = sorted(image_group.keys())
        if not image_keys:
            raise ValueError(f"No camera image streams in {hdf5_path}")
        for camera in image_keys:
            dataset = image_group[camera]
            output_path = view_dir / f"{camera}.mp4"
            first = decode_rgb(dataset[0])
            height, width = first.shape[:2]
            writer = cv2.VideoWriter(
                str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create {output_path}")
            writer.write(cv2.cvtColor(first, cv2.COLOR_RGB2BGR))
            for index in range(1, len(dataset)):
                frame = decode_rgb(dataset[index])
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
    (target_dir / "keyframes.json").write_text(
        json.dumps({"keyframe_steps": keyframe_steps, "source_episode": episode_id}, indent=2),
        encoding="utf-8",
    )
    return target_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, required=True, help="Root containing TASK-demo_clean-50/episode_N")
    parser.add_argument("--task", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--exclude-episodes", type=int, nargs="*", default=[])
    args = parser.parse_args()
    task_dir = args.processed_root / f"{args.task}-demo_clean-50"
    if not task_dir.exists():
        raise FileNotFoundError(task_dir)
    candidates = [entry for entry in _episode_dirs(task_dir) if entry[0] not in set(args.exclude_episodes)]
    exported = []
    for episode_id, episode_dir, hdf5_path, info_path in candidates:
        try:
            exported.append(str(export_episode(episode_id, episode_dir, hdf5_path, info_path, args.output_dir, args.fps)))
        except ValueError:
            continue
        if len(exported) >= args.count:
            break
    if len(exported) < args.count:
        raise RuntimeError(f"Only exported {len(exported)} labeled demos for {args.task}; requested {args.count}")
    print(json.dumps({"task": args.task, "examples": exported}, indent=2))


if __name__ == "__main__":
    main()

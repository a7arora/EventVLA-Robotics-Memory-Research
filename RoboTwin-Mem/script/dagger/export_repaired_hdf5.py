#!/usr/bin/env python3
"""Convert one stitched recovery episode into the RoboTwin raw HDF5 layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np


CAMERA_MAP = {
    "cam_high": "head_camera",
    "cam_left_wrist": "left_camera",
    "cam_right_wrist": "right_camera",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_video(path: Path, expected: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) != expected:
        raise ValueError(f"{path}: video has {len(frames)} frames, expected {expected}")
    return np.asarray(frames, dtype=np.uint8)


def export_episode(episode_dir: Path, output_root: Path, keyframes_path: Path, task: str, episode_index: int = 0) -> Path:
    actions = read_jsonl(episode_dir / "actions.jsonl")
    observations = read_jsonl(episode_dir / "observations.jsonl")
    if len(actions) != len(observations) or not actions:
        raise ValueError("Actions and observations must contain the same non-zero number of rows")
    if [int(row["timestep"]) for row in actions] != list(range(len(actions))):
        raise ValueError("Stitched action log must be reindexed contiguously from timestep 0")
    if [int(row["timestep"]) for row in observations] != list(range(len(observations))):
        raise ValueError("Stitched observation log must be reindexed contiguously from timestep 0")

    state = np.asarray([row["state"] for row in observations], dtype=np.float32)
    action = np.asarray([row["action"] for row in actions], dtype=np.float32)
    if state.shape != action.shape:
        raise ValueError(f"State/action shape mismatch: {state.shape} vs {action.shape}")
    if state.shape[1] != 14:
        raise ValueError(f"Expected 14D bimanual state/action vectors, got {state.shape[1]}")

    keyframes = json.loads(keyframes_path.read_text(encoding="utf-8"))
    keyframe_steps = sorted({int(step) for step in keyframes["keyframe_steps"]})
    if any(step < 0 or step >= len(actions) for step in keyframe_steps):
        raise ValueError("Keyframe timestep is outside the stitched trajectory")

    episode_dir_out = output_root / f"episode_{episode_index}"
    episode_dir_out.mkdir(parents=True, exist_ok=True)
    hdf5_path = episode_dir_out / f"episode_{episode_index}.hdf5"
    with h5py.File(hdf5_path, "w") as h5:
        h5.create_dataset("/observations/qpos", data=state, compression="gzip")
        h5.create_dataset("/action", data=action, compression="gzip")
        image_group = h5.create_group("/observations/images")
        for target_camera, source_camera in CAMERA_MAP.items():
            video_path = episode_dir / "views" / f"{source_camera}.mp4"
            frames = read_video(video_path, len(actions))
            image_group.create_dataset(target_camera, data=frames, compression="gzip")

    instruction = str(observations[0].get("instruction", task))
    (episode_dir_out / "instructions.json").write_text(
        json.dumps({"instructions": [instruction]}, indent=2), encoding="utf-8"
    )
    metadata = {
        "episode_index": int(episode_index),
        "task": task,
        "keyframe_steps": keyframe_steps,
        "total_steps": len(actions),
        "source_episode": str(episode_dir),
        "annotation_source": keyframes.get("condition"),
    }
    (episode_dir_out / "episode_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return hdf5_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--keyframes", type=Path, required=True)
    parser.add_argument("--episode-index", type=int, default=0)
    args = parser.parse_args()
    print(export_episode(args.episode_dir.resolve(), args.output_root.resolve(), args.keyframes.resolve(), args.task, args.episode_index))


if __name__ == "__main__":
    main()

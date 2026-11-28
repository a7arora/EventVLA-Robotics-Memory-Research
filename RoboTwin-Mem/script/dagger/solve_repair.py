#!/usr/bin/env python3
"""Replay to a selected 50-action plan boundary, solve, and save a stitched episode."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from oracle_recovery import RecoveryNotPossible, recover
from replay import restore_at_anchor


CAMERAS = ("head_camera", "left_camera", "right_camera")


def _jsonl_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _start_encoder(path: Path, image: np.ndarray, fps: int = 10):
    height, width = image.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))


def _write_stitched_video(prefix_path: Path, suffix_path: Path, output_path: Path, prefix_frames: int):
    prefix = cv2.VideoCapture(str(prefix_path))
    suffix = cv2.VideoCapture(str(suffix_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    writer = None
    try:
        sources = ((prefix, prefix_frames), (suffix, None))
        for capture, limit in sources:
            written = 0
            while limit is None or written < limit:
                ok, frame = capture.read()
                if not ok:
                    if limit is not None and written < limit:
                        raise ValueError(f"Video ended at {written}, expected {limit}: {capture}")
                    break
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
                writer.write(frame)
                written += 1
                count += 1
    finally:
        prefix.release()
        suffix.release()
        if writer is not None:
            writer.release()
    if count == 0:
        raise ValueError(f"No frames written to {output_path}")
    return count


def solve_episode(episode_dir: Path, expected_horizon: int = 50) -> dict:
    mistake_path = episode_dir / "first_mistake.json"
    mistake = json.loads(mistake_path.read_text(encoding="utf-8"))
    anchor = int(mistake["recovery_anchor_step"])
    if int(mistake.get("recovery_plan_action_count", expected_horizon)) != expected_horizon:
        raise ValueError("Selected recovery plan does not match the configured action horizon")
    corrected_dir = episode_dir / "corrected"
    if corrected_dir.exists():
        shutil.rmtree(corrected_dir)
    corrected_dir.mkdir(parents=True)

    env = restore_at_anchor(episode_dir, anchor)
    replay_state_max_abs_delta = float(env._dagger_replay_state_max_abs_delta)
    temp_root = Path(tempfile.mkdtemp(prefix="robotwin_dagger_suffix_"))
    suffix_rows = []
    writers = {}
    try:
        env.save_data = True
        env.save_dir = str(temp_root)
        env.save_freq = 1
        env.data_type["rgb"] = True
        env.data_type["qpos"] = True
        obs0 = env.get_obs()
        for camera in CAMERAS:
            frame = np.asarray(obs0["observation"][camera]["rgb"], dtype=np.uint8)
            writers[camera] = _start_encoder(corrected_dir / "suffix_views" / f"{camera}.mp4", frame)

        original_take_picture = env._take_picture

        def capture_solver_frame():
            old_index = int(env.FRAME_IDX)
            original_take_picture()
            if int(env.FRAME_IDX) == old_index:
                return
            observation = env.now_obs
            step = len(suffix_rows)
            state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32).reshape(-1)
            instruction = str(env.get_instruction())
            suffix_rows.append({
                "timestep": step,
                "state": state.tolist(),
                "action": state.tolist(),
                "instruction": instruction,
            })
            for camera, writer in writers.items():
                writer.write(np.asarray(observation["observation"][camera]["rgb"], dtype=np.uint8)[..., ::-1])

        env._take_picture = capture_solver_frame
        success = recover(env, str(json.loads((episode_dir / "recovery_context.json").read_text(encoding="utf-8"))["task"]))
        if not success:
            raise RecoveryNotPossible("task success predicate was false after solver continuation")
    finally:
        for writer in writers.values():
            writer.release()
        env.close_env()
        shutil.rmtree(temp_root, ignore_errors=True)

    if not suffix_rows:
        raise RecoveryNotPossible("solver produced no recordable robot motion")

    prefix_actions = _jsonl_rows(episode_dir / "actions.jsonl")[:anchor]
    prefix_observations = _jsonl_rows(episode_dir / "observations.jsonl")[:anchor]
    if len(prefix_actions) != anchor or len(prefix_observations) != anchor:
        raise ValueError("Failed rollout logs do not contain the complete prefix through the recovery anchor")
    actions = []
    observations = []
    for rows, output in ((prefix_actions, actions), (prefix_observations, observations)):
        for row in rows:
            output.append({**row, "timestep": len(output)})
    for row in suffix_rows:
        timestep = len(actions)
        actions.append({"timestep": timestep, "action_type": "qpos", "action": row["action"]})
        observations.append({"timestep": timestep, "state": row["state"], "instruction": row["instruction"]})

    (corrected_dir / "actions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in actions), encoding="utf-8")
    (corrected_dir / "observations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in observations), encoding="utf-8")
    video_counts = {}
    for camera in CAMERAS:
        video_counts[camera] = _write_stitched_video(
            episode_dir / "views" / f"{camera}.mp4",
            corrected_dir / "suffix_views" / f"{camera}.mp4",
            corrected_dir / "views" / f"{camera}.mp4",
            prefix_frames=anchor,
        )
    shutil.rmtree(corrected_dir / "suffix_views")
    if len(set(video_counts.values())) != 1 or next(iter(video_counts.values())) != len(actions):
        raise ValueError(f"Stitched video/action lengths mismatch: videos={video_counts}, actions={len(actions)}")
    context = json.loads((episode_dir / "recovery_context.json").read_text(encoding="utf-8"))
    corrected_context = {
        **context,
        "recovery_anchor_step": anchor,
        "recovery_source_episode": str(episode_dir),
        "repair_success": True,
        "replay_state_max_abs_delta": replay_state_max_abs_delta,
        "total_steps": len(actions),
        "author_keyframe_count": len(context.get("expert_episode_info", {}).get("keyframe_steps", [])),
    }
    (corrected_dir / "recovery_context.json").write_text(json.dumps(corrected_context, indent=2), encoding="utf-8")
    return corrected_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--action-horizon", type=int, default=50)
    args = parser.parse_args()
    result = solve_episode(args.episode_dir.resolve(), args.action_horizon)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Recreate a failed RoboTwin-Mem rollout and return the live env at a saved anchor."""

from __future__ import annotations

import importlib
import json
from pathlib import Path


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _environment_from_context(context: dict):
    task = str(context["task"])
    module = importlib.import_module(f"envs.{task}")
    env_cls = getattr(module, task)
    env = env_cls()
    setup = dict(context.get("setup", {}))
    for key in ("seed", "now_ep_num", "is_test", "eval_video_save_dir", "eval_video_log", "log_file"):
        setup.pop(key, None)
    setup["render_freq"] = 0
    setup["save_data"] = False
    setup["eval_mode"] = True
    setup["eval_video_save_dir"] = None
    env.setup_demo(
        now_ep_num=int(context.get("now_ep_num", context.get("rollout", 0))),
        seed=int(context["seed"]),
        is_test=True,
        **setup,
    )
    env.set_instruction(instruction=context["instruction"])
    return env


def restore_at_anchor(episode_dir: Path, anchor_step: int):
    """Replay actions [0, anchor_step) and return the reconstructed env."""
    context = json.loads((episode_dir / "recovery_context.json").read_text(encoding="utf-8"))
    actions = list(_read_jsonl(episode_dir / "actions.jsonl"))
    observations = list(_read_jsonl(episode_dir / "observations.jsonl"))
    env = _environment_from_context(context)
    executed = 0
    for record in actions:
        step = int(record["timestep"])
        if step >= int(anchor_step):
            break
        if step != executed:
            env.close_env()
            raise ValueError(f"Action log is not contiguous at step {executed}; next row is {step}")
        env.get_obs()
        env.take_action(record["action"], action_type=record.get("action_type", "qpos"))
        executed += 1
        if env.eval_success:
            env.close_env()
            raise RuntimeError(f"Seed/action replay succeeded before requested failure anchor {anchor_step}")
    if executed != int(anchor_step):
        env.close_env()
        raise ValueError(f"Could only replay {executed} actions before requested anchor {anchor_step}")
    if int(anchor_step) >= len(observations):
        env.close_env()
        raise ValueError(f"No recorded observation exists at recovery anchor {anchor_step}")
    replay_state = env.get_obs().get("joint_action", {}).get("vector", [])
    recorded_state = observations[int(anchor_step)].get("state", [])
    if len(replay_state) != len(recorded_state) or not replay_state:
        env.close_env()
        raise ValueError("Could not compare replayed and recorded robot joint states at the anchor")
    max_delta = max(abs(float(actual) - float(expected)) for actual, expected in zip(replay_state, recorded_state))
    if max_delta > 0.15:
        env.close_env()
        raise RuntimeError(f"Replay diverged from recorded robot state at anchor (max joint delta {max_delta:.4f})")
    env._dagger_replay_state_max_abs_delta = max_delta
    return env

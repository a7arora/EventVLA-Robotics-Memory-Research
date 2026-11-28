#!/usr/bin/env python3
"""Run repair, enabled keyframe-label conditions, fine-tuning, and matched evals.

The baseline evaluation is launched by run_dagger_experiment.sh. This script
consumes that evaluation's artifacts and orchestrates the remaining stages.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVENTVLA = ROOT / "EventVLA"
ROBOTWIN = ROOT / "RoboTwin-Mem"
TASK_SPECS = json.loads((HERE / "task_specs.json").read_text(encoding="utf-8"))
AUTHOR_CONDITION = "paper_style_author_examples"
BASE_CONDITIONS = ("corrected_only", "failure_aware")


def run(command: list[str], *, cwd: Path, env: dict | None = None) -> None:
    print("[dagger]", shlex.join([str(part) for part in command]), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _token_cost(usage: dict, input_price: float, output_price: float) -> float | None:
    prompt_tokens = usage.get("prompt_token_count")
    if prompt_tokens is None:
        return None
    prompt_tokens = int(prompt_tokens)
    cached = int(usage.get("cached_content_token_count", 0) or 0)
    output_tokens = usage.get("candidates_token_count")
    if output_tokens is None:
        total_tokens = usage.get("total_token_count")
        if total_tokens is None:
            return None
        output_tokens = max(0, int(total_tokens) - prompt_tokens)
    else:
        output_tokens = int(output_tokens) + int(usage.get("thoughts_token_count", 0) or 0)
    # Gemini 3.1 Pro standard pricing changes above a 200k-token prompt.
    cached_price = 0.2
    if prompt_tokens > 200_000:
        input_price, output_price = input_price * 2, output_price * 1.5
        cached_price = 0.4
    return (
        max(0, prompt_tokens - cached) * input_price / 1_000_000
        + cached * cached_price / 1_000_000
        + output_tokens * output_price / 1_000_000
    )


def _action_duration_seconds(episode: Path) -> float:
    actions = episode / "actions.jsonl"
    if not actions.exists():
        return 0.0
    return sum(bool(line.strip()) for line in actions.read_text(encoding="utf-8").splitlines()) / 10.0


def collect_gemini_costs(eval_root: Path, tasks: list[str], sample_limit: int,
                        input_price: float, output_price: float,
                        video_tokens_per_second: float) -> dict:
    """Read exact API token usage when available; otherwise estimate video input only."""
    failures_by_task: Counter = Counter()
    selected_by_task: dict[str, list[Path]] = {}
    for episode, meta in failed_rollouts(eval_root):
        task = str(meta.get("task", episode.parent.name))
        if task not in tasks:
            continue
        failures_by_task[task] += 1
        selected = selected_by_task.setdefault(task, [])
        if len(selected) < sample_limit:
            selected.append(episode)

    phase_sample_cost: Counter = Counter()
    phase_exact_count: Counter = Counter()
    phase_fallback_count: Counter = Counter()
    task_sample_cost: dict[str, float] = Counter()
    task_sampled_counts: Counter = Counter()
    for task, episodes in selected_by_task.items():
        task_sampled_counts[task] = len(episodes)
        for episode in episodes:
            specs = [
                ("failure_localization", episode / "first_mistake.json", _action_duration_seconds(episode)),
                ("corrected_only", episode / "corrected" / "keyframes_corrected_only.json", None),
                ("failure_aware", episode / "corrected" / "keyframes_failure_aware.json", None),
            ]
            for phase, path, video_seconds in specs:
                if not path.exists():
                    continue
                payload = read_json(path)
                usage = payload.get("api_usage") or {}
                exact_cost = _token_cost(usage, input_price, output_price) if usage else None
                if exact_cost is not None:
                    cost = exact_cost
                    phase_exact_count[phase] += 1
                else:
                    if phase == "corrected_only":
                        video_seconds = float(payload.get("video_duration_seconds", 0.0) or 0.0)
                    elif phase == "failure_aware":
                        video_seconds = (
                            _action_duration_seconds(episode)
                            + float(payload.get("video_duration_seconds", 0.0) or 0.0)
                        )
                    # Static Gemini video input is approximately 258 tokens per second
                    # at 1 fps. This deliberately omits text and generated tokens.
                    cost = max(0.0, float(video_seconds or 0.0)) * video_tokens_per_second * input_price / 1_000_000
                    phase_fallback_count[phase] += 1
                phase_sample_cost[phase] += cost
                task_sample_cost[task] += cost

    projected_by_task = {}
    for task in tasks:
        sample_n = task_sampled_counts.get(task, 0)
        factor = failures_by_task.get(task, 0) / sample_n if sample_n else None
        projected_by_task[task] = {
            "failed_rollouts": failures_by_task.get(task, 0),
            "sampled_rollouts": sample_n,
            "sampled_api_cost": task_sample_cost.get(task, 0.0),
            "projected_api_cost": task_sample_cost.get(task, 0.0) * factor if factor is not None else None,
        }
    sample_total = sum(phase_sample_cost.values())
    projected_total = sum(row["projected_api_cost"] or 0.0 for row in projected_by_task.values())
    phase_projection = {}
    for phase, sample_cost in phase_sample_cost.items():
        projected = 0.0
        for task, episodes in selected_by_task.items():
            sample_phase_cost = 0.0
            for episode in episodes:
                phase_path = {
                    "failure_localization": episode / "first_mistake.json",
                    "corrected_only": episode / "corrected" / "keyframes_corrected_only.json",
                    "failure_aware": episode / "corrected" / "keyframes_failure_aware.json",
                }[phase]
                if not phase_path.exists():
                    continue
                payload = read_json(phase_path)
                usage = payload.get("api_usage") or {}
                exact = _token_cost(usage, input_price, output_price) if usage else None
                if exact is not None:
                    sample_phase_cost += exact
                elif phase == "failure_localization":
                    sample_phase_cost += _action_duration_seconds(episode) * video_tokens_per_second * input_price / 1_000_000
                elif phase == "corrected_only":
                    sample_phase_cost += float(payload.get("video_duration_seconds", 0.0) or 0.0) * video_tokens_per_second * input_price / 1_000_000
                else:
                    seconds = _action_duration_seconds(episode) + float(payload.get("video_duration_seconds", 0.0) or 0.0)
                    sample_phase_cost += seconds * video_tokens_per_second * input_price / 1_000_000
            sample_n = task_sampled_counts.get(task, 0)
            if sample_n:
                projected += sample_phase_cost * failures_by_task.get(task, 0) / sample_n
        phase_projection[phase] = {
            "sampled_api_cost": sample_cost,
            "projected_api_cost": projected,
            "exact_usage_calls": phase_exact_count.get(phase, 0),
            "video_only_fallback_calls": phase_fallback_count.get(phase, 0),
        }
    return {
        "model": "gemini-3.1-pro-preview",
        "pricing_tier": "standard, paid-tier token prices",
        "input_usd_per_million_tokens": input_price,
        "output_usd_per_million_tokens": output_price,
        "fallback_video_tokens_per_second": video_tokens_per_second,
        "sampled_api_cost": sample_total,
        "projected_api_cost_for_all_initial_failures": projected_total,
        "phase_costs": phase_projection,
        "task_projection": projected_by_task,
        "fallback_note": "When usage metadata was absent, this counts video input tokens only and omits text prompts and generated/thinking tokens, so it is a lower bound.",
    }


def append_review(review_path: Path, episode: Path, task: str, stage: str, error: Exception | str) -> None:
    record = {"task": task, "episode": str(episode), "stage": stage, "reason": str(error)}
    review_path.parent.mkdir(parents=True, exist_ok=True)
    with review_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    (episode / "review.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def failed_rollouts(eval_root: Path):
    for result_path in sorted(eval_root.glob("**/rollout.json")):
        meta = read_json(result_path)
        if meta.get("success") is False or meta.get("result") == "failure":
            yield result_path.parent, meta


def author_keyframe_count(context: dict, task: str) -> int:
    expert_info = context.get("expert_episode_info", {})
    steps = expert_info.get("keyframe_steps")
    if steps is None:
        steps = expert_info.get("info", {}).get("keyframe_steps")
    if isinstance(steps, (tuple, list)) and steps:
        return len(steps)
    configured = TASK_SPECS[task].get("keyframe_count")
    if configured is not None:
        return int(configured)
    raise ValueError(f"No author keyframe count is available for variable-count task {task}")


def do_localize(eval_root: Path, python: str, model: str, confidence: float, horizon: int,
                review: Path, tasks: list[str], max_failures_per_task: int | None,
                summary_output: Path | None = None) -> dict:
    command = [python, HERE / "analyze_failures.py", eval_root, "--model", model,
         "--confidence-threshold", str(confidence), "--action-horizon", str(horizon),
         "--review-file", review, "--tasks", *tasks]
    if max_failures_per_task is not None:
        command.extend(["--max-failures-per-task", str(max_failures_per_task)])
    if summary_output is not None:
        command.extend(["--summary-output", summary_output])
    run(command, cwd=ROBOTWIN)
    return read_json(summary_output if summary_output is not None else eval_root / "dagger_failure_analysis.json")


def process_repairs(eval_root: Path, out_root: Path, python: str, model: str, horizon: int,
                    processed_root: Path | None, review: Path, tasks: list[str],
                    conditions: tuple[str, ...],
                    max_failures_per_task: int | None = None) -> tuple[dict[str, list[Path]], Counter]:
    examples: dict[str, list[Path]] = {}
    if AUTHOR_CONDITION in conditions:
        if processed_root is None:
            raise ValueError("--include-author-examples requires --processed-root")
        example_root = out_root / "author_examples"
        for task in tasks:
            task_out = example_root / task
            if not task_out.exists():
                run([python, HERE / "export_author_examples.py", "--processed-root", processed_root,
                     "--task", task, "--output-dir", task_out, "--count", "3"], cwd=ROBOTWIN)
            examples[task] = sorted(task_out.glob("episode_*"))
            if len(examples[task]) < 3:
                raise RuntimeError(f"Need 3 author-labeled examples for {task}; found {len(examples[task])} in {task_out}")

    accepted = {condition: [] for condition in conditions}
    counts: Counter = Counter()
    failures = [(ep, meta) for ep, meta in failed_rollouts(eval_root)
                if str(meta.get("task", ep.parent.name)) in tasks]
    if max_failures_per_task is not None:
        selected, seen = [], Counter()
        for episode, meta in failures:
            task = str(meta.get("task", episode.parent.name))
            if seen[task] < max_failures_per_task:
                selected.append((episode, meta))
                seen[task] += 1
        failures = selected
    for episode, rollout in failures:
        task = str(rollout.get("task", episode.parent.name))
        counts[f"failed:{task}"] += 1
        mistake_path = episode / "first_mistake.json"
        if not mistake_path.exists():
            append_review(review, episode, task, "localization", "first_mistake.json is missing after failure analysis")
            continue
        mistake = read_json(mistake_path)
        if mistake.get("review_reason") or mistake.get("recovery_anchor_step") is None:
            # analyze_failures already recorded this one in the review ledger.
            continue
        corrected = episode / "corrected"
        try:
            if not (corrected / "recovery_context.json").exists():
                run([python, HERE / "solve_repair.py", episode, "--action-horizon", str(horizon)], cwd=ROBOTWIN)
        except Exception as error:
            append_review(review, episode, task, "repair", error)
            continue

        for condition in conditions:
            output = corrected / f"keyframes_{condition}.json"
            if output.exists():
                accepted[condition].append(episode)
                continue
            command = [python, HERE / "label_conditions.py", "--condition", condition,
                       "--corrected-episode", corrected, "--task", task,
                       "--task-description", TASK_SPECS[task]["description"],
                       "--keyframe-definition", TASK_SPECS[task]["keyframe_definition"],
                       "--success-conditions", TASK_SPECS[task]["success_conditions"],
                       "--anchor-step", str(mistake["recovery_anchor_step"]),
                       "--model", model, "--output", output]
            if condition == AUTHOR_CONDITION:
                try:
                    count = author_keyframe_count(read_json(corrected / "recovery_context.json"), task)
                except Exception as error:
                    append_review(review, episode, task, "keyframe_label:paper_style_author_examples", error)
                    continue
                command.extend(["--keyframe-count", str(count)])
            if condition == "failure_aware":
                command.extend(["--failed-episode", episode])
            if condition == AUTHOR_CONDITION:
                for example in examples[task]:
                    command.extend(["--example", f"{task}={example}"])
            try:
                run(command, cwd=ROBOTWIN)
                accepted[condition].append(episode)
            except Exception as error:
                append_review(review, episode, task, f"keyframe_label:{condition}", error)
    return accepted, counts


def convert_condition(condition: str, accepted: list[Path], out_root: Path, python: str,
                       lerobot_root: Path, review: Path) -> tuple[list[dict], list[Path]]:
    raw_root = out_root / "raw_hdf5" / condition
    datasets = []
    valid_episodes: list[Path] = []
    by_task: dict[str, list[Path]] = {}
    for episode in accepted:
        task = str(read_json(episode / "recovery_context.json")["task"])
        by_task.setdefault(task, []).append(episode)
    for task, episodes in sorted(by_task.items()):
        task_raw = raw_root / task
        task_episodes = []
        for episode in episodes:
            index = len(task_episodes)
            export_dir = task_raw / f"episode_{index}"
            h5 = export_dir / f"episode_{index}.hdf5"
            try:
                if not h5.exists():
                    run([python, HERE / "export_repaired_hdf5.py", episode / "corrected",
                         "--output-root", task_raw, "--task", task,
                         "--keyframes", episode / "corrected" / f"keyframes_{condition}.json",
                         "--episode-index", str(index)], cwd=ROBOTWIN)
            except Exception as error:
                import shutil
                shutil.rmtree(export_dir, ignore_errors=True)
                append_review(review, episode, task, f"dataset_export:{condition}", error)
                continue
            task_episodes.append(episode)
        if not task_episodes:
            continue
        valid_episodes.extend(task_episodes)
        repo_id = f"dagger_{condition}_{task}"
        if lerobot_root.joinpath(repo_id).exists():
            import shutil
            shutil.rmtree(lerobot_root / repo_id)
        env = dict(os.environ)
        env["HF_LEROBOT_HOME"] = str(lerobot_root)
        run([python, ROBOTWIN / "policy/GO1/scripts/convert_aloha_data_to_lerobot_robotwin.py",
             "--raw-dir", task_raw, "--repo-id", repo_id, "--task", task], cwd=ROBOTWIN, env=env)
        # LeRobotMixtureDataset normalizes these weights. Weight each task by
        # its number of accepted repairs so draws reflect the fixed failure set.
        datasets.append({
            "path": str(lerobot_root / repo_id),
            "weight": len(task_episodes),
            "robot_type": "robotwin_mem",
        })
    return datasets, valid_episodes


def checkpoint_for(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("**/pytorch_model.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        candidates = sorted(run_dir.glob("**/model.safetensors"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No model checkpoint found under {run_dir}")
    return candidates[-1]


def task_metrics(eval_root: Path, tasks: list[str] | None = None) -> dict:
    result = {}
    total_successes = 0
    total_rollouts = 0
    for task in (tasks or list(TASK_SPECS)):
        rolls = [read_json(path) for path in (eval_root / task).glob("**/rollout.json")]
        successes = sum(bool(row.get("success")) for row in rolls)
        count = len(rolls)
        result[task] = {"successes": successes, "rollouts": count,
                        "accuracy": successes / count if count else None}
        total_successes += successes
        total_rollouts += count
    return {"tasks": result, "overall": {
        "successes": total_successes,
        "rollouts": total_rollouts,
        "accuracy": total_successes / total_rollouts if total_rollouts else None,
    }}


def write_eval_config(template: Path, dest: Path, checkpoint: Path, seed: int, tasks: list[str]) -> None:
    text = template.read_text(encoding="utf-8")
    import re
    task_block = "TASKS=(\n" + "".join(f'  "{task}"\n' for task in tasks) + ")"
    text, n = re.subn(r"^TASKS=\(.*?^\)", task_block, text, flags=re.M | re.S)
    if n == 0:
        text += "\n" + task_block + "\n"
    for index in range(1, 9):
        text, n = re.subn(rf"^WEIGHT_TASK{index}=.*$", f'WEIGHT_TASK{index}="{checkpoint}"', text, flags=re.M)
        if n == 0:
            text += f'\nWEIGHT_TASK{index}="{checkpoint}"\n'
    text, n = re.subn(r"^SEED=.*$", f"SEED={int(seed)}", text, flags=re.M)
    if n == 0:
        text += f"\nSEED={int(seed)}\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")


def evaluate_models(eval_script: Path, template: Path, eval_python: str, checkpoints: dict[str, Path],
                    out_root: Path, episodes: int, seed: int, eval_run_tag: str, tasks: list[str]) -> dict:
    results = {}
    for condition, checkpoint in checkpoints.items():
        config = out_root / "eval_configs" / f"{condition}.sh"
        write_eval_config(template, config, checkpoint, seed, tasks)
        tag = f"{eval_run_tag}_{condition}"
        env = dict(os.environ)
        env.update({"ROBOTWIN_EVAL_EPISODES": str(episodes), "RUN_TAG": tag,
                    "EVENTVLA_EVAL_RUN_ID": tag, "ROBOTWIN_MEM_PYTHON": eval_python,
                    "EVENTVLA_PYTHON": env.get("EVENTVLA_PYTHON", "python")})
        run(["bash", eval_script, config], cwd=EVENTVLA, env=env)
        task_root = ROBOTWIN / "eval_result" / tag
        results[condition] = {"checkpoint": str(checkpoint), "eval_run": str(task_root),
                              **task_metrics(task_root, tasks)}
    (out_root / "matched_evaluation_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_root", type=Path, help="Baseline eval_result/<RUN_TAG> produced by run_batch_eval.sh")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, help="Author demo_clean-50 HDF5 folders; needed only with --include-author-examples")
    parser.add_argument("--include-author-examples", action="store_true", help="Also run the paper-style author-example annotation/training condition")
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASK_SPECS), default=list(TASK_SPECS), help="Subset of task names to run (default: all eight)")
    parser.add_argument("--robotwin-python", default=sys.executable)
    parser.add_argument("--eventvla-python", required=True)
    parser.add_argument("--eval-config", type=Path, help="Task-subset eval config used for matched evaluation")
    parser.add_argument("--episodes", type=int, default=100, help="Matched rollout count per task/model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--model", default="gemini-3.1-pro-preview")
    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    parser.add_argument("--max-train-steps", type=int, default=10000)
    parser.add_argument("--benchmark-only", action="store_true",
                        help="Train both conditions briefly, write a cost projection, and skip matched evaluation")
    parser.add_argument("--benchmark-failures-per-task", type=int, default=2,
                        help="In benchmark mode, repair at most this many failed rollouts per task")
    parser.add_argument("--benchmark-train-steps", type=int, default=200,
                        help="Optimizer updates per condition in benchmark mode")
    parser.add_argument("--project-train-steps", type=int, default=10000,
                        help="Full-run update count used for benchmark cost projections")
    parser.add_argument("--gpu-hourly-rate", type=float,
                        default=float(os.environ.get("DAGGER_GPU_HOURLY_RATE", "0.69")),
                        help="Rental rate per GPU-hour; defaults to the shown A6000 pod rate")
    parser.add_argument("--gemini-input-price", type=float, default=2.0,
                        help="Gemini standard paid-tier input USD per million tokens (Gemini 3.1 Pro default: 2)")
    parser.add_argument("--gemini-output-price", type=float, default=12.0,
                        help="Gemini standard paid-tier output USD per million tokens (Gemini 3.1 Pro default: 12)")
    parser.add_argument("--gemini-video-tokens-per-second", type=float, default=258.0,
                        help="Fallback video token rate when API usage metadata is missing")
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument(
        "--per-device-batch-size", type=int,
        default=int(os.environ.get("DAGGER_PER_DEVICE_BATCH_SIZE", "4")),
    )
    parser.add_argument("--num-gpus", type=int, default=int(os.environ.get("DAGGER_NUM_GPUS", "1")))
    parser.add_argument("--config-yaml", type=Path, default=EVENTVLA / "examples/RoboTwin-Mem/train_files/eventvla_robotwin_mem.yaml")
    parser.add_argument("--base-vlm", required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--train-run-root", type=Path, default=EVENTVLA / "results/Checkpoints")
    args = parser.parse_args()
    eval_root, out_root = args.eval_root.resolve(), args.output_root.resolve()
    processed_root = args.processed_root.resolve() if args.processed_root else None
    tasks = list(dict.fromkeys(args.tasks))
    conditions = (*((AUTHOR_CONDITION,) if args.include_author_examples else ()), *BASE_CONDITIONS)
    if not eval_root.exists():
        raise FileNotFoundError(eval_root)
    if args.benchmark_only:
        if args.include_author_examples:
            raise ValueError("The cost benchmark covers the two default conditions only")
        if args.benchmark_failures_per_task < 1 or args.benchmark_train_steps < 1 or args.project_train_steps < 1:
            raise ValueError("Benchmark failure and step counts must all be positive")
        if min(args.gpu_hourly_rate, args.gemini_input_price, args.gemini_output_price,
               args.gemini_video_tokens_per_second) < 0:
            raise ValueError("GPU/API prices and video token rate cannot be negative")
    elif args.eval_config is None:
        raise ValueError("--eval-config is required for a full experiment run")
    out_root.mkdir(parents=True, exist_ok=True)
    review = out_root / "dagger_review.jsonl"
    if review.exists():
        review.unlink()
    failures_summary = do_localize(
        eval_root, args.robotwin_python, args.model, args.confidence_threshold,
        args.action_horizon, review, tasks,
        args.benchmark_failures_per_task if args.benchmark_only else None,
        out_root / "benchmark_failure_analysis.json" if args.benchmark_only else None,
    )
    accepted, counts = process_repairs(eval_root, out_root, args.robotwin_python, args.model,
                                       args.action_horizon, processed_root, review, tasks, conditions,
                                       args.benchmark_failures_per_task if args.benchmark_only else None)
    # Paired comparison: both keyframe-label conditions must train on the same
    # repaired episodes. If either annotator fails or abstains, exclude that
    # repair from both arms and retain the exclusion in the summary.
    paired_label_exclusions: dict[str, int] = {}
    if all(condition in accepted for condition in BASE_CONDITIONS):
        common_episodes = set(accepted[BASE_CONDITIONS[0]]) & set(accepted[BASE_CONDITIONS[1]])
        for condition in BASE_CONDITIONS:
            before = accepted[condition]
            accepted[condition] = [episode for episode in before if episode in common_episodes]
            paired_label_exclusions[condition] = len(before) - len(accepted[condition])
    lerobot_root = out_root / "lerobot"
    lerobot_root.mkdir(parents=True, exist_ok=True)
    checkpoints: dict[str, Path] = {}
    benchmark_results: dict[str, dict] = {}
    dataset_dirs: dict[str, list[Path]] = {}
    if args.num_gpus < 1:
        raise ValueError("--num-gpus must be at least 1")
    if args.global_batch_size < 1 or args.per_device_batch_size < 1:
        raise ValueError("Global and per-device batch sizes must be positive")
    micro_batch = args.num_gpus * args.per_device_batch_size
    if args.global_batch_size % micro_batch != 0:
        raise ValueError(
            "global batch must be divisible by num_gpus * per_device_batch_size; "
            f"got {args.global_batch_size} and {args.num_gpus} * {args.per_device_batch_size}"
        )
    gradient_accumulation_steps = args.global_batch_size // micro_batch
    updates = args.benchmark_train_steps if args.benchmark_only else args.max_train_steps
    for condition in conditions:
        dataset_dirs[condition], accepted[condition] = convert_condition(
            condition, accepted[condition], out_root, args.robotwin_python, lerobot_root, review
        )
        if not dataset_dirs[condition]:
            raise RuntimeError(f"No eligible repaired data for condition {condition}; see {review}")
        run_id = f"dagger_{condition}_{out_root.name}"
        additional_yaml = json.dumps(dataset_dirs[condition], separators=(",", ":"))
        env = dict(os.environ)
        env.update({"RUN_ID": run_id, "MAX_TRAIN_STEPS": str(updates),
                    "PRETRAINED_CHECKPOINT": str(args.initial_checkpoint.resolve()),
                    "DAGGER_ADDITIONAL_DATASETS": additional_yaml,
                    "INCLUDE_BASE_DATASETS": "false",
                    "WEIGHTED_DATASET_TRAJECTORY_SAMPLING": "true",
                    "BALANCE_TASK_STEP_COUNTS": "false",
                    "NUM_PROCESSES": str(args.num_gpus),
                    "PER_DEVICE_BATCH_SIZE": str(args.per_device_batch_size),
                    "GRADIENT_ACCUMULATION_STEPS": str(gradient_accumulation_steps),
                    "LR_WARMUP_STEPS": "1000",
                    "LR_BASE": "2.0e-05",
                    "LR_QWEN_VL_INTERFACE": "2.0e-05",
                    "LR_ACTION_MODEL": "2.0e-04",
                    "LR_KEYFRAME_HEAD": "2.0e-04",
                    "LR_MIN": "1.0e-06",
                    "KEYFRAME_SCHEDULE_WARMUP_STEPS": "0",
                    "KEYFRAME_SCHEDULE_TRANSITION_STEPS": "7000",
                    "KEYFRAME_SCHEDULE_TEACHER_PROB_START": "0.7",
                    "KEYFRAME_SCHEDULE_TEACHER_PROB_END": "0.0",
                    "RESET_STEP_COUNT_ON_PRETRAINED_CHECKPOINT": "true",
                    "CONFIG_YAML": str(args.config_yaml.resolve()), "BASE_VLM": args.base_vlm,
                    "ROBOTWIN_MEM_DATA_ROOT": os.environ.get("ROBOTWIN_MEM_DATA_ROOT", "/path/to/RoboTwin-Mem/lerobot_2.1"),
                    "RUN_ROOT_DIR": str(args.train_run_root.resolve())})
        train_script = EVENTVLA / "examples/RoboTwin-Mem/train_files/run_eventvla_train.sh"
        started = time.perf_counter()
        try:
            run(["bash", train_script, env["ROBOTWIN_MEM_DATA_ROOT"]], cwd=EVENTVLA, env=env)
        except subprocess.CalledProcessError as error:
            if not args.benchmark_only:
                raise
            benchmark_results[condition] = {
                "status": "training_failed",
                "return_code": error.returncode,
                "process_wall_seconds_before_failure": time.perf_counter() - started,
                "likely_memory_or_environment_failure": True,
            }
            print(f"[dagger] Benchmark training failed for {condition}; recording partial Gemini estimate and stopping GPU runs.", flush=True)
            break
        wall_seconds = time.perf_counter() - started
        run_dir = args.train_run_root.resolve() / run_id
        timing_path = run_dir / "training_timing.json"
        if args.benchmark_only:
            if not timing_path.exists():
                raise FileNotFoundError(f"Trainer did not write expected timing file: {timing_path}")
            timing = read_json(timing_path)
            loop_seconds = float(timing["training_loop_seconds"])
            seconds_per_update = float(timing["seconds_per_optimizer_update"])
            projected_loop_seconds = seconds_per_update * args.project_train_steps
            fixed_overhead_seconds = max(0.0, wall_seconds - loop_seconds)
            final_checkpoint_seconds = float(timing.get("final_checkpoint_seconds", 0.0) or 0.0)
            projected_periodic_checkpoint_seconds = (args.project_train_steps // 10000) * final_checkpoint_seconds
            projected_wall_seconds = (
                fixed_overhead_seconds + projected_loop_seconds + projected_periodic_checkpoint_seconds
            )
            benchmark_results[condition] = {
                "benchmark_updates": int(timing["optimizer_updates"]),
                "benchmark_gpu_loop_seconds": loop_seconds,
                "benchmark_process_wall_seconds": wall_seconds,
                "seconds_per_update": seconds_per_update,
                "projected_updates": args.project_train_steps,
                "projected_gpu_loop_hours": projected_loop_seconds / 3600,
                "measured_fixed_startup_and_save_hours": fixed_overhead_seconds / 3600,
                "projected_periodic_checkpoint_hours": projected_periodic_checkpoint_seconds / 3600,
                "projected_wall_hours": projected_wall_seconds / 3600,
                "gpu_count": args.num_gpus,
                "gpu_hourly_rate": args.gpu_hourly_rate,
                "projected_gpu_cost": projected_wall_seconds / 3600 * args.num_gpus * args.gpu_hourly_rate,
                "periodic_evaluation_overhead_included": False,
            }
        else:
            checkpoints[condition] = checkpoint_for(run_dir)
            if timing_path.exists():
                benchmark_results[condition] = read_json(timing_path)
    if args.benchmark_only:
        gemini_costs = collect_gemini_costs(
            eval_root, tasks, args.benchmark_failures_per_task,
            args.gemini_input_price, args.gemini_output_price,
            args.gemini_video_tokens_per_second,
        )
        phase_costs = gemini_costs["phase_costs"]
        localization_cost = phase_costs.get("failure_localization", {}).get("projected_api_cost", 0.0)
        corrected_cost = phase_costs.get("corrected_only", {}).get("projected_api_cost", 0.0)
        failure_aware_cost = phase_costs.get("failure_aware", {}).get("projected_api_cost", 0.0)
        condition_gemini_costs = {
            "corrected_only": corrected_cost + localization_cost / 2,
            "failure_aware": failure_aware_cost + localization_cost / 2,
        }
        for condition in BASE_CONDITIONS:
            if condition in benchmark_results:
                benchmark_results[condition]["projected_gemini_api_cost"] = condition_gemini_costs[condition]
                if "projected_gpu_cost" in benchmark_results[condition]:
                    benchmark_results[condition]["projected_total_cost"] = (
                        benchmark_results[condition]["projected_gpu_cost"] + condition_gemini_costs[condition]
                    )
        gpu_estimates = [row["projected_gpu_cost"] for row in benchmark_results.values()
                         if "projected_gpu_cost" in row]
        all_gpu_estimates_present = len(gpu_estimates) == len(BASE_CONDITIONS)
        gemini_total = gemini_costs["projected_api_cost_for_all_initial_failures"]
        summary = {
            "mode": "training_cost_benchmark",
            "baseline_eval": str(eval_root),
            "selected_tasks": tasks,
            "conditions": list(BASE_CONDITIONS),
            "sampled_failures_per_task_limit": args.benchmark_failures_per_task,
            "eligible_repaired_examples": {name: len(paths) for name, paths in accepted.items()},
            "benchmark_training_steps_per_condition": args.benchmark_train_steps,
            "projected_full_training_steps_per_condition": args.project_train_steps,
            "global_batch_size": args.global_batch_size,
            "gpu_count": args.num_gpus,
            "cost_projection": benchmark_results,
            "gemini_api_cost_projection": gemini_costs,
            "combined_projected_cost_for_both_conditions": {
                "gpu": sum(gpu_estimates) if all_gpu_estimates_present else None,
                "gemini_api": gemini_total,
                "total": sum(gpu_estimates) + gemini_total if all_gpu_estimates_present else None,
            },
            "projection_notes": [
                "The estimate uses measured training-loop throughput plus measured fixed startup/final-save time, and models each 10,000-update periodic checkpoint as one extra final-checkpoint save.",
                "Periodic trainer evaluation runs every 1,000 updates in a full run; this short benchmark does not include that overhead.",
                "The 200-update benchmark uses a capped repair sample and estimates runtime, not learning quality.",
            ],
        }
        destination = out_root / "training_cost_benchmark.json"
        destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return
    evaluations = evaluate_models(EVENTVLA / "examples/RoboTwin-Mem/eval_batch/run_batch_eval.sh",
                                  args.eval_config.resolve() if args.eval_config else None,
                                  args.robotwin_python, checkpoints,
                                  out_root, args.episodes, args.seed, out_root.name, tasks)
    review_counts: Counter = Counter()
    if review.exists():
        for line in review.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                review_counts[f"{row.get('task', 'unknown')}:{row.get('stage', 'unknown')}"] += 1
    initial_failures_by_task = Counter(str(meta.get("task", episode.parent.name))
                                       for episode, meta in failed_rollouts(eval_root)
                                       if str(meta.get("task", episode.parent.name)) in tasks)
    eligible_by_condition_task = {}
    excluded_by_condition_task = {}
    for condition, episodes in accepted.items():
        eligible_counts = Counter(str(read_json(episode / "recovery_context.json")["task"])
                                  for episode in episodes)
        eligible_by_condition_task[condition] = dict(sorted(eligible_counts.items()))
        excluded_by_condition_task[condition] = {
            task: max(0, initial_count - eligible_counts.get(task, 0))
            for task, initial_count in sorted(initial_failures_by_task.items())
        }
    summary = {"baseline_eval": str(eval_root), "selected_tasks": tasks,
               "conditions": list(conditions), "baseline_accuracy": task_metrics(eval_root, tasks),
               "failed_rollouts": failures_summary,
               "paired_label_exclusions": paired_label_exclusions,
               "training": {
                   "max_optimizer_updates_per_condition": args.max_train_steps,
                   "global_batch_size": args.global_batch_size,
                   "sample_presentations_per_condition": args.max_train_steps * args.global_batch_size,
                   "num_gpus": args.num_gpus,
                   "per_device_batch_size": args.per_device_batch_size,
                   "gradient_accumulation_steps": gradient_accumulation_steps,
                   "data_source": "repaired_examples_only",
                   "task_sampling": "probability proportional to eligible repaired episodes per task",
                   "learning_rates": {
                       "base": 2.0e-5,
                       "qwen_vl_interface": 2.0e-5,
                       "action_model": 2.0e-4,
                       "keyframe_head": 2.0e-4,
                       "cosine_minimum": 1.0e-6,
                       "warmup_updates": 1000,
                   },
                   "teacher_keyframe_probability": {"start": 0.7, "end": 0.0, "reaches_end_at_update": 7000},
                   "teacher_only_tail_updates": 3000,
               },
               "initial_failures_by_task": dict(sorted(initial_failures_by_task.items())),
               "repaired_eligible_by_condition": {name: len(paths) for name, paths in accepted.items()},
               "eligible_repairs_by_condition_and_task": eligible_by_condition_task,
               "excluded_initial_failures_by_condition_and_task": excluded_by_condition_task,
               "review_counts_by_task_stage": dict(sorted(review_counts.items())),
               "review_file": str(review), "checkpoints": {k: str(v) for k, v in checkpoints.items()},
               "evaluations": evaluations}
    (out_root / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

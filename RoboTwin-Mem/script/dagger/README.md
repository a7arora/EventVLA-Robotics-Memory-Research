# Automated DAgger and keyframe memory experiment

`run_dagger_experiment.sh` runs the selected-task baseline evaluation and then consumes
all of its failed rollouts. It localizes each failure's first causal mistake
with Gemini, advances the reported point (or range end) by one second, selects
the latest saved 50-action plan boundary at or before that time, reconstructs
the simulator by replaying the recorded prefix, and invokes the task-specific
privileged recovery solver. Ambiguous localizations, missing plans, unrepaired
states, and invalid annotations are recorded in `dagger_review.jsonl` and are
excluded from training.

For each accepted repair, the default run generates two annotations:

1. `corrected_only`: Gemini receives the corrected trajectory as a synchronized
three-camera video and returns key-moment timestamps. Each timestamp (or range
midpoint) maps to the nearest video frame and action step.
2. `failure_aware`: Gemini receives the failed and corrected trajectories as
videos, uses the failed video as context, and labels moments only in the
corrected video. Its timestamps are relative to the corrected video.

The optional `paper_style_author_examples` condition follows the paper-style
format: 128 uniformly sampled observations, task definition, and three
task-matched author-labeled examples. Gemini selects the task's author-defined
number of ordered sample indices. Enable it with
`INCLUDE_AUTHOR_KEYFRAME_EXPERIMENT=1`; only then is `AUTHOR_PROCESSED_ROOT`
required. Each annotation condition is exported as its own LeRobot dataset
mixture, fine-tuned separately from the same initial checkpoint, and evaluated
with a matched seed and rollout count on the selected tasks. The two default
conditions are paired: if either annotation fails for a repair, that repair is
excluded from both training sets so the comparison uses identical episodes.
The run summary and task accuracies are saved to `experiment_summary.json` and
`matched_evaluation_summary.json`.

Each default fine-tune uses 10,000 optimizer updates and a global batch of 8
repaired samples. Training batches draw only from accepted repairs; the
probability of assigning a repair episode to a task is proportional to that
task's count of paired, eligible repairs. The learning rates are twice the
released launcher values (base/Qwen interface 2e-5, action and keyframe heads
2e-4; cosine minimum 1e-6), with a 1,000-update LR warmup. Teacher keyframe
memory probability starts at 0.7 and linearly reaches zero at update 7,000;
the final 3,000 updates use predicted keyframes only. Every condition starts
from the same pretrained weights with its fine-tuning update counter reset.

The launcher defaults to one GPU with per-device batch 4 and gradient
accumulation 2 (global batch 8). To split the same global batch over two GPUs,
set `DAGGER_NUM_GPUS=2`; it then uses per-device batch 4 and accumulation 1.
You can change the microbatch with `DAGGER_PER_DEVICE_BATCH_SIZE` as long as
`num_gpus * per_device_batch_size` divides 8. The experiment uses full
fine-tuning; LoRA is not silently substituted. Qwen3-VL gradient checkpointing
is enabled when the config requests it to reduce activation memory.

## One-time setup

1. Install the Gemini SDK in the RoboTwin-Mem environment and put the key in
   `RoboTwin-Mem/.env`:

   ```dotenv
   GEMINI_API_KEY=your-key
   ```

2. Set `BASELINE_EVAL_CONFIG` to the normal eval weights shell config,
   `INITIAL_CHECKPOINT` to the checkpoint being evaluated, `BASE_VLM` to the
   local VLM model directory, `ORIGINAL_LEROBOT_ROOT` to the existing training
   data mixture root, and `EVENTVLA_PYTHON` / `ROBOTWIN_MEM_PYTHON` to the two
   environment interpreters. They should be the same paths used by the README
   evaluation setup.

3. Run all eight tasks:

   ```bash
   cd RoboTwin-Mem
   script/dagger/run_dagger_experiment.sh
   ```

   To run only selected tasks, pass their exact names to the separate wrapper:

   ```bash
   script/dagger/run_dagger_tasks.sh cover_blocks_hard reproduce_route
   ```

   It also accepts `DAGGER_TASKS="cover_blocks_hard reproduce_route"` when
   invoking `run_dagger_experiment.sh` directly. The wrapper uses the first N
   GPU/port slots from the supplied baseline config; set `DAGGER_GPU_SLOTS` or
   `DAGGER_PORT_SLOTS` to override those slots for a subset run.

   To include the paper-style author-example experiment, first set
   `AUTHOR_PROCESSED_ROOT` to folders such as
   `cover_blocks_hard-demo_clean-50/episode_0/episode_0.hdf5` with original
   `episode_info.json` keyframe annotations, then run with
   `INCLUDE_AUTHOR_KEYFRAME_EXPERIMENT=1`. Three labeled examples are exported
   for each selected task.

The baseline eval config needs its selected task weights to point at
`INITIAL_CHECKPOINT`. By default the run evaluates 100 valid rollouts per task,
uses seed 0, assumes an action horizon of 50, and trains for 10,000 updates per
condition. Override `ROBOTWIN_EVAL_EPISODES`, `SEED`, `ACTION_HORIZON`,
`MAX_TRAIN_STEPS`, `TRAIN_RUN_ROOT`, `OUTPUT_ROOT`, or `GEMINI_MODEL` as needed.

## Estimate training and Gemini costs

After producing a baseline evaluation folder, run a small benchmark without
rerunning evaluation:

```bash
BASELINE_EVAL_ROOT="$PWD/eval_result/<RUN_TAG>" \
INITIAL_CHECKPOINT=/path/to/checkpoint \
BASE_VLM=/path/to/Qwen3-VL-4B-Instruct \
ORIGINAL_LEROBOT_ROOT=/path/to/lerobot_2.1 \
EVENTVLA_PYTHON=/path/to/eventvla/bin/python \
ROBOTWIN_MEM_PYTHON=/path/to/robotwin/bin/python \
GPU_HOURLY_RATE=0.69 \
script/dagger/run_training_cost_benchmark.sh
```

The default benchmark takes at most two failed rollouts per selected task,
relocalizes and repairs those cases, runs both default conditions for 200
optimizer updates each, and skips policy evaluation. The GPU projection uses
measured optimizer-loop throughput plus measured startup and final-save time
to estimate 10,000 updates per condition. It also budgets one extra model save
for the full run's 10,000-update checkpoint. It reports each condition's GPU
estimate and total, plus their combined costs. Set `BENCHMARK_STEPS`,
`SAMPLE_FAILURES_PER_TASK`, `PROJECT_TRAIN_STEPS`, `GPU_HOURLY_RATE`, and
`DAGGER_NUM_GPUS` to change the benchmark assumptions. `GPU_HOURLY_RATE` is a
per-GPU rate; for example, use `2.19` for one A100 SXM or `2.09` for one A100
PCIe, and the script multiplies by the GPU count.

The benchmark also saves Gemini token usage from each API response and prices
it using the standard paid-tier Gemini 3.1 Pro rates ($2/1M input tokens and
$12/1M output tokens for prompts up to 200k tokens; see Google's
[Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) and
[video token guide](https://ai.google.dev/gemini-api/docs/tokens). It projects the sampled
per-task localization and annotation usage to all failed rollouts in the
baseline eval folder. If old annotation JSON files lack usage metadata, the
report falls back to video input tokens only and marks those amounts as a
lower bound; text prompts and generated/thinking tokens are not included in
that fallback. Localization cost is split evenly between the two conditions in
the per-condition totals because both conditions share that one API call. The
JSON report is
`<OUTPUT_ROOT>/training_cost_benchmark.json`.

## Outputs

The output root contains the VLM mistake reports, replayable action/state logs,
corrected videos and actions, one keyframe JSON file per enabled condition and
repaired rollout,
raw repaired HDF5 data, converted LeRobot datasets, matched evaluation configs,
review counts, and experiment summaries. Baseline rollout artifacts live under
`RoboTwin-Mem/eval_result/<RUN_TAG>`.

## Research interpretation and limitations

The repairer uses privileged simulator state and task code, as requested. It
continues from the reconstructed state with task-specific simulator primitives
and records the resulting state/action sequence. It is not an learned recovery
policy. Cases where the simulator has latched a failure or the task's scripted
recovery cannot satisfy the official success predicate are review-only.

The two default conditions send synchronized three-camera videos to Gemini and
request key-moment timestamps. A range describing uncertainty about one moment
is reduced to its midpoint; a range covering multiple key moments labels both
endpoints. Each chosen time maps to the nearest 10 fps frame/action step. The optional
paper-style condition keeps the 128-sample annotated-example protocol. The
timestamp conditions may produce a different number of keyframes than the
author-count condition by design.

# EventVLA RoboTwin-Mem Batch Eval

Run the default 8-task legacy QwenOFT pure-image checkpoint:

```bash
cd /path/to/EventVLA
bash examples/RoboTwin-Mem/eval_batch/run_batch_eval.sh \
  examples/RoboTwin-Mem/eval_batch/weights_8tasks_pure_image_keyframe_memory_teacher_qwenoft.sh
```

Run the legacy Qwen3OFT raw-anchors-only checkpoint:

```bash
cd /path/to/EventVLA
bash examples/RoboTwin-Mem/eval_batch/run_batch_eval.sh \
  examples/RoboTwin-Mem/eval_batch/weights_8tasks_raw_anchors_only_qwen3oft_0423.sh
```

Dry-run the wiring without launching policy servers or simulation:

```bash
DRY_RUN=1 bash examples/RoboTwin-Mem/eval_batch/run_batch_eval.sh \
  examples/RoboTwin-Mem/eval_batch/weights_8tasks_pure_image_keyframe_memory_teacher_qwenoft.sh
```

Outputs are written under:

```text
examples/RoboTwin-Mem/eval_batch/logs/batch_eval/<RUN_TAG>/summary.csv
/path/to/RoboTwin-Mem/eval_result/<RUN_TAG>/<task>/rollout###_<success|failure>/
  video.mp4
  rollout.json
  action###_<MMSS>/
    historical_keyframe##_step######_<view>.png
    observation_anchor##_initial_source_step######_<view>.png
    observation_anchor##_history_minus###steps_source_step######_<view>.png
    observation_anchor##_current_source_step######_<view>.png
    memory.json
```

All tasks launched by one batch evaluation share the same `<RUN_TAG>` directory.
Each task has its own folder, and each completed rollout folder contains its
video, outcome metadata, and per-action-plan keyframe snapshots.
Each action-plan folder contains the historical memory images that were supplied
to that prediction, plus every initial, recent-history, and current observation
anchor image supplied to the model for each configured camera view. The filenames
identify the anchor's role, requested history offset, actual source simulation
step, and camera view. `memory.json` lists both groups and records those source
steps; when a requested history offset predates the rollout, the source step
shows which earlier available image was used.

Task name mapping from the old Robotwin eval batch to RoboTwin-Mem:

```text
cover_blocks_hard             -> cover_blocks_hard
observe_and_pickup_hard       -> pick_the_unhidden_block
find_seal_and_seal_stamp      -> find_seal_and_seal_stamp
observe_and_pickup_object     -> pick_objects_in_order
put_back_block_hard           -> put_back_block_hard
press_button_keyframe         -> press_button_keyframe
rearrange_blocks_hard         -> rearrange_blocks_hard
reproduct_route               -> reproduce_route
```

`run_batch_eval.sh` also normalizes those three old names automatically if a config still uses them.

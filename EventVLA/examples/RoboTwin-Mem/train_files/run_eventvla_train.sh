export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_2,mlx5_3

# used for check save when communication
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000  # timeout set to 1 hour (unit: seconds)

###########################################################################################
# === Please modify the following paths according to your environment ===
Framework_name=EventVLA
freeze_module_list=''
base_vlm=${BASE_VLM:-/path/to/Qwen3-VL-4B-Instruct}
config_yaml=${CONFIG_YAML:-./examples/RoboTwin-Mem/train_files/eventvla_robotwin_mem.yaml}
run_root_dir=${RUN_ROOT_DIR:-./results/Checkpoints}
data_root_dir=${1:-${ROBOTWIN_MEM_DATA_ROOT:-/path/to/RoboTwin-MeM/lerobot_2.1}}
data_mix=robotwin_mem
memory_ablation_mode=pure_image_keyframe_memory
max_keyframe_images=${MAX_KEYFRAME_IMAGES:-5}
keep_recent_checkpoints=${KEEP_RECENT_CHECKPOINTS:-2}
resolved_profile=${memory_ablation_mode}
keyframe_train_memory_source=teacher_to_predict
keyframe_train_memory_schedule=teacher_to_predict
keyframe_schedule_teacher_prob_start=${KEYFRAME_SCHEDULE_TEACHER_PROB_START:-1.0}
keyframe_schedule_teacher_prob_end=${KEYFRAME_SCHEDULE_TEACHER_PROB_END:-0.0}
memory_debug=${MEMORY_DEBUG:-true}
memory_debug_interval=${MEMORY_DEBUG_INTERVAL:-1}
memory_debug_first_steps=${MEMORY_DEBUG_FIRST_STEPS:-1}

run_date=$(date +%Y%m%d)
run_id=${RUN_ID:-${run_date}_${data_mix}_${memory_ablation_mode}_eventvla}
max_train_steps=${MAX_TRAIN_STEPS:-100000}
pretrained_checkpoint=${PRETRAINED_CHECKPOINT:-null}
additional_datasets_yaml=${DAGGER_ADDITIONAL_DATASETS:-[]}
accelerate_config_file=${ACCELERATE_CONFIG_FILE:-eventvla/config/deepseeds/deepspeed_zero2.yaml}
num_processes=${NUM_PROCESSES:-8}
per_device_batch_size=${PER_DEVICE_BATCH_SIZE:-4}
gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS:-1}
lr_warmup_steps=${LR_WARMUP_STEPS:-5000}
lr_base=${LR_BASE:-1.0e-05}
lr_qwen=${LR_QWEN_VL_INTERFACE:-1.0e-05}
lr_action=${LR_ACTION_MODEL:-1.0e-04}
lr_keyframe=${LR_KEYFRAME_HEAD:-1.0e-04}
lr_min=${LR_MIN:-5.0e-07}
keyframe_schedule_warmup_steps=${KEYFRAME_SCHEDULE_WARMUP_STEPS:-10000}
keyframe_schedule_transition_steps=${KEYFRAME_SCHEDULE_TRANSITION_STEPS:-30000}
include_base_datasets=${INCLUDE_BASE_DATASETS:-true}
weighted_dataset_trajectory_sampling=${WEIGHTED_DATASET_TRAJECTORY_SAMPLING:-false}
balance_task_step_counts=${BALANCE_TASK_STEP_COUNTS:-true}
reset_step_count_on_pretrained_checkpoint=${RESET_STEP_COUNT_ON_PRETRAINED_CHECKPOINT:-false}
# === End of environment variable configuration ===
###########################################################################################


# export WANDB_MODE=disabled

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
# mv this script to the output dir
cp $0 ${output_dir}/

echo "[train] data_mix=${data_mix}"
echo "[train] data_root_dir=${data_root_dir}"
echo "[train] memory_ablation_mode=${memory_ablation_mode}"
echo "[train] resolved_profile=${resolved_profile}"
echo "[train] keyframe_train_memory_source=${keyframe_train_memory_source}"
echo "[train] keyframe_train_memory_schedule=${keyframe_train_memory_schedule}"
echo "[train] max_keyframe_images=${max_keyframe_images}"
echo "[train] memory_debug=${memory_debug}"
echo "[train] config_yaml=${config_yaml}"
echo "[train] run_id=${run_id}"
echo "[train] max_train_steps=${max_train_steps}"
echo "[train] process_count=${num_processes} per_device_batch=${per_device_batch_size} gradient_accumulation=${gradient_accumulation_steps} global_batch=$((num_processes * per_device_batch_size * gradient_accumulation_steps))"
echo "[train] lr_base=${lr_base} lr_qwen=${lr_qwen} lr_action=${lr_action} lr_keyframe=${lr_keyframe} lr_min=${lr_min} lr_warmup_steps=${lr_warmup_steps}"
echo "[train] pretrained_checkpoint=${pretrained_checkpoint}"
echo "[train] keep_recent_checkpoints=${keep_recent_checkpoints}"

accelerate launch \
  --config_file ${accelerate_config_file} \
  --main_process_port 38567 \
  --num_processes ${num_processes} \
  eventvla/training/train_eventvla.py \
  --config_yaml ${config_yaml} \
  --framework.name ${Framework_name} \
  --framework.memory_ablation_mode ${memory_ablation_mode} \
  --framework.qwenvl.base_vlm ${base_vlm} \
  --framework.memory_buffer.qwen_memory_injection.keyframe_image_position after_anchor_images_before_action \
  --framework.memory_buffer.qwen_memory_injection.max_keyframe_images ${max_keyframe_images} \
  --framework.memory_buffer.qwen_memory_injection.use_image_role_text true \
  --framework.memory_buffer.keyframe_loss_weight 1.0 \
  --framework.memory_buffer.keyframe_positive_weight 7.0 \
  --framework.memory_buffer.keyframe_threshold 0.5 \
  --framework.memory_buffer.keyframe_predict_mode chunk_future \
  --framework.memory_buffer.event_future_min_offset 1 \
  --framework.memory_buffer.event_commit_threshold 0.55 \
  --framework.memory_buffer.enable_delayed_chunk_event_commit true \
  --framework.memory_buffer.keyframe_train_memory_source ${keyframe_train_memory_source} \
  --framework.memory_buffer.keyframe_eval_memory_source predict \
  --framework.memory_buffer.keyframe_train_memory_schedule ${keyframe_train_memory_schedule} \
  --framework.memory_buffer.keyframe_schedule_warmup_steps ${keyframe_schedule_warmup_steps} \
  --framework.memory_buffer.keyframe_schedule_transition_steps ${keyframe_schedule_transition_steps} \
  --framework.memory_buffer.keyframe_schedule_teacher_prob_start ${keyframe_schedule_teacher_prob_start} \
  --framework.memory_buffer.keyframe_schedule_teacher_prob_end ${keyframe_schedule_teacher_prob_end} \
  --framework.memory_buffer.keyframe_schedule_mix_granularity sample \
  --framework.memory_buffer.debug ${memory_debug} \
  --framework.memory_buffer.debug_interval ${memory_debug_interval} \
  --framework.memory_buffer.debug_first_steps ${memory_debug_first_steps} \
  --datasets.vla_data.use_sequential_episode_sampler true \
  --datasets.vla_data.sampling_interval 50 \
  --datasets.vla_data.chunk_keyframe_target_dilation 8 \
  --datasets.vla_data.chunk_keyframe_target_kernel raised_cosine \
  --datasets.vla_data.event_future_min_offset 1 \
  --datasets.vla_data.teacher_event_threshold 0.55 \
  --datasets.vla_data.keyframe_image_memory.max_keyframes ${max_keyframe_images} \
  --datasets.vla_data.keyframe_image_memory.include_current_keyframe true \
  --datasets.vla_data.keyframe_image_memory.order chronological \
  --datasets.vla_data.keyframe_image_memory.selection latest \
  --datasets.vla_data.keyframe_image_memory.view_mode include_names \
  --datasets.vla_data.keyframe_image_memory.include_names '[cam_high,head,main]' \
  --datasets.vla_data.keyframe_image_memory.exclude_name_patterns '[wrist]' \
  --datasets.vla_data.keyframe_image_memory.strict_single_view true \
  --datasets.vla_data.per_device_batch_size ${per_device_batch_size} \
  --datasets.vla_data.include_base_datasets ${include_base_datasets} \
  --datasets.vla_data.weighted_dataset_trajectory_sampling ${weighted_dataset_trajectory_sampling} \
  --datasets.vla_data.balance_task_step_counts ${balance_task_step_counts} \
  --datasets.vla_data.data_root_dir ${data_root_dir} \
  --datasets.vla_data.additional_datasets "${additional_datasets_yaml}" \
  --datasets.vla_data.data_mix ${data_mix} \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.max_train_steps ${max_train_steps} \
  --trainer.pretrained_checkpoint "${pretrained_checkpoint}" \
  --trainer.reset_step_count_on_pretrained_checkpoint ${reset_step_count_on_pretrained_checkpoint} \
  --trainer.num_warmup_steps ${lr_warmup_steps} \
  --trainer.learning_rate.base ${lr_base} \
  --trainer.learning_rate.qwen_vl_interface ${lr_qwen} \
  --trainer.learning_rate.action_model ${lr_action} \
  --trainer.learning_rate.keyframe_head ${lr_keyframe} \
  --trainer.scheduler_specific_kwargs.min_lr ${lr_min} \
  --trainer.save_interval 10000 \
  --trainer.keep_recent_checkpoints ${keep_recent_checkpoints} \
  --trainer.logging_frequency 100 \
  --trainer.eval_interval 1000 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project null \
  --trainer.gradient_accumulation_steps ${gradient_accumulation_steps}



##### Multi-Server Multi-GPU training script #####
  # accelerate launch \
  #   --config_file eventvla/config/deepseeds/deepspeed_zero2.yaml \
  #   --main_process_ip $MASTER_ADDR \
  #   --main_process_port $MASTER_PORT \
  #   --machine_rank $SLURM_PROCID \
  #   --num_machines $SLURM_NNODES \
  #   --num_processes=${TOTAL_GPUS} \
  #   eventvla/training/train_eventvla.py \
  #   --config_yaml ${config_yaml} \
  #   --framework.name ${Framework_name} \
  #   --framework.qwenvl.base_vlm ${base_vlm} \
  #   --run_root_dir ${run_root_dir} \
  #   --run_id ${run_id} \
  #   --wandb_project your_project \
  #   --wandb_entity your_name
##### Multi-Server Multi-GPU training script #####

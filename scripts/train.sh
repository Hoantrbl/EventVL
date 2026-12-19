#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-stage1}
if (( $# )); then shift; fi
case "$stage" in
  stage1|stage2) meta="configs/data/$stage.json" ;;
  1-shot|5-shot|10-shot|15-shot|20-shot) meta="configs/data/few-shot/$stage.json" ;;
  *) echo "Usage: $0 {stage1|stage2|1-shot|5-shot|10-shot|15-shot|20-shot} [trainer flags]" >&2; exit 2 ;;
esac

gpus=${GPUS:-8}
per_device=${PER_DEVICE_BATCH_SIZE:-2}
batch=${BATCH_SIZE:-512}
for n in "$gpus" "$per_device" "$batch"; do
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "Batch sizes and GPUS must be positive integers." >&2; exit 2; }
done
if (( batch % (gpus * per_device) )); then
  echo "BATCH_SIZE must be divisible by GPUS * PER_DEVICE_BATCH_SIZE." >&2
  exit 2
fi
# Stage 1 and few-shot runs initialize the event encoder from the image encoder.
model=pretrained/InternVL2-2B
freeze_llm=True
freeze_event=False
init_event=True
epochs=1
context=4096
if [[ "$stage" == stage2 ]]; then
  # Preserve the learned event encoder while tuning the decoder.
  model=work_dirs/EventVL/stage1
  context=8192
  freeze_llm=False
  freeze_event=True
  init_event=False
elif [[ "$stage" == *-shot ]]; then
  epochs=3
fi
model=${MODEL_PATH:-$model}
output=${OUTPUT_DIR:-work_dirs/EventVL/$stage}
export LAUNCHER=pytorch
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cmd=(torchrun --nproc_per_node="$gpus" --master_port="${MASTER_PORT:-34231}" train.py
  --model_name_or_path "$model"
  --conv_style "internlm2-chat"
  --output_dir "$output"
  --meta_path "${META_PATH:-$meta}"
  --use_data_resampling True
  --overwrite_output_dir False
  --force_image_size 448
  --max_dynamic_patch 6
  --down_sample_ratio 0.5
  --drop_path_rate 0.0
  --freeze_llm "$freeze_llm"
  --freeze_mlp True
  --freeze_backbone True
  --freeze_event "$freeze_event"
  --event_dynamic True
  --event_pyramid True
  --max_num_frame 14
  --init_event_encoder "$init_event"
  --train_clip_proj False
  --w_loss_e_im 1.0
  --w_loss_e_t 1.0
  --vision_select_layer -1
  --dataloader_num_workers 2
  --bf16 True
  --num_train_epochs "$epochs"
  --per_device_train_batch_size "$per_device"
  --gradient_accumulation_steps "$((batch / (gpus * per_device)))"
  --evaluation_strategy "no"
  --save_strategy "steps"
  --save_steps 200
  --save_total_limit 1
  --learning_rate 4e-5
  --weight_decay 0.01
  --warmup_ratio 0.03
  --lr_scheduler_type "cosine"
  --logging_steps 1
  --max_seq_length "${MAX_SEQ_LENGTH:-$context}"
  --do_train True
  --grad_checkpoint True
  --group_by_length True
  --dynamic_image_size True
  --use_thumbnail True
  --ps_version 'v2'
  --deepspeed configs/zero_stage1.json
  --report_to "tensorboard"
  "$@"
)
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi
checks=()
case "$stage" in
  stage1) checks=(--stage stage1) ;;
  stage2) checks=(--stage stage2 --all) ;;
  *-shot)
    [[ "${META_PATH:-$meta}" == "$meta" ]] || { echo "Use the matching few-shot manifest." >&2; exit 2; }
    python -m eventvl.fewshot --verify "${stage%-shot}"
    checks=(--stage stage1 --all) ;;
esac
python scripts/check_data.py "${META_PATH:-$meta}" "${checks[@]}"
if [[ ! -f "$model/config.json" ]]; then
  echo "Missing local $stage input checkpoint at $model" >&2
  exit 1
fi
if [[ "$stage" == stage2 ]]; then
  python scripts/check_checkpoint.py "$model"
fi
mkdir -p "$output"
"${cmd[@]}" 2>&1 | tee -a "${output%/}.log"

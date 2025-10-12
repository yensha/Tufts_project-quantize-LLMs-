#!/bin/bash
#SBATCH -J eval_gpu_job
#SBATCH -p preempt
#SBATCH --gres=gpu:l40:1
#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=32g
#SBATCH --time=01:00:00
#SBATCH --output=eval_gpu.%j.out
#SBATCH --error=eval_gpu.%j.err

# if [ "$#" -lt 3 ]; then
#     echo "Usage: sbatch run_eval.sh <task> <model_dir> <output_path>"
#     exit 1
# fi

# TASK_NAME=$1
# MODEL_DIR=$2
# OUTPUT_PATH=$3

# 正確啟用 conda
module load anaconda
source activate yen_4
export PATH=/cluster/tufts/donatolab/cyen07/conda/envs/yen_4/bin:$PATH




# 解決 protobuf ABI 衝突（可選）
# export PYARROW_IGNORE_UNSAFE_ABI_CHECK=1
# export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# case "$TASK_NAME" in
#     arc_c)
#       accelerate launch -m lm_eval \
#         --model hf \
#         --model_args pretrained="$MODEL_DIR",local_files_only=True,trust_remote_code=True \
#         --tasks arc_challenge \
#         --num_fewshot 25 \
#         --device cuda:0 \
#         --batch_size auto \
#         --output_path "$OUTPUT_PATH"
#       ;;
#     mmlu)
#         accelerate launch -m lm_eval \
#           --model hf \
#           --model_args pretrained="$MODEL_DIR" ,local_files_only=True \
#           --tasks mmlu \
#           --num_fewshot 5 \
#           --device cuda:0 \
#           --batch_size auto \
#           --output_path "$OUTPUT_PATH"
#         ;;
#     squadv2)
#         accelerate launch -m lm_eval \
#           --model hf \
#           --model_args pretrained="$MODEL_DIR" ,local_files_only=True \
#           --tasks squadv2 \
#           --num_fewshot 1 \
#           --device cuda:0 \
#           --batch_size auto \
#           --output_path "$OUTPUT_PATH"
#         ;;
#     drop)
#         accelerate launch -m lm_eval \
#           --model hf \
#           --model_args pretrained="$MODEL_DIR" ,local_files_only=True \
#           --tasks drop \
#           --num_fewshot 3 \
#           --device cuda:0 \
#           --batch_size auto \
#           --output_path "$OUTPUT_PATH"
#         ;;
#     agieval)
#         python run_agieval.py "$MODEL_DIR" "$OUTPUT_PATH"
#         ;;
#     *)
#         echo "未知的 task: $TASK_NAME（支援 arc_c/mmlu/squadv2/drop/agieval）"
#         exit 2
#         ;;
# esac
accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s995_qsigned_i3_f2",local_files_only=True,trust_remote_code=True \
  --tasks arc_challenge \
  --num_fewshot 25 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s995_qsigned_i3_f2

accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s995_qsigned_i3_f2",local_files_only=True,trust_remote_code=True \
  --task mmlu \
  --num_fewshot 5 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s995_qsigned_i3_f2



accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s999_qafloat_i2_f6",local_files_only=True,trust_remote_code=True \
  --tasks arc_challenge \
  --num_fewshot 25 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s999_qafloat_i2_f6

accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s999_qafloat_i2_f6",local_files_only=True,trust_remote_code=True \
  --task mmlu \
  --num_fewshot 5 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s999_qafloat_i2_f6


accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s943_qsigned_i4_f4",local_files_only=True,trust_remote_code=True \
  --tasks arc_challenge \
  --num_fewshot 25 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s943_qsigned_i4_f4


accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s943_qsigned_i4_f4",local_files_only=True,trust_remote_code=True \
  --task mmlu \
  --num_fewshot 5 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s943_qsigned_i4_f4

accelerate launch -m lm_eval \
        --model hf \
        --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s950_qafloat_i7_f2",local_files_only=True,trust_remote_code=True \
        --tasks arc_challenge \
        --num_fewshot 25 \
        --device cuda:0 \
        --batch_size auto \
        --output_path merged_model_nf4-2025_msxFI_s950_qafloat_i7_f2


accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s950_qafloat_i7_f2",local_files_only=True,trust_remote_code=True \
  --task mmlu \
  --num_fewshot 5 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s950_qafloat_i7_f2

accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s973_qafloat_i2_f4",local_files_only=True,trust_remote_code=True \
  --tasks arc_challenge \
  --num_fewshot 25 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s973_qafloat_i2_f4


accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s973_qafloat_i2_f4",local_files_only=True,trust_remote_code=True \
  --task mmlu \
  --num_fewshot 5 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s973_qafloat_i2_f4

accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s985_qsigned_i7_f1",local_files_only=True,trust_remote_code=True \
  --tasks arc_challenge \
  --num_fewshot 25 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s985_qsigned_i7_f1


accelerate launch -m lm_eval \
  --model hf \
  --model_args pretrained="/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI_rram_mlc_s985_qsigned_i7_f1",local_files_only=True,trust_remote_code=True \
  --task mmlu \
  --num_fewshot 5 \
  --device cuda:0 \
  --batch_size auto \
  --output_path merged_model_nf4-2025_msxFI_s985_qsigned_i7_f1




#!/bin/bash
#SBATCH -J job_5
#SBATCH -p preempt
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=32g
#SBATCH --time=02:00:00
#SBATCH --output=slurm_jobs/0005_afloat_i3_f1_s1334901290.out
#SBATCH --error=slurm_jobs/0005_afloat_i3_f1_s1334901290.err

module load anaconda
source activate yen_4
export PATH=/cluster/tufts/donatolab/cyen07/conda/envs/yen_4/bin:$PATH

# mkdir -p "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/eval_jsons"

# 省空間：臨時存模型，eval 後自動刪除（只留 JSON）
python run_msxfi_infer.py \
  --mode rram_mlc \
  --q_type afloat \
  --int_bits 3 \
  --frac_bits 1 \
  --rep_conf 8 2 \
  --seed 1334901290 \
  --model /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_fp16/merged_model_fp16.pth \
  --model_def /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/model_def.py \
  --tokenizer_path /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/Llama-3.2-1B/original/tokenizer.model \
  --eval_output_path "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/eval_jsons/afloat_i3_f1_s1334901290.json" \
  --serialization bin \
  --ephemeral_save \
  --tmp_root "/tmp"

# 若你要保留 HF 模型（不要臨時刪），改用以下指令，並註解上面的命令：
# mkdir -p "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/faulted_hf_model"
# python run_msxfi_infer.py \
#   --mode rram_mlc \
#   --q_type afloat \
#   --int_bits 3 \
#   --frac_bits 1 \
#   --rep_conf 8 2 \
#   --seed 1334901290 \
#   --model /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_fp16/merged_model_fp16.pth \
#   --model_def /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/model_def.py \
#   --tokenizer_path /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/Llama-3.2-1B/original/tokenizer.model \
#   --hf_output_dir "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/faulted_hf_model/afloat_i3_f1_s1334901290_${SLURM_JOB_ID}" \
#   --eval_output_path "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/eval_jsons/afloat_i3_f1_s1334901290.json" \
#   --serialization bin

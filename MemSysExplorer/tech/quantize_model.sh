#!/bin/bash
#SBATCH -J eval_gpu_job
#SBATCH -p preempt
#SBATCH --gres=gpu:l40:1
#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=32g
#SBATCH --time=02:00:00
#SBATCH --output=eval_gpu.%j.out
#SBATCH --error=eval_gpu.%j.err

module load anaconda
module load cuda
source activate yen_3

# Afloat (2 bits exponent, 4 bits mantissa, 共6bits)
python -m msxFI.run_msxfi \
    --mode rram_mlc \
    --q_type afloat \
    --int_bits 2 \
    --frac_bits 4 \
    --rep_conf 2 2 2 2 2 2 \
    --eval_dnn \
    --model /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025/merged_model_nf4-13.pth \
    --model_def /cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/model_def.py
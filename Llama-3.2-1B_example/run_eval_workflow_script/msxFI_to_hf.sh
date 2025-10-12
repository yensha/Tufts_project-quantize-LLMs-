#!/bin/bash
#SBATCH -J convert_pth_to_hf
#SBATCH -p preempt
#SBATCH --gres=gpu:l40:1 
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/convert_%j.out
#SBATCH --error=slurm_logs/convert_%j.err

# module actiavate anaconda
source activate yen_4  # 替換為你正確的 conda 環境名稱

MODEL_DIR="merged_model_nf4-13"
SAVE_PREFIX="merged_model_nf4-13_msxFI"

mkdir -p slurm_logs

for PTH_PATH in ${MODEL_DIR}/*.pth; do
    # 取出純檔名，例如：merged_model_nf4-2025_rram_mlc_s175_qasigned_i7_f0.pth
    PTH_FILE=$(basename "$PTH_PATH")
    
    # 去掉 .pth 副檔名，產生儲存資料夾名稱
    NAME_NO_EXT="${PTH_FILE%.pth}"
    
    SAVE_DIR="${SAVE_PREFIX}_${NAME_NO_EXT#merged_model_nf4-13_}"  # 去除 prefix 再加上新 prefix

    echo "Converting: $PTH_PATH --> $SAVE_DIR"
    python pth_to_hf.py "$PTH_PATH" "$SAVE_DIR"
done

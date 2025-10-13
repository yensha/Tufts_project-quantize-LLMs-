#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import math
import random
from pathlib import Path

# ===== 路徑設定 =====
MODEL_PATH = "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_fp16/merged_model_fp16.pth"
MODEL_DEF  = "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/model_def.py"
TOKENIZER  = "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/Llama-3.2-1B/original/tokenizer.model"

EVAL_DIR   = "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/eval_jsons"
HF_ROOT    = "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/faulted_hf_model"  # 只有要長留 HF 模型才會用到

# ===== Sweep 參數 =====
MIN_BITS, MAX_BITS = 2, 14
Q_TYPES = ["afloat", "signed", "unsigned"]   # 依需求保留三種
SERIALIZATION = "bin"                         # 建議先用 bin，穩定

# ===== Slurm 設定 =====
JOB_DIR   = "slurm_jobs" #changeable
PARTITION = "preempt"
GPU_TYPE  = "1"
TIME      = "02:00:00"
MEM       = "32g"
CPUS      = 8

Path(JOB_DIR).mkdir(parents=True, exist_ok=True)
Path(EVAL_DIR).mkdir(parents=True, exist_ok=True)

# ---------- 工具：資料位寬 ----------
def data_width_bits(q_type: str, int_bits: int, frac_bits: int) -> int:
    q_type = q_type.lower()
    if q_type in ("unsigned", "signed", "int", "afloat"):
        return int_bits + frac_bits
    elif q_type == "float16" or q_type == "bfloat16":
        return 16
    elif q_type == "float32":
        return 32
    elif q_type == "float64":
        return 64
    else:
        raise ValueError(f"Unsupported q_type for generation: {q_type}")

# ---------- 工具：用 2/4/8 生成 rep_conf（容量 = bits） ----------
def make_rep_conf_exact(bits: int) -> list[int]:
    """
    使用貪婪策略（優先 8 -> 4 -> 2），只回傳 2/4/8 的清單，
    使 sum(log2(level)) == bits；若 bits=0 則回傳空清單。
    """
    if bits < 0:
        raise ValueError("bits must be >= 0")
    rep = []
    remain = bits
    for level, val_bits in ((8, 3), (4, 2), (2, 1)):
        cnt = remain // val_bits
        rep.extend([level] * cnt)
        remain -= cnt * val_bits
    if remain != 0:
        # 理論上不會發生，因為 {1,2,3} 可組合所有自然數
        raise RuntimeError(f"Cannot compose rep_conf for {bits} bits.")
    return rep

# ---------- Slurm 腳本 ----------
def write_job(index: int, q_type: str, int_bits: int, frac_bits: int):
    bits = data_width_bits(q_type, int_bits, frac_bits)
    if bits < 1:
        return None  # 跳過無意義的 0-bit

    rep_conf = make_rep_conf_exact(bits)  # 驗證規則：容量 == 位寬
    rep_conf_str = " ".join(map(str, rep_conf))

    seed = random.randint(0, 2**31 - 1)

    tag = f"{q_type}_i{int_bits}_f{frac_bits}_s{seed}"
    job_name = f"{index:04d}_{tag}"
    job_path = f"{JOB_DIR}/{job_name}.sh"
    out_json = f"{EVAL_DIR}/{tag}.json"

    # 若要長留 HF 模型，可改用下行路徑並改掉命令（見下方註解區）
    # hf_out = f"{HF_ROOT}/{tag}_${{SLURM_JOB_ID}}"

    with open(job_path, "w") as f:
        f.write(f"""#!/bin/bash
#SBATCH -J job_{index}
#SBATCH -p {PARTITION}
#SBATCH --gres=gpu:{GPU_TYPE}
#SBATCH -N 1
#SBATCH -n {CPUS}
#SBATCH --mem={MEM}
#SBATCH --time={TIME}
#SBATCH --output={JOB_DIR}/{job_name}.out
#SBATCH --error={JOB_DIR}/{job_name}.err

module load anaconda
source activate yen_4
export PATH=/cluster/tufts/donatolab/cyen07/conda/envs/yen_4/bin:$PATH

# mkdir -p "{EVAL_DIR}"

# 省空間：臨時存模型，eval 後自動刪除（只留 JSON）
python run_msxfi_infer.py \\
  --mode rram_mlc \\
  --q_type {q_type} \\
  --int_bits {int_bits} \\
  --frac_bits {frac_bits} \\
  --rep_conf {rep_conf_str} \\
  --seed {seed} \\
  --model {MODEL_PATH} \\
  --model_def {MODEL_DEF} \\
  --tokenizer_path {TOKENIZER} \\
  --eval_output_path "{out_json}" \\
  --serialization {SERIALIZATION} \\
  --ephemeral_save \\
  --tmp_root "/tmp"

# 若你要保留 HF 模型（不要臨時刪），改用以下指令，並註解上面的命令：
# mkdir -p "{HF_ROOT}"
# python run_msxfi_infer.py \\
#   --mode rram_mlc \\
#   --q_type {q_type} \\
#   --int_bits {int_bits} \\
#   --frac_bits {frac_bits} \\
#   --rep_conf {rep_conf_str} \\
#   --seed {seed} \\
#   --model {MODEL_PATH} \\
#   --model_def {MODEL_DEF} \\
#   --tokenizer_path {TOKENIZER} \\
#   --hf_output_dir "{HF_ROOT}/{tag}_${{SLURM_JOB_ID}}" \\
#   --eval_output_path "{out_json}" \\
#   --serialization {SERIALIZATION}
""")
    return job_path

def main():
    idx = 0
    with open("submit_all.sh", "w") as master:
        master.write("#!/bin/bash\n\n")
        for q in Q_TYPES:
            for total_bits in range(MIN_BITS, MAX_BITS + 1):
                if q == "afloat":
                    i_start, i_end = 1, total_bits - 1
                else:
                    i_start, i_end = 0, total_bits
                for i_bits in range(i_start, i_end + 1):
                    f_bits = total_bits - i_bits
                    job = write_job(idx, q, i_bits, f_bits)
                    if job:
                        master.write(f"sbatch {job}\n")
                        idx += 1
    print(f"Generated {idx} job scripts in {JOB_DIR} and submit_all.sh.")

if __name__ == "__main__":
    # 每次執行都隨機亂數；若要可重現，可在此 random.seed(<固定值>)
    random.seed()
    main()

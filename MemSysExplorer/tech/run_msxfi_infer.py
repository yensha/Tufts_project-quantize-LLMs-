#!/usr/bin/env python3
import os
import argparse
import torch
import random
import numpy as np
import subprocess
import importlib.util
import shutil
import sys
import tempfile
import time
from pathlib import Path
# ========== 參數 ==========
def parse_args():
    p = argparse.ArgumentParser(description="Run msxFI fault injection -> HF save -> lm-eval pipeline")
    p.add_argument('--mode', type=str, default='rram_mlc', help='Memory model: rram_mlc / sram / dram_xxx ...')
    p.add_argument('--rep_conf', nargs='*', default=[2, 2, 2, 2], help='e.g. 2 2 2 2  (for MLC/NVM modes)')
    p.add_argument('--int_bits', type=int, default=1)
    p.add_argument('--frac_bits', type=int, default=3)
    p.add_argument('--q_type', type=str, default='afloat', choices=['afloat', 'signed', 'unsigned'])
    p.add_argument('--seed', type=int, default=839)
    p.add_argument('--eval_dnn', action='store_true', default=True)

    p.add_argument('--model', type=str, required=True, help='Path to original .pth')
    p.add_argument('--model_def', type=str, required=True, help='Path to your model_def.py')
    p.add_argument('--tokenizer_path', type=str, required=True, help='*.model or *.json')
    p.add_argument('--hf_output_dir', type=str, default='/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/faulted_hf_model')
    p.add_argument('--no_save', action='store_true')
    p.add_argument('--eval_output_path', type=str, default='./arc_challenge_25shot_acc_char.json')

    # 進階（DRAM 參數等；若用不到可忽略）
    p.add_argument('--refresh_t', type=float, default=None, help='DRAM refresh time (us), only for dram modes')
    p.add_argument('--vth_sigma', type=float, default=0.0, help='DRAM sigma in mV, only for dram modes')
    p.add_argument('--vdd', type=float, default=None, help='Custom VDD for DRAM, optional')

    # 存檔格式控制
    p.add_argument('--serialization', type=str, default='bin', choices=['bin', 'safetensors'],
                   help='Prefer .bin first for stability; switch to safetensors when needed')

    # ★ 新增：臨時儲存選項
    p.add_argument('--ephemeral_save', action='store_true', default=False,
                   help='Store HF model in a unique temp dir and delete it after eval (keeps only JSON).')
    p.add_argument('--tmp_root', type=str, default=None,
                   help='Root dir for temp (e.g., /scratch/$USER). If not set, will try /scratch/$USER then system temp.')
    p.add_argument('--keep_tmp_on_error', action='store_true', default=False,
                   help='Keep temp dir when error happens for debugging.')
    return p.parse_args()

# ========== 工具 ==========
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def _parse_rep_conf(rep_conf_input):
    if isinstance(rep_conf_input, list):
        if len(rep_conf_input) == 0:
            return [8, 8]
        return [int(x) for x in rep_conf_input]
    raise ValueError(f"Unsupported rep_conf input type: {type(rep_conf_input)}")

def load_model_from_def(model_def_path: str, pth_path: str):
    spec = importlib.util.spec_from_file_location("model_def", model_def_path)
    model_def = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_def)

    # 1) 優先走你原本的 get_model(model_path) 介面（會讀 config + 載 state_dict）
    if hasattr(model_def, "get_model"):
        model = model_def.get_model(model_path=pth_path)
        model.eval()
        return model

    # 2) 否則回退到舊介面：Llama3_2B() + 手動 load_state_dict
    if hasattr(model_def, "Llama3_2B"):
        model = model_def.Llama3_2B()
        state_dict = torch.load(pth_path, map_location="cpu")
        # 為了避免「靜默漏載」，這裡建議先 strict=False 收集差異，再 raise
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print("⚠️ Missing keys:", missing)
            print("⚠️ Unexpected keys:", unexpected)
            raise RuntimeError("State dict and architecture mismatch. Please align model_def.")
        model.eval()
        return model

    raise RuntimeError("model_def.py 必須定義 get_model(model_path) 或 Llama3_2B()")


def sanitize_params_inplace(model: torch.nn.Module):
    with torch.no_grad():
        bad = False
        for n, p in model.named_parameters():
            if not torch.isfinite(p).all():
                print(f"[WARN] Non-finite in {n}; applying nan_to_num_.")
                torch.nan_to_num_(p, nan=0.0, posinf=1e4, neginf=-1e4)
                bad = True
        if not bad:
            print("[FI] All parameters finite.")
    return model

def save_hf(model: torch.nn.Module, out_dir: str, tokenizer_path: str, serialization: str = 'bin'):
    """
    嘗試以最穩定的方式儲存為 HF 目錄：
    1) 先移回 CPU；2) safe_serialization=False 儲存為 .bin（預設）；3) 複製 tokenizer 檔案
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model.to("cpu")
    torch.cuda.empty_cache()

    safe_serialization = (serialization == 'safetensors')
    print(f"[SAVE] Saving HF model to: {out}  (safe_serialization={safe_serialization})")
    model.save_pretrained(out.as_posix(), safe_serialization=safe_serialization)

    # 複製 tokenizer
    tok_src = Path(tokenizer_path)
    if tok_src.suffix.lower() == '.json':
        shutil.copy(tok_src, out / "tokenizer.json")
    else:
        shutil.copy(tok_src, out / "tokenizer.model")

    # 簡單健檢
    need_cfg = out / "config.json"
    has_bin = any(p.name.endswith(".bin") for p in out.iterdir())
    has_st = any(p.name.endswith(".safetensors") for p in out.iterdir())
    has_tok = (out / "tokenizer.json").exists() or (out / "tokenizer.model").exists()

    if not need_cfg.exists():
        raise RuntimeError(f"[SAVE] Missing config.json in {out}")
    if serialization == 'bin' and not has_bin:
        raise RuntimeError(f"[SAVE] Expected pytorch_model.bin in {out} but not found.")
    if serialization == 'safetensors' and not has_st:
        raise RuntimeError(f"[SAVE] Expected *.safetensors in {out} but not found.")
    if not has_tok:
        raise RuntimeError(f"[SAVE] Missing tokenizer file in {out}")

    print(f"[SAVE] HF model saved OK at: {out}")

# 1) 建議把 run_lm_eval 改成每個任務各自捕錯，不中斷其它任務：
def run_lm_eval(hf_dir: str, eval_tasks, device="cuda:0", continue_on_error=True):
    failures = []
    for task in eval_tasks:
        cmd = [
            "accelerate", "launch", "-m", "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={hf_dir},dtype=auto",
            "--tasks", task["name"],
            "--num_fewshot", task["fewshot"],
            "--device", device,
            "--batch_size", "auto",
            "--output_path", task["output"],
        ]
        print(f"\n[LM-EVAL] Running: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
            print(f"[LM-EVAL] Done -> {task['output']}")
        except subprocess.CalledProcessError as e:
            print(f"[LM-EVAL][ERROR] Task={task['name']} failed: {e}", file=sys.stderr)
            failures.append(task["name"])
            if not continue_on_error:
                raise
    if failures:
        print(f"[LM-EVAL][SUMMARY] Failed tasks: {failures}", file=sys.stderr)

def resolve_tmp_root(user_choice: str | None) -> str:
    """若未指定，優先使用 /scratch/$USER（存在才用），否則退回系統 tmp。"""
    if user_choice:
        return user_choice
    # 嘗試 /scratch/$USER
    scratch = Path("/scratch") / os.environ.get("USER", "")
    if scratch.exists() and scratch.is_dir():
        return scratch.as_posix()
    return None  # 交給 tempfile 自己選（通常是 /tmp）

def make_ephemeral_dir(tmp_root: str | None, hint: str = "hf_faulted"):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return tempfile.mkdtemp(prefix=f"{hint}_{stamp}_", dir=tmp_root)

# ========== 主流程 ==========
def main():
    args = parse_args()
    set_all_seeds(args.seed)

    # 1) 由 msxFI 的官方入口完成 Fault Injection（比照 run_msxfi.py）
    from msxFI import fi_config
    from msxFI import fault_injection
    from msxFI.fi_utils import validate_config
    
    fi_config.mem_model = args.mode
    rep_conf_list = _parse_rep_conf(args.rep_conf)

    base_params = {
        "seed": args.seed,
        "int_bits": args.int_bits,
        "frac_bits": args.frac_bits,
        "q_type": args.q_type,
    }
    if "dram" in args.mode:
        if args.refresh_t is None:
            raise ValueError("DRAM mode requires --refresh_t (us)")
        base_params["refresh_time"] = args.refresh_t * 1e-6
        base_params["vth_sigma"]    = (args.vth_sigma or 0.0) / 1000.0  # mV -> V
        if args.vdd is not None:
            base_params["custom_vdd"] = args.vdd
    else:
        base_params["rep_conf"] = np.array(rep_conf_list)
        base_params["encode"]   = "dense"

    # 檢查參數（和 run_msxfi.py 一致邏輯）
    class _ArgsLike: pass
    _a = _ArgsLike()
    _a.mode = args.mode
    _a.int_bits = args.int_bits
    _a.frac_bits = args.frac_bits
    _a.q_type = args.q_type
    _a.rep_conf = rep_conf_list
    _a.refresh_t = args.refresh_t
    _a.vth_sigma = args.vth_sigma
    if not validate_config(_a, rep_conf_list):
        raise RuntimeError("Invalid FI configuration; please check your arguments.")

    print(f"[FI] mem_model={fi_config.mem_model} seed={args.seed} q_type={args.q_type} "
          f"params={base_params}")

    os.environ["MSXFI_CONFIG_DIR"] = str(Path(args.model).parent)
    # --- OOM 緩解：把 convert_mlc_mat 換成分塊版本（在 dnn_fi() 前面插入） ---
    from msxFI.data_transforms import data_transform_utils as _dt

    # 保留原函式
    if not hasattr(_dt, "_orig_convert_mlc_mat"):
        _dt._orig_convert_mlc_mat = _dt.convert_mlc_mat

    def _convert_mlc_mat_chunked(x, rep_conf, int_bits, frac_bits, exp_bias, q_type,
                                max_chunk_elems=200_000):
        """
        對輸入向量 x 分塊呼叫原本的 convert_mlc_mat，避免一次展開到 bit-matrix 造成 OOM。
        max_chunk_elems: 每塊最多多少元素；可依 GPU 調整（越小越省顯存，越慢）。
        """
        n = x.numel()
        # 小張量就直接走原始路徑
        if n <= max_chunk_elems:
            return _dt._orig_convert_mlc_mat(x, rep_conf, int_bits, frac_bits, exp_bias, q_type)

        outs = []
        masks = []
        start = 0
        while start < n:
            end = min(n, start + max_chunk_elems)
            x_chunk = x[start:end]
            out_chunk, mask_chunk = _dt._orig_convert_mlc_mat(
                x_chunk, rep_conf, int_bits, frac_bits, exp_bias, q_type
            )
            outs.append(out_chunk)
            masks.append(mask_chunk)
            start = end

        return torch.cat(outs, dim=0), torch.cat(masks, dim=0)

    _dt.convert_mlc_mat = _convert_mlc_mat_chunked
    print("[FI][CHUNK] Patched convert_mlc_mat -> chunked version to mitigate OOM.")

    faulty_model = fault_injection.dnn_fi(
        model_def_path=args.model_def,
        model_path=args.model,
        **base_params
    )
    print("[FI] Fault injection complete.")

    # 2) 健檢：避免非數 / 無窮值
    sanitize_params_inplace(faulty_model)

    # 3) 覆蓋回 base 模型（沿用你的 save_pretrained 行為）
    try:
        base_model = load_model_from_def(args.model_def, args.model)
        base_model.load_state_dict(faulty_model.state_dict(), strict=True)
        model_to_save = base_model
        print("[MERGE] Copied faulty weights into your base model instance.")
    except Exception as e:
        print(f"[MERGE][WARN] Could not reload base model; will save faulty_model directly. Reason: {e}")
        model_to_save = faulty_model

    # 4) 決定 HF 目錄（臨時 or 固定）
    if args.ephemeral_save:
        tmp_root = resolve_tmp_root(args.tmp_root)
        hf_dir = make_ephemeral_dir(tmp_root, hint="hf_faulted")
        print(f"[TMP] Using ephemeral HF dir: {hf_dir}")
    else:
        hf_dir = args.hf_output_dir
        Path(hf_dir).mkdir(parents=True, exist_ok=True)
        print(f"[OUT] Using persistent HF dir: {hf_dir}")

    # 5) 儲存 HF 目錄（建議 bin）
    # 即使 --no_save，本流程為了 lm-eval 也必須有 HF 目錄，因此仍會暫存。
    save_hf(model_to_save, hf_dir, args.tokenizer_path, serialization=args.serialization)

    # 6) 呼叫 lm-eval-harness（mmlu/arc_hallenge)
    eval_tasks = [
        {"name": "mmlu",          "fewshot": "5",  "output": args.eval_output_path.replace(".json", "_mmlu5.json")},
        {"name": "arc_challenge", "fewshot": "25", "output": args.eval_output_path.replace(".json", "_arc25.json")},
    ]

    run_lm_eval(hf_dir, eval_tasks, device="cuda:0", continue_on_error=True)

    # 臨時模式再清理（確保兩個 case 都跑過）
    if args.ephemeral_save:
        try:
            shutil.rmtree(hf_dir)
            print(f"[CLEANUP] Removed ephemeral dir: {hf_dir}")
        except Exception as e:
            if args.keep_tmp_on_error:
                print(f"[CLEANUP][WARN] Failed to remove {hf_dir}: {e}. Kept for debugging.")
            else:
                print(f"[CLEANUP][WARN] Failed to remove {hf_dir}: {e}")

if __name__ == "__main__":
    main()

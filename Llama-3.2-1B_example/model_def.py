# model_def.py
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, LlamaConfig

# ---------------------------
# 工具：決定 config 目錄
# ---------------------------
def _find_config_dir(model_path: str | None) -> str:
    """
    優先順序：
      1) 環境變數 MSXFI_CONFIG_DIR（建議在 run_msxfi_infer.py 設為 Path(args.model).parent）
      2) 若提供了 model_path，嘗試用其父資料夾（通常旁邊有 config.json）
      3) 若都沒有，最後嘗試硬編路徑（請改成你實際的 HF 目錄）
    """
    env_dir = os.environ.get("MSXFI_CONFIG_DIR")
    if env_dir and (Path(env_dir) / "config.json").exists():
        return env_dir

    if model_path:
        cand = Path(model_path).parent
        if (cand / "config.json").exists():
            return str(cand)

    # TODO: 改成你實際的預設 HF 目錄（如果真的需要 fallback）
    default_dir = "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_fp16"
    if (Path(default_dir) / "config.json").exists():
        return default_dir

    raise FileNotFoundError(
        "找不到 config.json。請設定環境變數 MSXFI_CONFIG_DIR 指向含有 config.json 的 HF 目錄，"
        "或確保 model_path 的父資料夾含有 config.json。"
    )

# ---------------------------
# 供 msxFI 呼叫的無參數建模介面
# ---------------------------
def Llama3_2B():
    """
    msxFI 的 fault_injection.dnn_fi() 會呼叫這個名稱來建立空模型。
    這裡會透過 MSXFI_CONFIG_DIR 或 model_path 父資料夾找到對應的 HF config，再建 HF 模型骨架。
    """
    # 沒拿到 model_path，改由環境變數決定
    cfg_dir = _find_config_dir(model_path=None)
    config = LlamaConfig.from_pretrained(cfg_dir)
    model = AutoModelForCausalLM.from_config(config)
    return model

# ---------------------------
# 你原本的介面（可直接讀檔）
# ---------------------------
def _infer_arch_from_state_dict(sd):
    info = {}
    for k in ["model.tok_embeddings.weight", "lm_head.weight", "model.output.weight"]:
        if k in sd:
            info["vocab_size"] = sd[k].shape[0]
            break

    for k in [
        "model.layers.0.attention.wq.weight",
        "model.layers.0.attention.wk.weight",
        "model.layers.0.attention.wo.weight",
        "model.layers.0.feed_forward.w1.weight",
    ]:
        if k in sd:
            info["hidden_size"] = max(sd[k].shape)
            break

    max_layer = -1
    for k in sd.keys():
        if k.startswith("model.layers."):
            try:
                idx = int(k.split(".")[2])
                if idx > max_layer:
                    max_layer = idx
            except:
                pass
    if max_layer >= 0:
        info["num_hidden_layers"] = max_layer + 1

    if "hidden_size" in info:
        hs = info["hidden_size"]
        wq = sd.get("model.layers.0.attention.wq.weight", None)
        wk = sd.get("model.layers.0.attention.wk.weight", None)
        if wq is not None:
            out_dim, in_dim = wq.shape
            prod = max(out_dim, in_dim)
            for n_h in [8, 16, 32, 64]:
                if hs % n_h == 0 and n_h * (hs // n_h) == prod:
                    info["num_attention_heads"] = n_h
                    break
        if wk is not None and "num_attention_heads" in info:
            out_dim, in_dim = wk.shape
            prod = max(out_dim, in_dim)
            head_dim = hs // info["num_attention_heads"]
            if head_dim > 0 and prod % head_dim == 0:
                info["num_key_value_heads"] = prod // head_dim

    w1 = sd.get("model.layers.0.feed_forward.w1.weight", None)
    if w1 is not None:
        info["intermediate_size"] = w1.shape[0]

    return info

def get_model(model_path=None):
    """
    你的原本流程：直接讀 state_dict，並對齊幾個容易不一致的 config 欄位。
    """
    cfg_dir = _find_config_dir(model_path)
    config = LlamaConfig.from_pretrained(cfg_dir)

    sd = None
    if model_path:
        sd = torch.load(model_path, map_location="cpu")
        inferred = _infer_arch_from_state_dict(sd)

        if "vocab_size" in inferred and inferred["vocab_size"] != config.vocab_size:
            print(f"[ADJUST] vocab_size: {config.vocab_size} -> {inferred['vocab_size']}")
            config.vocab_size = inferred["vocab_size"]

        for k in ["hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads","intermediate_size"]:
            if k in inferred and getattr(config, k, None) != inferred[k]:
                print(f"[ADJUST] {k}: {getattr(config,k,None)} -> {inferred[k]}")
                setattr(config, k, inferred[k])

        if getattr(config, "rope_scaling", None) is None:
            config.rope_scaling = {"type": "linear", "factor": 1.0}
        if not hasattr(config, "tie_word_embeddings"):
            config.tie_word_embeddings = False
        if not hasattr(config, "rms_norm_eps"):
            config.rms_norm_eps = 1e-5

    model = AutoModelForCausalLM.from_config(config)

    if sd is not None:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print("⚠️ Missing keys:", missing)
            print("⚠️ Unexpected keys:", unexpected)
            raise RuntimeError("State dict does not match config/architecture. Please align model_def & config.")
        # 嚴格者可再加：model.load_state_dict(sd, strict=True)

    return model

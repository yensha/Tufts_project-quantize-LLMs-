import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoConfig
from peft import PeftModel
import os

# ---------- 設定 ----------
base_model_dir = "meta-llama/Llama-3.2-1B"
lora_output_dir = "./llama3-finetuned-fp16/checkpoint-9705"
merged_model_dir = "./merged_model_fp16"
local_config_dir = "./Llama-3.2-1B/original"
# -------------------------


# 1. 載入 LoRA 模型（量化後）
config = AutoConfig.from_pretrained(local_config_dir)    # 明確指定 config 來源
model = AutoModelForCausalLM.from_pretrained(
    base_model_dir,
    config=config,
    torch_dtype=torch.float16,
    device_map="cpu"
)
model = PeftModel.from_pretrained(model, lora_output_dir)

# 2. 合併 LoRA 權重
merged_model = model.merge_and_unload()

# 3. 儲存為合併後的 full FP16 模型
merged_model.save_pretrained(merged_model_dir)
tokenizer = AutoTokenizer.from_pretrained(base_model_dir, use_fast=False)
tokenizer.save_pretrained(merged_model_dir)
print("I finished!!!", merged_model_dir)
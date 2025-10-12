import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import os

# ---------- 設定 ----------
base_model_dir = "meta-llama/Llama-3.2-1B"
lora_output_dir = "./llama3-4bit-nf4-13/checkpoint-9705"
merged_model_dir = "./merged_model_nf4-13"
requant_model_dir = "./requant_model_nf4-13"
# -------------------------

# 1. 載入 LoRA 模型（量化後）
model = AutoModelForCausalLM.from_pretrained(
    base_model_dir,
    device_map="cpu",
    torch_dtype=torch.float16
)
model = PeftModel.from_pretrained(model, lora_output_dir)

# 2. 合併 LoRA 權重
merged_model = model.merge_and_unload()

# 3. 儲存為合併後的 full FP16 模型
merged_model.save_pretrained(merged_model_dir)
tokenizer = AutoTokenizer.from_pretrained(base_model_dir, use_fast=False)
tokenizer.save_pretrained(merged_model_dir)

# 4. 使用 bitsandbytes 進行 requantization (NF4)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

requantized_model = AutoModelForCausalLM.from_pretrained(
    merged_model_dir,
    quantization_config=quantization_config,
    device_map="auto"
)
requantized_model.save_pretrained(requant_model_dir)
tokenizer.save_pretrained(requant_model_dir)

print(" Merge + Requantize finished!")

from transformers import AutoTokenizer, LlamaConfig, AutoModelForCausalLM
import torch
import os

model_id = "meta-llama/Llama-3.2-1B"   # 原始 base model
ckpt_path = "./llama1b_qat_ckpt/model_step_8400.pt"
save_dir = "./llama1b_qat_ckpt/qat_model_8400_hf"

# 下載並重建 config/tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
config = LlamaConfig.from_pretrained(model_id)

# 重建模型架構
model = AutoModelForCausalLM.from_config(config)

# 載入你的 QAT checkpoint（float32）
state_dict = torch.load(ckpt_path, map_location="cpu")
model.load_state_dict(state_dict, strict=False)
model.eval()

# 儲存為 Hugging Face 格式
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)

print(f"✅ Hugging Face 格式模型已儲存到：{save_dir}")

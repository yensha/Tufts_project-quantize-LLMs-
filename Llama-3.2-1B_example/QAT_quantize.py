from transformers import AutoTokenizer, LlamaConfig, AutoModelForCausalLM
import torch
import torch.ao.quantization as tq
import os

model_id = "meta-llama/Llama-3.2-1B"
ckpt_path = "./llama1b_qat_ckpt/model_step_8400.pt"
save_dir = "./llama1b_qat_ckpt/qat_model_8400_hf"

# 下載 config 與 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
config = LlamaConfig.from_pretrained(model_id)

# 重建模型架構
model = AutoModelForCausalLM.from_config(config)

# 載入你的 QAT checkpoint（float32）
state_dict = torch.load(ckpt_path, map_location="cpu")
model.load_state_dict(state_dict, strict=False)

# ✅ QAT 必須在 train 模式
model.train()

# ===== QAT 轉換為真正量化模型（INT8）=====
model.qconfig = tq.get_default_qat_qconfig("fbgemm")
model_prepared = tq.prepare_qat(model, inplace=False)
model_quantized = tq.convert(model_prepared)

quantized_dir = save_dir + "_quantized"
os.makedirs(quantized_dir, exist_ok=True)
model_quantized.save_pretrained(quantized_dir)
tokenizer.save_pretrained(quantized_dir)

print(f"✅ 已量化並儲存至：{quantized_dir}")

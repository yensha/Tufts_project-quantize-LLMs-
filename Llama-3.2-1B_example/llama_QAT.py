import os
import json
import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from datasets import load_dataset
from torch.optim import AdamW
from torch.nn.utils.rnn import pad_sequence
import torch.ao.quantization as tq
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    LlamaConfig,
)
from peft import LoraConfig, get_peft_model, TaskType
from huggingface_hub import hf_hub_download

# ===== 參數設定 =====
model_id = "meta-llama/Llama-3.2-1B"
output_dir = "./qat_lora_out"
quantized_dir = "./qat_lora_quantized"
max_length = 512
seed = 42
num_epochs = 10
batch_size = 1

# 設定隨機種子
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

# ===== Step 1. 資料載入 =====
dataset = load_dataset("yahma/alpaca-cleaned", split="train[:2000]")
val_dataset = load_dataset("yahma/alpaca-cleaned", split="train[2000:2200]")

# ===== Step 2. Tokenizer =====
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ===== Step 3. 修正 config.json，避免 rope_scaling 錯誤 =====
config_path = hf_hub_download(model_id, "config.json")
with open(config_path, "r") as f:
    config_dict = json.load(f)

if "rope_scaling" in config_dict:
    config_dict["rope_scaling"] = {
        "type": "linear",
        "factor": config_dict["rope_scaling"].get("factor", 32.0),
    }

config = LlamaConfig.from_dict(config_dict)

# ===== Step 4. 載入 model（使用修正後 config） =====
model = AutoModelForCausalLM.from_pretrained(
    model_id, config=config, torch_dtype=torch.bfloat16, device_map="auto"
)

# ===== Step 5. 套用 LoRA =====
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)

# ===== Step 6. 準備 QAT =====
model.train()
model.qconfig = tq.get_default_qat_qconfig("fbgemm")
model = tq.prepare_qat(model)

# ===== Step 7. 數據前處理 =====
def preprocess(example):
    prompt = f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
    tokenized = tokenizer(prompt, padding=False, truncation=True, max_length=max_length, return_tensors="pt")
    tokenized["labels"] = tokenized["input_ids"].clone()
    return tokenized

train_data = [preprocess(e) for e in dataset]
val_data = [preprocess(e) for e in val_dataset]

def collate(batch):
    input_ids = [b["input_ids"].squeeze(0) for b in batch]
    labels = [b["labels"].squeeze(0) for b in batch]
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    return {"input_ids": input_ids, "labels": labels}

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, collate_fn=collate)

# ===== Step 8. 訓練設定 =====
optimizer = AdamW(model.parameters(), lr=5e-5)
best_val_loss = float("inf")
best_model_state = None

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    avg_train_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model(**batch)
            val_loss += outputs.loss.item()
    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")

    # 儲存最佳模型
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_model_state = model.state_dict()

# ===== Step 9. 將最佳模型轉為量化格式並儲存 =====
model.load_state_dict(best_model_state)
model = tq.convert(model.eval(), inplace=True)

os.makedirs(quantized_dir, exist_ok=True)
model.save_pretrained(quantized_dir)
tokenizer.save_pretrained(quantized_dir)

with open(os.path.join(quantized_dir, "config.json"), "w") as f:
    json.dump(config_dict, f, indent=2)

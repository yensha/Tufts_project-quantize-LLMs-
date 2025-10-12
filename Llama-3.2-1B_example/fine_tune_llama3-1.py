import os
import torch
import random
import numpy as np
import json
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, BitsAndBytesConfig
from huggingface_hub import hf_hub_download

# ===== Reproducibility =====
seed = 493029
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

# ===== Model & Config =====
model_id = "meta-llama/Llama-3.2-1B"
local_dir = "./patched_llama3_config"

# Step 1: 下載並 patch config
config_path = hf_hub_download(model_id, "config.json")
with open(config_path, "r") as f:
    cfg = json.load(f)

# Step 2: 移除原有 rope_scaling，重新建立合法格式
cfg.pop("rope_scaling", None)
cfg["rope_scaling"] = {"type": "linear", "factor": 32.0}

# Step 3: 儲存到 local directory
os.makedirs(local_dir, exist_ok=True)
with open(os.path.join(local_dir, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)

# Step 4: 載入 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

# Step 5: 建立量化設定
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

# Step 6: 使用 local patched config 來載入模型
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    config=LlamaConfig.from_pretrained(local_dir),
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# ===== Check trainable parameters =====
model.print_trainable_parameters()
n_all = sum(p.numel() for p in model.parameters())
n_tr  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"All params: {n_all:,} | Trainable: {n_tr:,} ({100*n_tr/n_all:.2f}%)")

# ===== 7) Load dataset =====
dataset = load_dataset("yahma/alpaca-cleaned")

def format_example(example):
    prompt = example["instruction"]
    if example.get("input"):
        prompt += "\n" + example["input"]
    prompt += "\n" + example["output"]
    toks = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=512
    )
    toks["labels"] = toks["input_ids"].copy()
    return toks

tokenized = dataset["train"].map(
    format_example,
    batched=False,
    remove_columns=dataset["train"].column_names
)
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# ===== 8) Training arguments =====
training_args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-5,
    bf16=True,
    output_dir="./llama3-4bit-nf4-493029",
    save_steps=1000,
    logging_steps=100,
    seed=seed,
    report_to="none",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)

# ===== 9) Start training =====
trainer = BnbTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.train()

# ===== 10) Save the model =====
trainer.save_model(training_args.output_dir)
tokenizer.save_pretrained(training_args.output_dir)

# ✅ Also save as .pth
model_name = os.path.basename(training_args.output_dir.rstrip("/"))
save_path = os.path.join(training_args.output_dir, model_name + ".pth")
torch.save(model, save_path)
print(f"✅ Model saved to {save_path}")

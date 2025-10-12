import torch
import random
import numpy as np
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, BitsAndBytesConfig
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType

seed = 13
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

model_id = "meta-llama/Llama-3.2-1B"
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# <<<<<<<<<<<<<<<<<<< 新增量化設定 >>>>>>>>>>>>>>>>>>
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,                         # 啟用 4bit 量化
    bnb_4bit_quant_type="nf4",                 # 可試 "nf4" (Normal Float 4bit) 或 "fp4"
    bnb_4bit_compute_dtype=torch.bfloat16,      # 也可試 torch.bfloat16
    bnb_4bit_use_double_quant=True,            # 啟用二次量化
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    quantization_config=quantization_config
)
# <<<<<<<<<<<<<<<<<<< 新增量化設定結束 >>>>>>>>>>>>>>>>>>

lora_config = LoraConfig(
    r=8, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)

dataset = load_dataset("yahma/alpaca-cleaned")
print(dataset)

def formatting_func(example):
    prompt = example['instruction']
    if example.get('input'):
        prompt += "\n" + example['input']
    prompt += "\n" + example['output']
    tokens = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt"
    )
    return {
        "input_ids": tokens["input_ids"].squeeze(),
        "attention_mask": tokens["attention_mask"].squeeze(),
        "labels": tokens["input_ids"].squeeze(),
    }

tokenized_dataset = dataset["train"].map(formatting_func, batched=False)
print(tokenized_dataset)

training_args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-5,
    bf16=True,   # 注意: 若你用 torch.bfloat16 上面, 這裡可改 bf16=True
    output_dir="./llama3-4bit-nf4-42",
    save_steps=1000,
    logging_steps=100,
    seed=42,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
)
trainer.train()

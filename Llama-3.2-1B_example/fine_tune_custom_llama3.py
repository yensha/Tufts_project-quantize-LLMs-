import logging
import time
import torch
import random
import numpy as np
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    pipeline
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from textwrap import dedent
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# 如有 SFT 相關，需要安裝 trl 套件: pip install trl
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

seed = 42
def seed_everything(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

seed_everything(seed)

PAD_TOKEN = "<|pad|>"
model_id = "meta-llama/Llama-3.2-1B"
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

# 補 pad_token（防止 batch 時錯誤）
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    device_map="auto", 
    torch_dtype="auto", 
    quantization_config=quantization_config
)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.add_special_tokens({"pad_token": PAD_TOKEN})
tokenizer.padding_side = "right"
model.resize_token_embeddings(len(tokenizer))

# custom datasets
dataset = load_dataset("virattt/financial-qa-10k")
print(dataset)
rows = []
for item in dataset["train"]:
    rows.append(
        {
            "question": item["question"],
            "context": item["context"],
            "answer": item["answer"],
        }
    )

df = pd.DataFrame(rows)
print(df.head())
print(df.isnull().sum())

# 格式轉換
def formatting_func(row):
    prompt = dedent(
        f"""
        [INST] {row['question']}

        Information:
        {row['context']}
        [/INST]
        {row['answer']}
        """
    ).strip()
    return prompt

df["text"] = df.apply(formatting_func, axis=1)


def count_tokens(row):
    return len(tokenizer(row["text"], add_special_tokens=True)["input_ids"])

df["num_tokens"] = df.apply(count_tokens, axis=1)
print(df.head())
print(df.text.iloc[0])

plt.hist(df.num_tokens, weights=np.ones(len(df.num_tokens))/len(df.num_tokens))
plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
plt.xlabel("Tokens")
plt.ylabel("Percentage")
plt.show()

# 分割資料集
train = df.sample(n=4000, random_state=seed)
rest = df.drop(train.index)
val = rest.sample(n=500, random_state=seed)
test = rest.drop(val.index).sample(n=100, random_state=seed)
train.to_json("train.json", orient="records", lines=True)
val.to_json("val.json", orient="records", lines=True)
test.to_json("test.json", orient="records", lines=True)

dataset = load_dataset(
    "json",
    data_files={"train": "train.json", "val": "val.json", "test": "test.json"},
)

print(dataset["train"][0]["text"])

# pipeline
from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100,
    temperature=0.6,
    return_full_text=False,
)

def create_test_prompt(data_row):
    return (
        f"[INST] {data_row['question']}\n"
        f"Information:\n{data_row['context']}\n"
        f"[/INST]\n"
    )

row = dataset["test"][0]
prompt = create_test_prompt(row)
print(prompt)

outputs = pipe(prompt)
response = f"""
answer: {row["answer"]}
prediction: {outputs[0]['generated_text']}
"""
print(response)

# 跑所有測試資料
all_rows = []
for row in tqdm(dataset["test"]):
    prompt = create_test_prompt(row)
    outputs = pipe(prompt)
    all_rows.append(
        {
            "question": row["question"],
            "context": row["context"],
            "prompt": prompt,
            "answer": row["answer"],
            "untrained_prediction": outputs[0]["generated_text"],
        }
    )
predictions_df = pd.DataFrame(all_rows)
predictions_df.to_csv("predictions.csv", index=False)

# SFT 訓練準備
collator = DataCollatorForCompletionOnlyLM(
    tokenizer=tokenizer,
    response_template="<|end_header_id|>",
)

lora_config = LoraConfig(
    r=32,
    lora_alpha=16,
    target_modules=[
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

OUTPUT_DIR = "fine_tune_custom_llama3"

sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    dataset_text_field="text",
    max_seq_length=512,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    optim="paged_adamw_8bit",
    logging_steps=10,
    learning_rate=1e-4,
    bf16=True,
    warmup_ratio=0.1,
    save_total_limit=2,
    lr_scheduler_type="constant",
    report_to="tensorboard",
    save_safetensors=True,
    dataset_kwargs={
        "add_special_tokens": False,
        "append_concat_token": False,
    },
    seed=seed
)

trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=dataset["train"],
    eval_dataset=dataset["val"],
    tokenizer=tokenizer,
    data_collator=collator,
)
trainer.train()

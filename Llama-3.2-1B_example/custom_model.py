import argparse
import json
import torch
import sys
import os

# 加入模型定義的路徑
sys.path.append("/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/")
from model_def import Llama3_2B

from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM

# 定義 DummyTokenizer 來繞過 tokenizer 問題（如有正式 tokenizer 請替換）
class DummyTokenizer:
    def __init__(self):
        self.vocab = {f"<tok{i}>": i for i in range(1000)}
        self.vocab["<unk>"] = 0

    def encode(self, text, return_tensors=None):
        return torch.tensor([[self.vocab.get(tok, 0) for tok in text.split()]])
    
    def decode(self, tokens):
        return " ".join([f"<tok{t}>" for t in tokens])

    @property
    def bos_token_id(self):
        return 128000

    @property
    def eos_token_id(self):
        return 128001

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", type=str, required=True, help="Path to .pth file")
    parser.add_argument("--save_dir", type=str, required=True, help="Path to directory containing config.json")
    parser.add_argument("--output_path", type=str, required=True, help="Where to save the output JSON")
    args = parser.parse_args()

    # 載入模型
    model = Llama3_2B()
    state_dict = torch.load(args.pth, map_location="cpu")
    if isinstance(state_dict, dict):
        model.load_state_dict(state_dict)
    else:
        raise ValueError("Invalid model format")

    model.eval()

    # 使用 DummyTokenizer（若有 tokenizer.model 可換掉）
    tokenizer = DummyTokenizer()

    # 包裝成 lm-eval 支援格式，去掉 pretrained 參數，避免錯誤
    model_wrapper = HFLM(tokenizer=tokenizer, model=model)

    # 設定任務與 shots 數量
    results = evaluator.evaluate(
        model=model_wrapper,
        tasks=["mmlu", "arc_challenge"],
        num_fewshot=5,
        batch_size=None,
    )

    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()

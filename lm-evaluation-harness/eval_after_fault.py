import argparse
import json
import torch
import sys

# 加入模型定義的路徑
sys.path.append("/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/")
from model_def import Llama3_2B

from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM  # ✅ 用 HFLM 包裝模型

# ----- DummyTokenizer -----
class DummyTokenizer:
    def __init__(self):
        self.vocab = {}
        self._next_id = 1
        self._eos = 128001

    def encode(self, text, return_tensors=None):
        toks = text.strip().split()
        ids = []
        for t in toks:
            if t not in self.vocab:
                self.vocab[t] = self._next_id
                self._next_id += 1
            ids.append(self.vocab[t])
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, tokens):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv.get(int(t), "<unk>") for t in tokens)

    @property
    def eos_token_id(self):
        return self._eos

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", type=str, required=True, help="Path to .pth file")
    parser.add_argument("--output_path", type=str, required=True, help="Where to save the output JSON")
    parser.add_argument("--max_seq_len", type=int, default=4096)
    args = parser.parse_args()

    # Load model
    model = Llama3_2B()
    state = torch.load(args.pth, map_location="cpu")
    if isinstance(state, dict):
        model.load_state_dict(state, strict=False)
    else:
        raise ValueError("Invalid .pth: expected a state_dict-like object")
    model.eval()

    # Use DummyTokenizer
    tokenizer = DummyTokenizer()

    # ✅ Use HFLM (不要用 CustomModel)
    # ✅ Use HFLM with required `pretrained` arg
    model_wrapper = HFLM(pretrained="meta-llama/Llama-3.2-1B", model=model, tokenizer=tokenizer)


    # Run evaluation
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

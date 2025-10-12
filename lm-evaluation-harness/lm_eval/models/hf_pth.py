import torch
from transformers import AutoTokenizer, LlamaConfig, AutoModelForCausalLM
from lm_eval.api.model import Model
from lm_eval.api.registry import register_model

class HuggingFacePthModel(Model):
    def __init__(self, model_path=None, config_path=None, tokenizer_path=None, **kwargs):
        super().__init__(**kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Load config
        config = LlamaConfig.from_pretrained(config_path)
        
        # 2. Init model architecture (no weights yet)
        model = AutoModelForCausalLM.from_config(config)
        
        # 3. Load weights (state_dict)
        state_dict = torch.load(model_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print("⚠️ Missing keys:", missing)
            print("⚠️ Unexpected keys:", unexpected)
        
        model.to(self.device)
        model.eval()
        self.model = model

        # 4. Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)

    def tok_encode(self, string, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, ids):
        return self.tokenizer.decode(ids)

    def loglikelihood(self, requests):
        res = []
        for context, continuation in requests:
            # 拼接 tokens
            input_ids = self.tok_encode(context)
            target_ids = self.tok_encode(continuation)
            full_ids = input_ids + target_ids

            input_tensor = torch.tensor([full_ids[:-1]], device=self.device)
            with torch.no_grad():
                outputs = self.model(input_tensor)
                logits = outputs.logits  # (batch, seq, vocab)
            
            ll = 0.0
            is_greedy = True
            for i, tgt_id in enumerate(target_ids):
                logp = torch.log_softmax(logits[0, len(input_ids) + i - 1], dim=-1)
                ll += logp[tgt_id].item()
            res.append((ll, is_greedy))
        return res

@register_model("hf_pth")
def hf_pth_model_provider(**kwargs):
    return HuggingFacePthModel(**kwargs)

import argparse
import os
import torch
from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers import AutoTokenizer

def parse_args():
    parser = argparse.ArgumentParser(description="Convert a .pth model to Hugging Face format with tokenizer.")
    parser.add_argument("pth_path", type=str, help="Path to .pth file (entire model instance)")
    parser.add_argument("save_dir", type=str, help="Output directory for Hugging Face model")
    parser.add_argument("--base_tokenizer", type=str, default="meta-llama/Llama-3.2-1B",
                        help="HF model ID to load tokenizer from (default: meta-llama/Llama-3.2-1B)")
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"[INFO] Loading model instance from: {args.pth_path}")
    model = torch.load(args.pth_path, map_location="cpu", weights_only=False)

    if not isinstance(model, LlamaForCausalLM):
        raise TypeError(f"[ERROR] Loaded model is not an instance of LlamaForCausalLM: got {type(model)}")

    # Remove generation_config if present
    if hasattr(model, "generation_config"):
        print("[INFO] Removing generation_config before saving.")
        delattr(model, "generation_config")

    # Save model
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"[INFO] Saving Hugging Face model to: {args.save_dir}")
    model.save_pretrained(args.save_dir)

    # Save tokenizer
    print(f"[INFO] Loading tokenizer from base model: {args.base_tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_tokenizer)
    print(f"[INFO] Saving tokenizer files to: {args.save_dir}")
    tokenizer.save_pretrained(args.save_dir)

    print("Conversion completed successfully!")

if __name__ == "__main__":
    main()

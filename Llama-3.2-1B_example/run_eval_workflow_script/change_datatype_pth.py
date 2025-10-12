from transformers import AutoModelForCausalLM
import torch
import os

model_path = "../merged_model_fp16"
model_name = "merged_model_fp16"

def get_model():
    return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16)

model = get_model()
save_path = os.path.join(model_path, model_name + ".pth")

#save state_dict --> used in run_msxfi_infer
torch.save(model.state_dict(), save_path)

print(f"State_dict saved to {save_path}")

# from transformers import AutoModelForCausalLM, AutoTokenizer

# model = AutoModelForCausalLM.from_pretrained(
#     "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-2025_msxFI",
#     torch_dtype="auto"
# )

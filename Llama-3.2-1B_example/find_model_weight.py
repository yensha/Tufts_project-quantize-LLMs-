import torch

pth_path = "/cluster/tufts/donatolab/cyen07/Llama-3.2-1B_example/merged_model_nf4-42/merged_model_nf4-42.pth"
state_dict = torch.load(pth_path, map_location="cpu")

# 如果是完整模型
if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]

# 印出 key
for k in list(state_dict.keys())[:30]:
    print(k)

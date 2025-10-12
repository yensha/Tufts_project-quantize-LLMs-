import torch
import transformers
from transformers import pipeline, AutoTokenizer, AutoProcessor, Llama4ForConditionalGeneration

model_id = "meta-llama/Llama-3.2-1B"

tokenizer = AutoTokenizer.from_pretrained(model_id)     # used for text-only inference

pipeline = transformers.pipeline(
    "text-generation",
    model = model_id,
    torch_dtype = torch.bfloat16,
    device_map = "auto"
)

sequences = pipeline(
    "The key to life is",
    do_sample = True,
    top_k = 10,
    num_return_sequences = 1,
    eos_token_id = tokenizer.eos_token_id
)

print(sequences)

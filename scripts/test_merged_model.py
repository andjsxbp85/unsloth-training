import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "outputs/ub-sr-02-qwen35-9b-cpt-final-sft-lora-r64-seq16384-merged-bf16"

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True,
)

messages = [
    {"role": "user", "content": "Halo, jawab singkat dalam bahasa Indonesia."}
]

text = tok.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tok(text, return_tensors="pt").to("cuda")

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
    )

print(tok.decode(out[0], skip_special_tokens=False))
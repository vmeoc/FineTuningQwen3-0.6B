import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

model_id = "Qwen/Qwen3-0.6B-Base"

# Nvidia accelerations (enable TF32 on Ampere+ to speed up matmuls)
torch.backends.cuda.matmul.allow_tf32 = True

tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,      # use GPU in FP16
    device_map="cuda",             # place on GPU 0
    attn_implementation="sdpa"     # PyTorch 2.x optimized attention
)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.current_device():", torch.cuda.current_device())
print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))

print("Model device:", next(model.parameters()).device)
if torch.cuda.is_available():
    # Show GPU memory status to diagnose VRAM usage
    print(
        "CUDA memory allocated/reserved (MB):",
        round(torch.cuda.memory_allocated() / (1024**2), 1), "/",
        round(torch.cuda.memory_reserved() / (1024**2), 1)
    )

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tok,
    return_full_text=True
)

messages = [{"role": "user", "content": "Explain Pythagoras' theorem simply in at least 3 sentences."}]
# Qwen often expects a 'chat' format
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

import time
torch.cuda.synchronize() if torch.cuda.is_available() else None
t0 = time.time()
out = pipe(prompt, max_new_tokens=128, do_sample=False)  # deterministic to measure latency
torch.cuda.synchronize() if torch.cuda.is_available() else None
dt = time.time() - t0

print(out[0]["generated_text"])
print(f"Generation latency: {dt:.2f}s")

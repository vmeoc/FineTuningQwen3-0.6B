import time
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel

"""
Load base Qwen3-0.6B-Base + the LoRA adapter (trained with finetune_qlora_dolly.py)
for inference, with simple timing and CUDA logging.
"""

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger("inference")

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
ADAPTER_DIR = "outputs/qlora-dolly"

def main():
    logger.info("torch.cuda.is_available(): %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))

    torch.backends.cuda.matmul.allow_tf32 = True

    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    # Load base model on GPU (fp16 is fine), then attach the adapter
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()

    pipe = pipeline("text-generation", model=model, tokenizer=tok, return_full_text=False)

    messages = [{"role": "user", "content": "Explain Pythagoras' theorem in simple terms."}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if torch.cuda.is_available():
        logger.info(
            "CUDA mem alloc/reserved (MB) before gen: %s / %s",
            round(torch.cuda.memory_allocated() / (1024**2), 1),
            round(torch.cuda.memory_reserved() / (1024**2), 1),
        )

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    out = pipe(prompt, max_new_tokens=128, do_sample=True, temperature=0.7)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    dt = time.time() - t0

    print(out[0]["generated_text"])
    logger.info("Latency: %.2fs", dt)

if __name__ == "__main__":
    main()

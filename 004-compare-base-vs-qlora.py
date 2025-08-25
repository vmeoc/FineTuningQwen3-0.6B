import time
import logging
from typing import List, Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel

"""
compare_base_vs_lora.py

Goal: load the base Qwen3-0.6B-Base and the fine-tuned (LoRA) versions,
run a small suite of "differentiating" prompts, and print side-by-side
answers (with latencies) under two decoding modes:
- strict (greedy) for comparability
- creative (sampling) to test robustness to instructions

The code is documented step by step for learning purposes.
"""

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger("compare")

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
ADAPTER_DIR = "outputs/qlora-dolly"  # Path to your trained LoRA adapter

# "Differentiating" prompts (chat format). We keep the same text for A/B.
TEST_PROMPTS: List[Dict[str, Any]] = [
    {
        "name": "JSON_strict",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Return ONLY valid JSON with keys: "
                    "title (str), steps (array of 5 strings), warnings (array of 2 strings). "
                    "Topic: 'Migration Flask -> FastAPI'. No other output."
                ),
            }
        ],
    },
    {
        "name": "Style_tone",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain merge sort to a 12-year-old, max 4 sentences, "
                    "friendly tone, no code examples."
                ),
            }
        ],
    },
    {
        "name": "Multiple_constraints",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Summarize this text in 3 bullet points; each bullet ≤ 12 words; "
                    "avoid the verb 'to be'; keep the numbers; no intro or conclusion.\n\n"
                    "Text: Python 3.12 significantly improves runtime performance, "
                    "introduces new optimizers, and simplifies type annotations."
                ),
            }
        ],
    },
    {
        "name": "Lesson_plan_markdown",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Produce a course plan in Markdown: H1 title, H2 objectives, "
                    "H2 outline (5 items). Nothing else."
                ),
            }
        ],
    },
]

# Two generation configs: strict vs creative.
GEN_CONFIGS = {
    "strict": {
        "do_sample": False,
        "max_new_tokens": 256,
    },
    "creative": {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "max_new_tokens": 512,
        "min_new_tokens": 150,
    },
}


def build_pipe(model, tok, return_full_text=False):
    """Create a text-generation pipeline for a given model.

    - return_full_text=False to compare only the answer without reprinting the prompt.
    """
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
        return_full_text=return_full_text,
    )


def run_suite(model, tok, pipes: Dict[str, Any], prompts: List[Dict[str, Any]], cfg_name: str, gen_kwargs: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Run all prompts with a given generation config.

    Returns a dict: {prompt_name: {"text": str, "latency": float}}
    """
    results = {}
    for item in prompts:
        name = item["name"]
        messages = item["messages"]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # Synchronize to measure generation time only
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        out = pipes[cfg_name](prompt, **gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t0

        text = out[0]["generated_text"] if isinstance(out, list) else str(out)
        results[name] = {"text": text, "latency": dt}
    return results


def print_side_by_side(results_base: Dict[str, Dict[str, Any]], results_lora: Dict[str, Dict[str, Any]], cfg_name: str):
    """Print results side by side in a readable way."""
    title = f"===== Mode: {cfg_name} ====="
    print("\n" + title)
    print("=" * len(title))
    for name in results_base.keys():
        rb = results_base[name]
        rl = results_lora[name]
        print(f"\n--- Prompt: {name} ---")
        print(f"[Base]  (latency {rb['latency']:.2f}s)\n{rb['text']}\n")
        print(f"[LoRA]  (latency {rl['latency']:.2f}s)\n{rl['text']}\n")


def free_cuda():
    """Free GPU memory as much as possible between model loads."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main():
    logger.info("torch.cuda.is_available(): %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
    torch.backends.cuda.matmul.allow_tf32 = True

    # Shared tokenizer for consistency
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    # 1) BASE model
    logger.info("Loading BASE model: %s", MODEL_ID)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        attn_implementation="sdpa",
    )
    base.eval()

    # Pipelines per config (avoid re-passing ignored kwargs)
    pipes_base = {cfg: build_pipe(base, tok, return_full_text=False) for cfg in GEN_CONFIGS}

    # 2) LoRA model (loaded after to avoid VRAM saturation)
    logger.info("Running prompts on BASE (all configs)...")
    results_base = {}
    for cfg_name, gen_kwargs in GEN_CONFIGS.items():
        results_base[cfg_name] = run_suite(base, tok, pipes_base, TEST_PROMPTS, cfg_name, gen_kwargs)

    del base
    free_cuda()

    logger.info("Loading BASE+LoRA from: %s", ADAPTER_DIR)
    lora = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        attn_implementation="sdpa",
    )
    lora = PeftModel.from_pretrained(lora, ADAPTER_DIR)
    lora.eval()

    pipes_lora = {cfg: build_pipe(lora, tok, return_full_text=False) for cfg in GEN_CONFIGS}

    logger.info("Running prompts on LoRA (all configs)...")
    results_lora = {}
    for cfg_name, gen_kwargs in GEN_CONFIGS.items():
        results_lora[cfg_name] = run_suite(lora, tok, pipes_lora, TEST_PROMPTS, cfg_name, gen_kwargs)

    # Side-by-side display
    for cfg_name in GEN_CONFIGS.keys():
        print_side_by_side(results_base[cfg_name], results_lora[cfg_name], cfg_name)

    logger.info("Done.")


if __name__ == "__main__":
    main()

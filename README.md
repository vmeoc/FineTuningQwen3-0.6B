# QLoRA Fine-tuning of Qwen3-0.6B-Base on Dolly

This guide explains step by step how to fine-tune the base model `Qwen/Qwen3-0.6B-Base` on the `databricks/databricks-dolly-15k` dataset with QLoRA, and how to load the adapter for inference.

The project contains:
- `002-qlora-fine-tuning.py`: highly commented QLoRA fine-tuning script
- `003-Qwen3-fine-tuned.py`: inference script (base + LoRA adapter)
- `001-Qwen3-base-query.py`: quick test script for the base model (no fine-tuning)
- `004-compare-base-vs-qlora.py`: side-by-side comparison between base and LoRA using a prompt suite

## 1) Prerequisites

- Nvidia GPU (ideally >= 8 GB VRAM)
- CUDA drivers installed and PyTorch with CUDA support
- Python and `uv` (or `pip`) to manage the environment

Install dependencies:

```bash
uv pip install -r requirements.txt
# or
pip install -r requirements.txt
```

On WSL, it's recommended to run the project from an ext4 partition (e.g. `/home/...`) instead of `/mnt/c/...` for better I/O performance.

## 2) Run the QLoRA fine-tuning

The script loads the model in 4-bit (`bitsandbytes`) and trains only LoRA adapters (base weights stay frozen). This makes it feasible on ~8 GB VRAM.

```bash
uv run 002-qlora-fine-tuning.py
# or
python 002-qlora-fine-tuning.py
```

Outputs and the adapter are written to `outputs/qlora-dolly/`.

### What the script does (teaching summary)

- Loads the tokenizer and base model in 4-bit via `BitsAndBytesConfig`.
- Prepares the model for k-bit training (`prepare_model_for_kbit_training`).
- Attaches LoRA layers (`get_peft_model`) to attention and MLP modules.
- Downloads Dolly and formats each sample with the tokenizer `chat_template` (`apply_chat_template`).
- Uses Hugging Face `Trainer` (manual tokenization + LM collator) for a simple, compatible SFT training.
- Logs GPU memory usage and training progress regularly.
- Saves the LoRA adapter (not the base model).

Key tunables in `QLoRAConfig` (top of the script):
- `max_seq_length`, `lora_r`, `lora_alpha`, `lora_dropout`, `learning_rate`, `gradient_accumulation_steps`, etc.

## 3) Monitor logs and check the GPU

The script prints:
- `torch.cuda.is_available()` and the GPU name
- GPU memory allocated/reserved (MB) at regular intervals
- Training steps and checkpoints

You can increase verbosity by changing the logging level in `002-qlora-fine-tuning.py`.

## 4) Use the adapter for inference

After training, load the base model + LoRA adapter:

```bash
uv run 003-Qwen3-fine-tuned.py
# or
python 003-Qwen3-fine-tuned.py
```

Edit the prompt inside the script if needed. By default, generation uses `do_sample=True, temperature=0.7`.

## 5) Tips and troubleshooting

- If VRAM is tight, reduce `max_seq_length`, increase `gradient_accumulation_steps`, or lower `lora_r`.
- If you're on WSL with a `/mnt/c/...` path, consider moving the project and HF cache under `/home/...`.
- Verify that `bitsandbytes` loads in 4-bit (the log shows quantization).
- If BF16 is not supported by your GPU, set `bnb_4bit_compute_dtype` to "float16" in `QLoRAConfig`.

## 6) Output structure

- `outputs/qlora-dolly/adapter_config.json`
- `outputs/qlora-dolly/adapter_model.safetensors`
- Tokenizer copy for versioning

## 7) Essential steps (TL;DR)

1. Install requirements
2. Run `002-qlora-fine-tuning.py`
3. Wait for completion (logs display progress and GPU usage)
4. Run `003-Qwen3-fine-tuned.py` to test

## 8) Compare base vs QLoRA

To quickly compare the base and LoRA models on "differentiating" prompts:

```bash
uv run 004-compare-base-vs-qlora.py
# or
python 004-compare-base-vs-qlora.py
```

The script runs prompts with two decoding configurations (strict/creative) and prints side-by-side answers with latency.

Happy fine-tuning!

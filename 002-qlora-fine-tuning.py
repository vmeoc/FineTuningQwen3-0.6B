import os
import time
import logging
from dataclasses import dataclass
from typing import Dict, List


"""
QLoRA fine-tuning script for Qwen3-0.6B-Base on the Databricks Dolly dataset.

We:
- Load the BASE model in 4-bit (QLoRA prerequisites) with bitsandbytes.
- Prepare it for k-bit training and attach LoRA adapters.
- Format Dolly samples into a chat-like prompt using the tokenizer's chat template.
- Fine-tune only the adapters (base weights frozen), logging GPU stats along the way.
- Save the LoRA adapter to output_dir (base model is not saved to reduce disk usage).

This file is heavily commented for teaching purposes.
"""

# -----------------------------
# Logging setup
# -----------------------------
logger = logging.getLogger("qlora")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


def check_cuda_and_log(torch_mod):
    """Log CUDA availability and GPU name using a provided torch module."""
    logger.info(f"torch.cuda.is_available(): {torch_mod.cuda.is_available()}")
    if torch_mod.cuda.is_available():
        dev = torch_mod.cuda.current_device()
        name = torch_mod.cuda.get_device_name(dev)
        logger.info(f"Using CUDA device {dev}: {name}")
        logger.info(
            "GPU mem allocated/reserved (MB): %s / %s",
            round(torch_mod.cuda.memory_allocated() / (1024**2), 1),
            round(torch_mod.cuda.memory_reserved() / (1024**2), 1),
        )


# -----------------------------
# Config dataclass to keep things tidy
# -----------------------------
@dataclass
class QLoRAConfig:
    model_id: str = "Qwen/Qwen3-0.6B-Base"
    dataset_name: str = "databricks/databricks-dolly-15k"
    output_dir: str = "outputs/qlora-dolly"

    # Tokenization / template
    max_seq_length: int = 1024  # keep moderate for 8GB VRAM

    # LoRA hyperparams (common good defaults)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = None  # will default to common modules

    # Trainer hyperparams
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200

    # 4-bit config
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"  # or "float16" if BF16 unsupported
    bnb_4bit_quant_type: str = "nf4"  # best for LLMs
    bnb_4bit_use_double_quant: bool = True


CFG = QLoRAConfig()


# -----------------------------
# Dataset formatting
# -----------------------------
INSTRUCTION_KEY = "instruction"
CONTEXT_KEY = "context"
RESPONSE_KEY = "response"


def format_dolly_to_chat(tokenizer, sample: Dict) -> str:
    """Turn Dolly sample into a single chat-formatted string using the model's template.

    We create a simple 1-turn dialogue: user (instruction + optional context), assistant (the reference response).
    We'll only feed the concatenated prompt as input to be learned; SFTTrainer will handle labels.
    """
    instruction = sample.get(INSTRUCTION_KEY, "").strip()
    context = sample.get(CONTEXT_KEY, "").strip()
    response = sample.get(RESPONSE_KEY, "").strip()

    user_content = instruction
    if context:
        user_content += f"\nContext:\n{context}"

    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": response},
    ]

    # apply_chat_template returns a string when tokenize=False
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,  # we are training on full turns incl. assistant
    )
    return rendered


# -----------------------------
# Main training routine
# -----------------------------

def main():
    # Early log: startup marker
    logger.info("Starting finetune_qlora_dolly.py ...")

    # Time the import of torch explicitly (it can be heavy)
    t_torch0 = time.time()
    import importlib
    torch = importlib.import_module("torch")
    logger.info("Imported torch in %.2fs", time.time() - t_torch0)

    # We want CUDA info as soon as possible (after torch import only)
    check_cuda_and_log(torch)

    # Enable TF32 for extra speed on Ampere+
    torch.backends.cuda.matmul.allow_tf32 = True

    # Defer heavy imports to AFTER CUDA log, with timing
    t_import0 = time.time()
    logger.info("Importing datasets/transformers/peft ...")
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
        TrainerCallback,
        Trainer,
        DataCollatorForLanguageModeling,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    logger.info("Imports done in %.2fs", time.time() - t_import0)

    # Define GPU logging callback here (needs TrainerCallback and torch)
    class GPULogCallback(TrainerCallback):
        def __init__(self, log_every: int = 50):
            self.log_every = log_every

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % self.log_every == 0 and torch.cuda.is_available():
                logging.getLogger("qlora").info(
                    "Step %d - GPU mem alloc/reserved (MB): %s / %s",
                    state.global_step,
                    round(torch.cuda.memory_allocated() / (1024**2), 1),
                    round(torch.cuda.memory_reserved() / (1024**2), 1),
                )

    logger.info("Loading tokenizer: %s", CFG.model_id)
    tok = AutoTokenizer.from_pretrained(CFG.model_id, use_fast=True)
    # Some tokenizers may not have a pad token; align pad with eos if missing
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    # 4-bit quantization config for QLoRA
    compute_dtype = (
        torch.bfloat16 if CFG.bnb_4bit_compute_dtype == "bfloat16" else torch.float16
    )
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=CFG.use_4bit,
        bnb_4bit_use_double_quant=CFG.bnb_4bit_use_double_quant,
        bnb_4bit_quant_type=CFG.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    logger.info("Loading base model (4-bit) for QLoRA: %s", CFG.model_id)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        CFG.model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",  # let accelerate place it; usually cuda:0 here
        attn_implementation="sdpa",
    )
    logger.info("Base model loaded in %.2fs", time.time() - t0)

    # Ensure training-friendly setup
    t1 = time.time()
    model = prepare_model_for_kbit_training(model)
    logger.info("prepare_model_for_kbit_training done in %.2fs", time.time() - t1)

    # Choose LoRA target modules; common names for Qwen/transformer-like blocks.
    target_modules = CFG.lora_target_modules or [
        "q_proj", "k_proj", "v_proj", "o_proj",  # attention
        "gate_proj", "up_proj", "down_proj",      # MLP
    ]
    lora_config = LoraConfig(
        r=CFG.lora_r,
        lora_alpha=CFG.lora_alpha,
        lora_dropout=CFG.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    logger.info("Attaching LoRA adapters: %s", target_modules)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # log how many params will be trained

    # Load the Dolly dataset
    logger.info("Loading dataset: %s", CFG.dataset_name)
    t_ds0 = time.time()
    ds = load_dataset(CFG.dataset_name)
    logger.info("Dataset loaded in %.2fs", time.time() - t_ds0)

    # Map to chat-formatted strings
    logger.info("Formatting dataset to chat prompts (this can take a bit)")
    def _map_fn(examples: Dict[str, List[str]]):
        texts = [format_dolly_to_chat(tok, {k: examples[k][i] for k in examples}) for i in range(len(examples[INSTRUCTION_KEY]))]
        return {"text": texts}

    t_map0 = time.time()
    ds = ds.map(
        _map_fn,
        batched=True,
        remove_columns=ds["train"].column_names,
        desc="Applying chat template",
    )
    logger.info("Dataset mapped in %.2fs", time.time() - t_map0)

    # Teaching note:
    # We do not use a "completion-only" collator here.
    # We tokenize the "text" field and use a standard LM collator (labels = input_ids).
    # This is acceptable for a first QLoRA attempt. To train only the assistant turns,
    # you'd need a specialized collator compatible with your TRL/transformers versions.

    # Training args chosen to fit in 8GB VRAM with QLoRA
    training_args = TrainingArguments(
        output_dir=CFG.output_dir,
        learning_rate=CFG.learning_rate,
        weight_decay=CFG.weight_decay,
        num_train_epochs=CFG.num_train_epochs,
        per_device_train_batch_size=CFG.per_device_train_batch_size,
        gradient_accumulation_steps=CFG.gradient_accumulation_steps,
        warmup_ratio=CFG.warmup_ratio,
        logging_steps=CFG.logging_steps,
        save_steps=CFG.save_steps,
        fp16=(compute_dtype == torch.float16),
        bf16=(compute_dtype == torch.bfloat16),
        optim="paged_adamw_32bit",
        report_to=["none"],  # we log to stdout via logging
        gradient_checkpointing=True,  # reduce memory, slower but helpful on 8GB
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
    )

    # Tokenize the dataset text and create labels = input_ids (causal LM)
    def _tok_fn(examples: Dict[str, List[str]]):
        enc = tok(
            examples["text"],
            max_length=CFG.max_seq_length,
            truncation=True,
            padding=False,
        )
        enc["labels"] = [ids[:] for ids in enc["input_ids"]]
        return enc

    t_tok0 = time.time()
    ds_tok = ds["train"].map(
        _tok_fn,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )
    logger.info("Tokenized train dataset in %.2fs", time.time() - t_tok0)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok,
        data_collator=data_collator,
        callbacks=[GPULogCallback(log_every=CFG.logging_steps)],
    )

    logger.info("Starting training...")
    check_cuda_and_log(torch)
    trainer.train()

    logger.info("Saving LoRA adapter to: %s", CFG.output_dir)
    trainer.model.save_pretrained(CFG.output_dir)
    tok.save_pretrained(CFG.output_dir)

    logger.info("Done. To use for inference, load base + adapter from %s", CFG.output_dir)


if __name__ == "__main__":
    main()

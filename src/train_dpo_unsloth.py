import os, json
from dataclasses import dataclass
import torch
from datasets import load_dataset
from transformers import TrainingArguments
from peft import LoraConfig
from unsloth import FastLanguageModel
from trl import DPOTrainer
from chat_templates import format_chat

CFG_PATH = "config/training_dpo.json"

@dataclass
class CFG:
    base_model: str
    output_dir: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    learning_rate: float
    num_train_epochs: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    max_prompt_len: int
    max_response_len: int
    bf16: bool
    fp16: bool
    use_4bit: bool
    bnb_4bit_quant_type: str
    beta: float
    warmup_ratio: float
    logging_steps: int
    save_strategy: str
    report_to: str
    train_csv: str

def load_cfg() -> CFG:
    with open(CFG_PATH) as f:
        c = json.load(f)
    return CFG(**c)

def to_dpo_format(ex):
    # For TRL DPOTrainer: fields must be 'prompt', 'chosen', 'rejected' strings.
    # We keep 'prompt' as raw; build chat-wrapped strings at collate time by adding [/INST] boundary.
    return {
        "prompt": ex["prompt"],
        "chosen": ex["chosen"],
        "rejected": ex["rejected"],
    }

def main():
    cfg = load_cfg()
    os.makedirs(cfg.output_dir, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = cfg.base_model,
        max_seq_length = cfg.max_prompt_len + cfg.max_response_len,
        load_in_4bit = cfg.use_4bit,
        dtype = torch.float16 if cfg.fp16 else None
    )
    FastLanguageModel.for_training(model)

    peft_cfg = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
    )
    model = FastLanguageModel.get_peft_model(model, peft_cfg)

    ds = load_dataset("csv", data_files={"train": cfg.train_csv})["train"]
    ds = ds.map(to_dpo_format, remove_columns=[c for c in ds.column_names if c not in ["prompt","chosen","rejected"]])

    # Wrap prompts with chat template at runtime:
    def prompt_wrap(batch):
        return [format_chat(p, None) for p in batch]

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        logging_steps=cfg.logging_steps,
        save_strategy=cfg.save_strategy,
        warmup_ratio=cfg.warmup_ratio,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        report_to=cfg.report_to,
    )

    dpo = DPOTrainer(
        model=model,
        ref_model=None,                  # TRL will create a frozen ref under the hood for PEFT models
        beta=cfg.beta,
        train_dataset=ds,
        tokenizer=tokenizer,
        args=args,
        max_prompt_length=cfg.max_prompt_len,
        max_length=cfg.max_prompt_len + cfg.max_response_len,
        # Provide a function to turn raw 'prompt' into chat-ready 'prompt'
        formatting_func=lambda prompts: prompt_wrap(prompts)
    )

    dpo.train()
    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[OK] DPO LoRA adapters saved → {cfg.output_dir}")

if __name__ == "__main__":
    main()

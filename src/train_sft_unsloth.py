import os, json
from dataclasses import dataclass
from typing import Dict, Any
import torch
from datasets import load_dataset
from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import LoraConfig
from unsloth import FastLanguageModel
from chat_templates import format_chat

CFG_PATH = "config/training_sft.json"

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
    max_seq_len: int
    bf16: bool
    fp16: bool
    use_4bit: bool
    bnb_4bit_quant_type: str
    warmup_ratio: float
    logging_steps: int
    save_steps: int
    save_strategy: str
    report_to: str
    train_csv: str

def load_cfg() -> CFG:
    with open(CFG_PATH) as f:
        c = json.load(f)
    return CFG(**c)

def make_supervised_text(prompt: str, response: str) -> str:
    return format_chat(prompt, response)

def tokenize_function(example, tokenizer, max_len):
    text = make_supervised_text(example["prompt"], example["response"])
    toks = tokenizer(
        text, truncation=True, max_length=max_len, padding="max_length", return_tensors=None
    )
    # Mask user and system tokens (everything before assistant text) by finding assistant start:
    # Simple heuristic: labels = input_ids copy; mask until the end of '[/INST]' token
    ids = toks["input_ids"]
    labels = ids.copy()
    # Find closing tag token IDs
    close = tokenizer("[/INST]", add_special_tokens=False)["input_ids"]
    # Find first occurrence
    def find_subseq(a, b):
        for i in range(len(a)-len(b)+1):
            if a[i:i+len(b)] == b:
                return i + len(b)
        return 0
    cutoff = find_subseq(ids, close)
    for i in range(cutoff):
        labels[i] = -100
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    labels = [(-100 if t == pad_id else t) for t in labels]
    toks["labels"] = labels
    return toks

def main():
    cfg = load_cfg()
    os.makedirs(cfg.output_dir, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = cfg.base_model,
        max_seq_length = cfg.max_seq_len,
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
    tokenized = ds.map(
        lambda e: tokenize_function(e, tokenizer, cfg.max_seq_len),
        remove_columns=ds.column_names
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_strategy=cfg.save_strategy,
        warmup_ratio=cfg.warmup_ratio,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        report_to=cfg.report_to,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=collator,
        tokenizer=tokenizer
    )
    trainer.train()

    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[OK] SFT LoRA adapters saved → {cfg.output_dir}")

if __name__ == "__main__":
    main()

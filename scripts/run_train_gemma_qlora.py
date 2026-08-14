"""QLoRA fine-tune Sarvam/Gemma3 Kashmiri models for En→Kas (path to 15–20 geo).

Uses Omarrran/koshur-kouter-ks-en_v1 (merged) or sarvamai/sarvam-translate as base.
A4000 16GB: 4-bit QLoRA, short sequences, small batch.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import torch
from datasets import load_from_disk
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent

PROMPT = (
    "Translate the following English text to Kashmiri (Perso-Arabic script).\n"
    "English: {src}\n"
    "Kashmiri:"
)


def format_example(src: str, tgt: str) -> str:
    return PROMPT.format(src=src.strip()) + " " + tgt.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Omarrran/koshur-kouter-ks-en_v1")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "hf" / "en_ks_ultrashort")
    ap.add_argument("--output", type=Path, default=ROOT / "models" / "gemma_qlora_ultrashort")
    ap.add_argument("--run-id", default="R030_gemma")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--max-train-samples", type=int, default=80000)
    args = ap.parse_args()

    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"[{args.run_id}] Loading data {args.data}")
    ds = load_from_disk(str(args.data))
    if args.max_train_samples > 0:
        n = min(args.max_train_samples, len(ds["train"]))
        ds["train"] = ds["train"].shuffle(seed=42).select(range(n))

    print(f"[{args.run_id}] Loading 4-bit {args.model}")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def tokenize(batch):
        texts = [format_example(s, t) for s, t in zip(batch["source"], batch["target"])]
        out = tok(
            texts,
            truncation=True,
            max_length=args.max_seq_len,
            padding=False,
        )
        return out

    drop = [c for c in ds["train"].column_names if c not in ("source", "target")]
    tokenized = ds.map(tokenize, batched=True, remove_columns=["source", "target"] + drop, desc="tok_gemma")

    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False, pad_to_multiple_of=8)
    n_train = len(tokenized["train"])
    steps_per_epoch = max(1, n_train // (args.batch_size * args.grad_accum))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_steps * 0.03))
    targs = TrainingArguments(
        output_dir=str(args.output),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        fp16=True,
        logging_steps=20,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        max_grad_norm=0.3,
    )
    print(f"[{args.run_id}] Train={len(tokenized['train'])} Val={len(tokenized['validation'])}")
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
    )
    trainer.train()
    final = args.output / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(final)
    print(f"[{args.run_id}] Saved {final}")


if __name__ == "__main__":
    main()

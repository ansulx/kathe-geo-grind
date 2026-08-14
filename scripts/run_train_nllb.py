"""NLLB-200 distilled 600M LoRA fine-tune for En→Kashmiri (kas_Arab).

Research basis: fine-tuning NLLB on En-Kas raised BLEU ~6 → ~18 in published work,
which is the score band needed for geo mean ~14–20 (sqrt(18*35)≈25).
"""

from __future__ import annotations

import os

# Broken TF install on this machine crashes transformers.data imports — force torch-only.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SRC_LANG = "eng_Latn"
TGT_LANG = "kas_Arab"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "hf" / "en_ks_gold")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "nllb_lora_gold")
    parser.add_argument("--run-id", default="R010_nllb")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--no-grad-checkpoint", action="store_true", help="Faster if VRAM allows")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Continue training an existing LoRA checkpoint (stage-2 FT)",
    )
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"[{args.run_id}] Loading dataset {args.data}")
    dataset = load_from_disk(str(args.data))
    if args.max_train_samples > 0:
        n = min(args.max_train_samples, len(dataset["train"]))
        dataset["train"] = dataset["train"].select(range(n))

    print(f"[{args.run_id}] Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    # NLLB forced BOS for target language
    forced_bos = tokenizer.convert_tokens_to_ids(TGT_LANG)
    model.config.forced_bos_token_id = forced_bos

    if args.adapter_path is not None:
        print(f"[{args.run_id}] Continue LoRA from {args.adapter_path}")
        model = PeftModel.from_pretrained(model, str(args.adapter_path), is_trainable=True)
        model.print_trainable_parameters()
    else:
        lora = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            bias="none",
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    def tokenize(batch: dict) -> dict:
        model_inputs = tokenizer(
            batch["source"],
            max_length=args.max_source_length,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=batch["target"],
            max_length=args.max_target_length,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print(f"[{args.run_id}] Tokenizing...")
    # drop extra columns if present
    drop_cols = [c for c in dataset["train"].column_names if c not in ("source", "target")]
    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["source", "target"] + drop_cols,
        desc="tokenize_nllb",
    )

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding="longest")

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        save_total_limit=2,
        predict_with_generate=False,
        report_to="none",
        dataloader_num_workers=0,
        gradient_checkpointing=not args.no_grad_checkpoint,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        max_grad_norm=1.0,
    )

    meta = {
        "run_id": args.run_id,
        "model": args.model,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "train_rows": len(tokenized["train"]),
        "val_rows": len(tokenized["validation"]),
        "forced_bos": TGT_LANG,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (run_dir / "train_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{args.run_id}] Train={meta['train_rows']} Val={meta['val_rows']} -> {args.output}")

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        tokenizer=tokenizer,
    )
    trainer.train()
    final = args.output / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    print(f"[{args.run_id}] Saved NLLB LoRA to {final}")


if __name__ == "__main__":
    main()

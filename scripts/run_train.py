"""LoRA fine-tuning IndicTrans2 on A4000 16GB — research config."""

from __future__ import annotations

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

from kathe.indic_processor import IndicProcessor, SRC_LANG, TGT_LANG


class PreprocessCallback:
    def __init__(self) -> None:
        self.ip = IndicProcessor(inference=False)

    def __call__(self, examples: dict) -> dict:
        sources = self.ip.preprocess_batch(
            examples["source"], src_lang=SRC_LANG, tgt_lang=TGT_LANG, is_target=False
        )
        targets = self.ip.preprocess_batch(
            examples["target"], src_lang=SRC_LANG, tgt_lang=TGT_LANG, is_target=True
        )
        return {"source": sources, "target": targets}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ai4bharat/indictrans2-en-indic-1B")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "hf" / "en_ks")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "lora_stage1")
    parser.add_argument("--run-id", default="R001")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-target-length", type=int, default=96)
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 = all")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Stage 2: continue from stage-1 LoRA checkpoint (e.g. models/lora_stage1/final)",
    )
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"[{args.run_id}] Loading dataset from {args.data}")
    dataset = load_from_disk(str(args.data))
    if args.max_train_samples > 0:
        dataset["train"] = dataset["train"].select(range(min(args.max_train_samples, len(dataset["train"]))))

    preprocess = PreprocessCallback()
    print(f"[{args.run_id}] Indic preprocess map...")
    dataset = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="indic_preprocess",
    )

    print(f"[{args.run_id}] Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    lora = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        bias="none",
    )
    if args.adapter_path and args.adapter_path.exists():
        print(f"[{args.run_id}] Loading stage-1 adapter from {args.adapter_path}")
        model = PeftModel.from_pretrained(model, str(args.adapter_path), is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    # Required for LoRA + gradient checkpointing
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
    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["source", "target"],
        desc="tokenize",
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
        gradient_checkpointing=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
    )

    meta = {
        "run_id": args.run_id,
        "model": args.model,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "train_rows": len(tokenized["train"]),
        "val_rows": len(tokenized["validation"]),
        "args": vars(args) | {"data": str(args.data), "output": str(args.output)},
    }
    (run_dir / "train_config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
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
    final_dir = args.output / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(final_dir)
    print(f"[{args.run_id}] Saved LoRA adapter to {final_dir}")


if __name__ == "__main__":
    main()

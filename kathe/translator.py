"""IndicTrans2 En→Indic translator optimized for A4000."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from kathe.indic_processor import IndicProcessor, SRC_LANG, TGT_LANG


@dataclass
class GenerationConfig:
    max_length: int = 96
    num_beams: int = 4
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 3
    batch_size: int = 16


class EnIndicTranslator:
    def __init__(
        self,
        model_name: str = "ai4bharat/indictrans2-en-indic-1B",
        device: str | None = None,
        dtype: torch.dtype = torch.float16,
        adapter_path: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = IndicProcessor(inference=True)
        # Always load tokenizer from base model — adapter dir can break IndicTrans tokenizer init
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def translate(
        self,
        sentences: Iterable[str],
        config: GenerationConfig | None = None,
    ) -> list[str]:
        cfg = config or GenerationConfig()
        sentences = list(sentences)
        outputs: list[str] = []

        for i in range(0, len(sentences), cfg.batch_size):
            batch = sentences[i : i + cfg.batch_size]
            preprocessed = self.processor.preprocess_batch(
                batch, src_lang=SRC_LANG, tgt_lang=TGT_LANG
            )
            inputs = self.tokenizer(
                preprocessed,
                truncation=True,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
            ).to(self.device)

            generated = self.model.generate(
                **inputs,
                max_length=cfg.max_length,
                num_beams=cfg.num_beams,
                length_penalty=cfg.length_penalty,
                no_repeat_ngram_size=cfg.no_repeat_ngram_size,
                use_cache=True,
            )
            decoded = self.tokenizer.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )
            outputs.extend(self.processor.postprocess_batch(decoded, lang=TGT_LANG))
            del inputs, generated
            if self.device == "cuda":
                torch.cuda.empty_cache()

        return outputs

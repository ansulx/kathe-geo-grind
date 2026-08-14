"""IndicTrans2 preprocessing — uses OfficialIndicProcessor, IndicTransToolkit, or fallback.

CRITICAL: Never run English MosesTokenizer on Kashmiri/Arabic targets — that inserts
spaces around diacritics and permanently poisons fine-tuning.
"""

from __future__ import annotations

import re
from typing import List

try:
    from kathe.official_processor import (
        FLORES_CODES,
        OfficialIndicProcessor,
        SRC_LANG,
        TGT_LANG,
    )

    HAS_OFFICIAL = True
    _OfficialProcessor = OfficialIndicProcessor
except ImportError:
    try:
        from IndicTransToolkit.processor import IndicProcessor as _OfficialProcessor

        HAS_OFFICIAL = True
        SRC_LANG = "eng_Latn"
        TGT_LANG = "kas_Arab"
        FLORES_CODES = {"eng_Latn": "en", "kas_Arab": "ur", "hin_Deva": "hi"}
    except ImportError:
        HAS_OFFICIAL = False
        _OfficialProcessor = None  # type: ignore[misc, assignment]
        SRC_LANG = "eng_Latn"
        TGT_LANG = "kas_Arab"
        FLORES_CODES = {"eng_Latn": "en", "kas_Arab": "ur", "hin_Deva": "hi"}

from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

FLORES_TO_ISO = FLORES_CODES

# Combining marks used in Kashmiri / Arabic script
_COMBINING = (
    r"\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED"
    r"\u08D3-\u08FF"
)
_ARABIC_CHARS = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
# Only collapse spaces *around* a lone combining mark: "X ٘ Y" -> "X٘Y"
_SPACED_COMBINING = re.compile(
    rf"(?<=[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF])\s+([{_COMBINING}])\s+(?=[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF])"
)
# Space before combining mark mid-word: "X ٘Y" -> "X٘Y"
_SPACE_BEFORE_COMBINING = re.compile(
    rf"(?<=[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF])\s+([{_COMBINING}])(?=[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF])"
)


def _is_mostly_arabic(text: str) -> bool:
    arab = len(_ARABIC_CHARS.findall(text))
    return arab >= max(1, len(re.sub(r"\s+", "", text)) // 3)


def fix_arabic_spacing(text: str) -> str:
    """Remove erroneous spaces around Arabic/Kashmiri combining marks (keep word spaces)."""
    text = text.replace(" ؟", "؟").replace(" ۔", "۔").replace(" ،", "،")
    text = text.replace("ٮ۪", "ؠ")
    text = _SPACED_COMBINING.sub(r"\1", text)
    text = _SPACE_BEFORE_COMBINING.sub(r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class IndicProcessor:
    """Drop-in compatible with IndicTransToolkit for en→kas_Arab."""

    def __init__(self, inference: bool = True) -> None:
        self.inference = inference
        if HAS_OFFICIAL:
            self._impl = _OfficialProcessor(inference=inference)
            return

        self._impl = None
        self._en_tok = MosesTokenizer(lang="en")
        self._en_detok = MosesDetokenizer(lang="en")
        self._en_norm = MosesPunctNormalizer(lang="en")
        try:
            from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
            from indicnlp.tokenize import indic_detokenize, indic_tokenize
            from indicnlp.transliterate.unicode_transliterate import (
                UnicodeIndicTransliterator,
            )

            self._xliterator = UnicodeIndicTransliterator()
            self._indic_detokenize = indic_detokenize.trivial_detokenize
            self._indic_tokenize = indic_tokenize.trivial_tokenize
            # Urdu normalizer needs urduhack; fall back to identity if missing
            try:
                self._indic_normalizer = IndicNormalizerFactory().get_normalizer("ur")
            except Exception:
                self._indic_normalizer = None
        except ImportError as exc:
            raise ImportError(
                "Install indic-nlp-library and sacremoses, or build IndicTransToolkit."
            ) from exc

    def preprocess_batch(
        self,
        batch: List[str],
        src_lang: str = SRC_LANG,
        tgt_lang: str = TGT_LANG,
        is_target: bool = False,
        visualize: bool = False,
    ) -> List[str]:
        if self._impl is not None:
            return self._impl.preprocess_batch(
                batch,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                is_target=is_target,
                visualize=visualize,
            )

        out: List[str] = []
        for sent in batch:
            sent = re.sub(r"\s+", " ", str(sent).strip())
            if is_target:
                # TARGET side: keep Perso-Arabic intact. Do NOT Moses-tokenize.
                # Do NOT Indic-tokenize either — tokenizers insert spaces around diacritics.
                lang_for_text = tgt_lang
                script = lang_for_text.split("_")[-1]
                if script in ("Arab", "Aran") or _is_mostly_arabic(sent):
                    out.append(fix_arabic_spacing(sent))
                else:
                    iso = FLORES_TO_ISO.get(lang_for_text, "hi")
                    if self._indic_normalizer is not None:
                        try:
                            sent = self._indic_normalizer.normalize(sent)
                        except Exception:
                            pass
                    processed = " ".join(self._indic_tokenize(sent, iso))
                    out.append(processed)
            else:
                # SOURCE English
                norm = self._en_norm.normalize(sent)
                tokens = self._en_tok.tokenize(norm, escape=False)
                processed = " ".join(tokens)
                out.append(f"{src_lang} {tgt_lang} {processed}")
        return out

    def postprocess_batch(
        self,
        batch: List[str],
        lang: str = TGT_LANG,
        visualize: bool = False,
        num_return_sequences: int = 1,
        skip_transliterate_if_arabic: bool = True,
    ) -> List[str]:
        if self._impl is not None:
            kwargs = {
                "lang": lang,
                "visualize": visualize,
                "num_return_sequences": num_return_sequences,
            }
            if hasattr(self._impl, "postprocess_batch"):
                import inspect

                sig = inspect.signature(self._impl.postprocess_batch)
                if "skip_transliterate_if_arabic" in sig.parameters:
                    kwargs["skip_transliterate_if_arabic"] = skip_transliterate_if_arabic
            return self._impl.postprocess_batch(batch, **kwargs)

        script = lang.split("_")[-1] if "_" in lang else ""
        iso = FLORES_TO_ISO.get(lang, "ur")
        out: List[str] = []
        for sent in batch:
            sent = str(sent).strip()
            # If already Perso-Arabic, do NOT run hi→ur transliteration (corrupts text).
            if skip_transliterate_if_arabic and (
                script in ("Arab", "Aran") or _is_mostly_arabic(sent)
            ):
                out.append(fix_arabic_spacing(sent))
                continue

            sent = fix_arabic_spacing(sent)
            try:
                xlated = self._xliterator.transliterate(sent, "hi", iso)
                out.append(fix_arabic_spacing(self._indic_detokenize(xlated, iso)))
            except Exception:
                out.append(fix_arabic_spacing(sent))
        return out

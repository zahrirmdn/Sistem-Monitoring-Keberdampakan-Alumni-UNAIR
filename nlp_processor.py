"""
nlp_processor.py — NLP Processing Module
==========================================
Two core capabilities:

1. **Named Entity Recognition (NER)**
   Extracts PERSON entities from Indonesian news text.
   Strategy (prioritized):
     a) Try loading the spaCy ``xx_ent_wiki_sm`` multilingual model (has NER).
     b) Fall back to a HuggingFace multilingual NER pipeline
        (``Davlan/xlm-roberta-base-ner-hrl``).
     c) If everything fails, return an empty list and log the error.

2. **Sentiment Analysis**
   Uses the HuggingFace model
   ``w11wo/indonesian-roberta-base-sentiment-classifier``
   to classify text as *Positive*, *Neutral*, or *Negative*.

Public API
----------
  process_dataframe(df)  → adds "mentioned_alumni" and "sentiment" columns.
  extract_persons(text)  → list of PERSON entity strings.
  analyse_sentiment(text) → "Positive" | "Neutral" | "Negative".
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

# ---------------------------------------------------------------------------
# Lazy-loaded globals (instantiated once via helper functions)
# ---------------------------------------------------------------------------
_FAILED = "__FAILED__"          # Sentinel: marks a permanently failed load
_spacy_nlp = None               # spaCy Language object (or None)
_hf_ner_pipeline = None         # HuggingFace NER pipeline (or None)
_hf_sentiment_pipeline = None   # HuggingFace sentiment pipeline


# ===========================================================================
# NER: spaCy or HuggingFace fallback
# ===========================================================================

def _load_spacy_model():
    """Try to load a spaCy model that supports NER.

    We prefer ``xx_ent_wiki_sm`` (multilingual, ships with entity recognition).
    If not installed, we return None and the caller will fall back to HF.
    """
    global _spacy_nlp
    if _spacy_nlp is not None:
        return None if _spacy_nlp is _FAILED else _spacy_nlp

    try:
        import spacy  # noqa: E402

        # Attempt the multilingual model first.
        try:
            _spacy_nlp = spacy.load("xx_ent_wiki_sm")
            logger.info("spaCy model 'xx_ent_wiki_sm' loaded successfully.")
            return _spacy_nlp
        except OSError:
            logger.warning(
                "spaCy model 'xx_ent_wiki_sm' not found. "
                "Install with: python -m spacy download xx_ent_wiki_sm"
            )

        # Fallback: blank Indonesian model — no NER, so return None.
        logger.info("No spaCy NER model available; will use HuggingFace fallback.")
        _spacy_nlp = _FAILED
        return None

    except ImportError:
        logger.warning("spaCy is not installed.")
        _spacy_nlp = _FAILED
        return None


def _load_hf_ner_pipeline():
    """Load a HuggingFace token-classification (NER) pipeline.

    Model: ``Davlan/xlm-roberta-base-ner-hrl`` — multilingual NER that
    covers Indonesian reasonably well.

    Uses ``use_fast=False`` for the tokenizer to avoid a compatibility
    bug in transformers ≥ 4.45 with XLM-RoBERTa's fast tokenizer.
    """
    global _hf_ner_pipeline
    if _hf_ner_pipeline is not None:
        return None if _hf_ner_pipeline is _FAILED else _hf_ner_pipeline

    try:
        from transformers import (  # noqa: E402
            AutoModelForTokenClassification,
            AutoTokenizer,
            pipeline,
        )

        _model_name = "Davlan/xlm-roberta-base-ner-hrl"
        tokenizer = AutoTokenizer.from_pretrained(_model_name, use_fast=False)
        model = AutoModelForTokenClassification.from_pretrained(_model_name)
        _hf_ner_pipeline = pipeline(
            "token-classification",
            model=model,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
            device=-1,  # Force CPU — MPS has meta-tensor issues
        )
        logger.info("HuggingFace NER pipeline loaded (xlm-roberta NER).")
        return _hf_ner_pipeline

    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load HuggingFace NER pipeline: %s", exc)
        _hf_ner_pipeline = _FAILED
        return None


def extract_persons(text: str) -> List[str]:
    """Extract PERSON entities from *text*.

    Falls through: spaCy → HuggingFace → empty list.

    Parameters
    ----------
    text : str
        The news title + description (concatenated) to analyse.

    Returns
    -------
    list[str]
        Deduplicated list of person names found.
    """
    if not text or not text.strip():
        return []

    names: List[str] = []

    # --- Strategy A: spaCy ---------------------------------------------------
    nlp = _load_spacy_model()
    if nlp is not None:
        doc = nlp(text)
        names = list({ent.text.strip() for ent in doc.ents if ent.label_ == "PER"})
        if names:
            return sorted(names)

    # --- Strategy B: HuggingFace NER -----------------------------------------
    ner = _load_hf_ner_pipeline()
    if ner is not None:
        try:
            results = ner(text[:512])  # transformers have a token limit
            names = list(
                {
                    r["word"].strip()
                    for r in results
                    if r["entity_group"] == "PER" and len(r["word"].strip()) > 1
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("HuggingFace NER inference failed: %s", exc)

    # --- Blacklist Filter ----------------------------------------------------
    # Model NER akan mengekstrak SEMUA nama orang. Kita filter nama-nama
    # tokoh nasional populer yang sering muncul di berita tapi bukan alumni.
    blacklist = {
        "jokowi", "prabowo", "anies", "ganjar", "mahfud", "gibran", "sby",
        "susilo bambang yudhoyono", "megawati", "jusuf kalla", "khofifah",
        "emil dardak", "erick thohir", "bahlil", "luhut"
    }

    filtered_names = []
    for name in names:
        # Ignore if the name is too short or in blacklist
        name_lower = name.lower()
        is_blacklisted = any(bl in name_lower for bl in blacklist)
        if not is_blacklisted and len(name) > 2:
            filtered_names.append(name)

    return sorted(list(set(filtered_names)))


# ===========================================================================
# Sentiment Analysis
# ===========================================================================

# Label mapping — the model outputs labels like "positive", "negative",
# "neutral"; we normalise to title-case for display.
_SENTIMENT_MAP = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
}


def _load_sentiment_pipeline():
    """Load the Indonesian RoBERTa sentiment classifier from HuggingFace."""
    global _hf_sentiment_pipeline
    if _hf_sentiment_pipeline is not None:
        return None if _hf_sentiment_pipeline is _FAILED else _hf_sentiment_pipeline

    try:
        from transformers import pipeline  # noqa: E402

        _hf_sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="w11wo/indonesian-roberta-base-sentiment-classifier",
            device=-1,  # Force CPU — MPS has meta-tensor issues
        )
        logger.info("HuggingFace sentiment pipeline loaded.")
        return _hf_sentiment_pipeline

    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load sentiment pipeline: %s", exc)
        _hf_sentiment_pipeline = _FAILED
        return None


def analyse_sentiment(text: str) -> str:
    """Classify *text* as Positive, Neutral, or Negative.

    Parameters
    ----------
    text : str
        Indonesian text (title + description).

    Returns
    -------
    str
        One of ``"Positive"``, ``"Neutral"``, ``"Negative"``, or
        ``"Unknown"`` on error.
    """
    if not text or not text.strip():
        return "Unknown"

    pipe = _load_sentiment_pipeline()
    if pipe is None:
        return "Unknown"

    try:
        # Truncate to 512 chars to stay within model limits.
        result = pipe(text[:512])
        raw_label = result[0]["label"].lower()
        return _SENTIMENT_MAP.get(raw_label, raw_label.title())

    except Exception as exc:  # noqa: BLE001
        logger.error("Sentiment inference failed: %s", exc)
        return "Unknown"


# ===========================================================================
# DataFrame processor — combines NER + sentiment
# ===========================================================================

def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich a scraped DataFrame with NLP columns.

    Adds:
      • ``mentioned_alumni``  — list[str] of PERSON names
      • ``sentiment``         — Positive / Neutral / Negative / Unknown

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``title_or_text`` column (unified hybrid schema).
        For backward compatibility, also supports legacy ``title`` +
        ``description`` columns.

    Returns
    -------
    pd.DataFrame
        The same DataFrame with two new columns appended.
    """
    if df.empty:
        df["mentioned_alumni"] = pd.Series(dtype="object")
        df["sentiment"] = pd.Series(dtype="str")
        return df

    logger.info("Processing %d items through NLP pipeline …", len(df))

    # Build the text column for NLP input.
    # Support both new unified schema and legacy schema.
    if "title_or_text" in df.columns:
        combined_texts = df["title_or_text"].fillna("")
    else:
        # Legacy fallback: title + description
        combined_texts = (
            df["title"].fillna("") + ". " + df["description"].fillna("")
        )

    # --- NER ----------------------------------------------------------------
    logger.info("Running Named Entity Recognition …")
    df["mentioned_alumni"] = combined_texts.apply(extract_persons)

    # --- Sentiment ----------------------------------------------------------
    logger.info("Running Sentiment Analysis …")
    df["sentiment"] = combined_texts.apply(analyse_sentiment)

    logger.info("NLP processing complete.")
    return df


# ---------------------------------------------------------------------------
# Quick manual test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample = pd.DataFrame(
        {
            "title": [
                "Alumni UNAIR Dr. Budi Santoso Raih Penghargaan Internasional",
                "Universitas Airlangga Gelar Wisuda Ke-180",
            ],
            "date": ["1 jam lalu", "2 hari lalu"],
            "description": [
                "Dr. Budi Santoso, lulusan Fakultas Kedokteran UNAIR, menerima penghargaan dari WHO.",
                "Sebanyak 1.200 mahasiswa diwisuda pada upacara yang dihadiri Rektor Prof. Mohammad Nasih.",
            ],
            "link": [
                "https://example.com/1",
                "https://example.com/2",
            ],
        }
    )
    result = process_dataframe(sample)
    print(result[["title", "mentioned_alumni", "sentiment"]].to_string())

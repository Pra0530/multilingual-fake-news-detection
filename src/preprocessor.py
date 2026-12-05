"""Text cleaning, script verification, deduplication, and 70/15/15 stratified splitting."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SCHEMA_COLUMNS,
    TEST_CSV,
    TEST_RATIO,
    TRAIN_CSV,
    TRAIN_RATIO,
    UNIFIED_CSV,
    UNSEEN_TELUGU_CSV,
    VAL_CSV,
    VAL_RATIO,
)
from src.data_loader import DatasetLoader, fix_mojibake

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
GUJARATI_RE = re.compile(r"[\u0A80-\u0AFF]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass
class NewsArticle:
    """Represents a single standardized news record."""

    text: str
    language: str
    label: int
    source: str

    @staticmethod
    def clean_text(raw: str) -> str:
        text = fix_mojibake(raw)
        text = unicodedata.normalize("NFC", text)
        text = HTML_TAG_RE.sub(" ", text)
        text = URL_RE.sub(" ", text)
        text = WHITESPACE_RE.sub(" ", text).strip()
        return text

    @staticmethod
    def verify_script(text: str, language: str) -> bool:
        """Verify text contains sufficient characters of the declared language script."""
        if not text or len(text) < 20:
            return False
        if language in ("hi", "mr"):
            return len(DEVANAGARI_RE.findall(text)) >= 10
        if language == "te":
            return len(TELUGU_RE.findall(text)) >= 10
        if language == "gu":
            return len(GUJARATI_RE.findall(text)) >= 10
        if language == "ta":
            return len(TAMIL_RE.findall(text)) >= 8
        if language == "ml":
            return len(MALAYALAM_RE.findall(text)) >= 8
        if language in ("en", "hinglish", "tenglish"):
            return len(LATIN_RE.findall(text)) >= 15
        return False


class Preprocessor:
    """Standardizes, deduplicates, verifies, and splits multi-source news datasets."""

    def __init__(
        self,
        train_ratio: float = TRAIN_RATIO,
        val_ratio: float = VAL_RATIO,
        test_ratio: float = TEST_RATIO,
        random_seed: int = RANDOM_SEED,
    ) -> None:
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

    @staticmethod
    def _text_hash(text: str) -> str:
        norm = re.sub(r"\W+", "", text.lower())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    def standardize(self, df: pd.DataFrame, verify_language: bool = True) -> pd.DataFrame:
        """Clean text, enforce schema, verify script, and drop exact/near duplicates."""
        if df.empty:
            return pd.DataFrame(columns=SCHEMA_COLUMNS)

        out = df[SCHEMA_COLUMNS].copy()
        out["text"] = out["text"].fillna("").astype(str).apply(NewsArticle.clean_text)
        out["language"] = out["language"].astype(str).str.lower().str.strip()
        out["label"] = out["label"].astype(int)
        out["source"] = out["source"].astype(str).str.strip()

        if verify_language:
            mask = [
                NewsArticle.verify_script(txt, lang)
                for txt, lang in zip(out["text"], out["language"])
            ]
            out = out[mask].copy()
        else:
            out = out[out["text"].str.len() >= 25].copy()

        # Deduplicate across all sources to eliminate story leakage
        out["_hash"] = out["text"].apply(self._text_hash)
        out = out.drop_duplicates(subset=["_hash"]).drop(columns=["_hash"]).reset_index(drop=True)
        return out

    def split_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Stratified 70/15/15 split by (language, label, source)."""
        strat_key = df["language"] + "_" + df["label"].astype(str) + "_" + df["source"]
        # Fall back to language_label if any stratum has < 3 samples
        counts = strat_key.value_counts()
        if (counts < 3).any():
            strat_key = df["language"] + "_" + df["label"].astype(str)

        train_df, temp_df = train_test_split(
            df,
            test_size=(self.val_ratio + self.test_ratio),
            random_state=self.random_seed,
            stratify=strat_key,
        )

        temp_strat = temp_df["language"] + "_" + temp_df["label"].astype(str) + "_" + temp_df["source"]
        if (temp_strat.value_counts() < 2).any():
            temp_strat = temp_df["language"] + "_" + temp_df["label"].astype(str)
        if (temp_strat.value_counts() < 2).any():
            temp_strat = None

        rel_test = self.test_ratio / (self.val_ratio + self.test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=rel_test,
            random_state=self.random_seed,
            stratify=temp_strat,
        )
        return (
            train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True),
        )


    @staticmethod
    def extract_headline_slice(text: str, max_words: int = 24) -> str:
        """Extract the lead sentence / headline-length slice for short-claim domain adaptation."""
        if not text:
            return ""
        # Split on sentence boundaries (English period, Hindi danda, or newline)
        parts = re.split(r"[।.!?\n]+", text.strip())
        lead = parts[0].strip() if parts else text.strip()
        words = lead.split()
        if len(words) > max_words:
            lead = " ".join(words[:max_words])
        elif len(words) < 6 and len(parts) > 1:
            lead = " ".join((lead + " " + parts[1].strip()).split()[:max_words])
        return lead.strip()

    def augment_short_headlines(self, train_df: pd.DataFrame, max_per_lang: int = 1200) -> pd.DataFrame:
        """Augment training split only with headline-length slices for E4 short-claim generalization."""
        aug_rows: list[dict] = []
        for lang in sorted(train_df["language"].unique()):
            sub = train_df[train_df["language"] == lang]
            if len(sub) > max_per_lang:
                sub = sub.sample(n=max_per_lang, random_state=self.random_seed)
            for row in sub.itertuples(index=False):
                if len(row.text) > 180:
                    headline = self.extract_headline_slice(row.text)
                    if NewsArticle.verify_script(headline, row.language):
                        aug_rows.append(
                            {
                                "text": headline,
                                "language": row.language,
                                "label": int(row.label),
                                "source": f"{row.source}_headline_aug",
                            }
                        )
        if not aug_rows:
            return train_df
        aug_df = pd.DataFrame(aug_rows, columns=SCHEMA_COLUMNS)
        combined = pd.concat([train_df, aug_df], ignore_index=True)
        combined["_hash"] = combined["text"].apply(self._text_hash)
        combined = combined.drop_duplicates(subset=["_hash"]).drop(columns=["_hash"]).reset_index(drop=True)
        return combined


def run_preprocessing(max_english_rows: int = 20000, augment_headlines: bool = True) -> dict:
    """Run full Phase 2 standardization and save processed CSVs."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    loader = DatasetLoader()
    raw_multi, raw_unseen_te = loader.load_all(max_english_rows=max_english_rows)

    prep = Preprocessor()
    clean_multi = prep.standardize(raw_multi, verify_language=True)
    clean_unseen_te = prep.standardize(raw_unseen_te, verify_language=True)

    # Ensure zero leakage between multi-source pool and unseen E4 Telugu set
    seen_hashes = set(clean_multi["text"].apply(Preprocessor._text_hash))
    clean_unseen_te = clean_unseen_te[
        ~clean_unseen_te["text"].apply(Preprocessor._text_hash).isin(seen_hashes)
    ].reset_index(drop=True)

    train_df, val_df, test_df = prep.split_data(clean_multi)
    if augment_headlines:
        train_df = prep.augment_short_headlines(train_df, max_per_lang=1500)

    clean_multi.to_csv(UNIFIED_CSV, index=False)
    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    clean_unseen_te.to_csv(UNSEEN_TELUGU_CSV, index=False)

    summary = {
        "raw_multi_rows": len(raw_multi),
        "clean_multi_rows": len(clean_multi),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "unseen_telugu_e4_rows": len(clean_unseen_te),
        "by_language_label": clean_multi.groupby(["language", "label"]).size().to_dict(),
        "by_source": clean_multi.groupby("source").size().to_dict(),
    }
    return summary


if __name__ == "__main__":
    stats = run_preprocessing()
    print("Preprocessing complete:", stats)

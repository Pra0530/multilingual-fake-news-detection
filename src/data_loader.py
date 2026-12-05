"""DatasetLoader for multi-source English, Hindi, and Telugu fake news corpora."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (
    ENGLISH_DIR,
    HINDI_ALT_DIR,
    MALAYALAM_DIR,
    SCHEMA_COLUMNS,
    TAMIL_DIR,
    TELUGU_ALT_FILE,
    ZENODO_EXTRACTED_DIR,
)


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text mistakenly decoded as mixed Latin-1/CP1252."""
    if not isinstance(text, str) or not text:
        return ""
    if "à°" in text or "à±" in text or "à¤" in text or "à¥" in text or "â€" in text:
        buf = bytearray()
        for ch in text:
            code = ord(ch)
            if code < 256:
                buf.append(code)
            else:
                try:
                    buf.extend(ch.encode("cp1252"))
                except UnicodeEncodeError:
                    buf.extend(ch.encode("utf-8"))
        try:
            return buf.decode("utf-8")
        except UnicodeDecodeError:
            return buf.decode("utf-8", errors="replace")
    return text


class DatasetLoader:
    """Loads and harmonizes raw datasets into the unified schema (text, language, label, source)."""

    def __init__(
        self,
        zenodo_dir: Path = ZENODO_EXTRACTED_DIR,
        hindi_alt_dir: Path = HINDI_ALT_DIR,
        english_dir: Path = ENGLISH_DIR,
        tamil_dir: Path = TAMIL_DIR,
        malayalam_dir: Path = MALAYALAM_DIR,
        telugu_alt_file: Path = TELUGU_ALT_FILE,
    ) -> None:
        self.zenodo_dir = Path(zenodo_dir)
        self.hindi_alt_dir = Path(hindi_alt_dir)
        self.english_dir = Path(english_dir)
        self.tamil_dir = Path(tamil_dir)
        self.malayalam_dir = Path(malayalam_dir)
        self.telugu_alt_file = Path(telugu_alt_file)

    def _load_txt_folder(self, folder: Path, language: str, label: int, source: str) -> list[dict]:
        rows: list[dict] = []
        if not folder.exists():
            return rows
        for file_path in sorted(folder.glob("*.txt")):
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if text:
                rows.append(
                    {
                        "text": text,
                        "language": language,
                        "label": int(label),
                        "source": source,
                    }
                )
        return rows

    def load_zenodo(self) -> pd.DataFrame:
        """Load Zenodo 2024 Hindi, Telugu, Gujarati, and Marathi Fake/Real datasets (1=Fake, 0=Real)."""
        rows: list[dict] = []
        mapping = [
            ("Hindi_fake_news", "hi", 1),
            ("Hindi_real_news", "hi", 0),
            ("Telugu_fake_news", "te", 1),
            ("Telugu_real_news", "te", 0),
            ("Gujarati_fake_news", "gu", 1),
            ("Gujarati_real_news", "gu", 0),
            ("Marathi_fake_news", "mr", 1),
            ("Marathi_real_news", "mr", 0),
        ]
        for subdir, lang, label in mapping:
            rows.extend(self._load_txt_folder(self.zenodo_dir / subdir, lang, label, "zenodo_2024"))
        return pd.DataFrame(rows, columns=SCHEMA_COLUMNS)

    def load_hindi_alt(self) -> pd.DataFrame:
        """Load 2025 Hindi alt CSV datasets (fake_news.csv & true_news.csv)."""
        frames: list[pd.DataFrame] = []
        files = [
            (self.hindi_alt_dir / "hindi_fake_news.csv", 1),
            (self.hindi_alt_dir / "hindi_true_news.csv", 0),
        ]
        for path, label in files:
            if not path.exists():
                continue
            df = pd.read_csv(path)
            title = df.get("full_title", pd.Series([""] * len(df))).fillna("").astype(str)
            body = df.get("long_description", df.get("short_description", pd.Series([""] * len(df)))).fillna("").astype(str)
            combined = (title.str.strip() + " " + body.str.strip()).str.strip()
            frames.append(
                pd.DataFrame(
                    {
                        "text": combined,
                        "language": "hi",
                        "label": int(label),
                        "source": "hindi_alt_2025",
                    }
                )
            )
        if not frames:
            return pd.DataFrame(columns=SCHEMA_COLUMNS)
        return pd.concat(frames, ignore_index=True)[SCHEMA_COLUMNS]

    def load_english(self, max_per_split: Optional[int] = None) -> pd.DataFrame:
        """Load English TSV splits and invert labels (raw 1=Real,0=Fake -> unified 1=Fake,0=Real)."""
        frames: list[pd.DataFrame] = []
        for split_name in ("train.tsv", "validation.tsv", "test.tsv"):
            path = self.english_dir / split_name
            if not path.exists():
                continue
            df = pd.read_csv(path, sep="\t")
            if max_per_split is not None and len(df) > max_per_split:
                df = df.sample(n=max_per_split, random_state=42)
            title = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
            body = df.get("text", pd.Series([""] * len(df))).fillna("").astype(str)
            combined = (title.str.strip() + " " + body.str.strip()).str.strip()
            # Harmonize: raw 1=Real -> 0, raw 0=Fake -> 1
            harmonized_label = 1 - df["label"].astype(int)
            frames.append(
                pd.DataFrame(
                    {
                        "text": combined,
                        "language": "en",
                        "label": harmonized_label,
                        "source": "english_isot",
                    }
                )
            )
        if not frames:
            return pd.DataFrame(columns=SCHEMA_COLUMNS)
        return pd.concat(frames, ignore_index=True)[SCHEMA_COLUMNS]

    def load_tamil(self) -> pd.DataFrame:
        """Load Tamil fake news datasets (TamilFakeAndRealNew.csv + Tamil-News-Headlines.csv)."""
        frames: list[pd.DataFrame] = []
        path_full = self.tamil_dir / "TamilFakeAndRealNew.csv"
        if path_full.exists():
            df = pd.read_csv(path_full)
            frames.append(
                pd.DataFrame(
                    {
                        "text": df["Tamil"].fillna("").astype(str),
                        "language": "ta",
                        "label": df["Is Fake"].astype(int),
                        "source": "tamil_news_2022",
                    }
                )
            )
        path_head = self.tamil_dir / "Tamil-News-Headlines.csv"
        if path_head.exists():
            df_h = pd.read_csv(path_head)
            frames.append(
                pd.DataFrame(
                    {
                        "text": df_h["News"].fillna("").astype(str),
                        "language": "ta",
                        "label": df_h["Authenticity"].astype(int),
                        "source": "tamil_headlines_short",
                    }
                )
            )
        if not frames:
            return pd.DataFrame(columns=SCHEMA_COLUMNS)
        return pd.concat(frames, ignore_index=True)[SCHEMA_COLUMNS]

    def load_malayalam(self) -> pd.DataFrame:
        """Load DravidianLangTech EACL 2024 Malayalam Fake News datasets."""
        frames: list[pd.DataFrame] = []
        for fname in ("Task-1_trainset.csv", "Task-1_devset.csv", "Task-1-testset.csv"):
            path = self.malayalam_dir / fname
            if not path.exists():
                continue
            df = pd.read_csv(path)
            labels = df["label"].astype(str).str.strip().str.lower().map(lambda x: 1 if x == "fake" else 0)
            frames.append(
                pd.DataFrame(
                    {
                        "text": df["text"].fillna("").astype(str),
                        "language": "ml",
                        "label": labels,
                        "source": "dravidian_eacl_2024",
                    }
                )
            )
        if not frames:
            return pd.DataFrame(columns=SCHEMA_COLUMNS)
        return pd.concat(frames, ignore_index=True)[SCHEMA_COLUMNS]

    def load_telugu_unseen(self) -> pd.DataFrame:
        """Load independent Telugu.xlsx for E4 cross-source evaluation, repairing mojibake."""
        if not self.telugu_alt_file.exists():
            return pd.DataFrame(columns=SCHEMA_COLUMNS)
        df = pd.read_excel(self.telugu_alt_file)
        df["text"] = df["text"].fillna("").astype(str).apply(fix_mojibake)
        df["language"] = "te"
        df["label"] = df["label"].astype(int)
        df["source"] = "telugu_alt_e4"
        return df[SCHEMA_COLUMNS]

    def load_all(self, max_english_rows: Optional[int] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (multi_source_df, unseen_telugu_e4_df)."""
        zenodo_df = self.load_zenodo()
        hindi_alt_df = self.load_hindi_alt()
        tamil_df = self.load_tamil()
        malayalam_df = self.load_malayalam()
        max_per_split = max_english_rows // 3 if max_english_rows else None
        english_df = self.load_english(max_per_split=max_per_split)

        parts = [df for df in (zenodo_df, hindi_alt_df, tamil_df, malayalam_df, english_df) if not df.empty]
        multi_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SCHEMA_COLUMNS)
        unseen_te_df = self.load_telugu_unseen()
        return multi_df, unseen_te_df

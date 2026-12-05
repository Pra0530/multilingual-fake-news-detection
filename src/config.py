"""Central configuration for paths, schemas, models, and E1-E4 benchmarks."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models_saved"
RESULTS_DIR = ROOT_DIR / "results"

# Raw dataset paths
ZENODO_EXTRACTED_DIR = RAW_DATA_DIR / "zenodo" / "extracted"
HINDI_ALT_DIR = RAW_DATA_DIR / "hindi_alt"
ENGLISH_DIR = RAW_DATA_DIR / "english"
TAMIL_DIR = RAW_DATA_DIR / "tamil"
MALAYALAM_DIR = RAW_DATA_DIR / "malayalam"
TELUGU_ALT_FILE = RAW_DATA_DIR / "telugu_alt" / "Telugu.xlsx"

# Processed dataset files
UNIFIED_CSV = PROCESSED_DATA_DIR / "unified_dataset.csv"
TRAIN_CSV = PROCESSED_DATA_DIR / "train.csv"
VAL_CSV = PROCESSED_DATA_DIR / "val.csv"
TEST_CSV = PROCESSED_DATA_DIR / "test.csv"
UNSEEN_TELUGU_CSV = PROCESSED_DATA_DIR / "unseen_telugu_e4.csv"

# Unified schema
SCHEMA_COLUMNS = ["text", "language", "label", "source"]
LABEL_MAP = {0: "Real", 1: "Fake"}
SUPPORTED_LANGUAGES = ("en", "hi", "te", "gu", "mr", "ta", "ml", "hinglish", "tenglish")

# Split ratios (70 / 15 / 15 as defined in PPT)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Transformer model identifiers (from PPT + Code-Mixed Expansion)
XLMR_MODEL_NAME = "xlm-roberta-base"
MBERT_MODEL_NAME = "bert-base-multilingual-cased"
INDICBERT_MODEL_NAME = "ai4bharat/indic-bert"
MURIL_MODEL_NAME = "google/muril-base-cased"

# Saved model artifact paths
TFIDF_MODEL_PATH = MODELS_DIR / "tfidf_baseline.joblib"
XLMR_MODEL_DIR = MODELS_DIR / "xlmr_finetuned"
MBERT_MODEL_DIR = MODELS_DIR / "mbert_finetuned"
MURIL_MODEL_DIR = MODELS_DIR / "muril_finetuned"
CALIBRATION_PATH = RESULTS_DIR / "temperature_calibration.json"
E1_TFIDF_MODEL_PATH = MODELS_DIR / "e1_zenodo_tfidf.joblib"

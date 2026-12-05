# Multi-Dataset Cross-Lingual Fake News Detection System

A standardized, explainable, multi-source NLP system for detecting fake news across **English (EN)**, **Hindi (HI)**, and **Telugu (TE)** using **TF-IDF + Logistic Regression**, **Fine-tuned XLM-RoBERTa**, **Fine-tuned mBERT**, **SHAP Explainability**, and an interactive **Streamlit Multilingual News Analyzer**.

## Project Lifecycle Phases

1. **Phase 1 — Environment & Dataset Acquisition:** Installed `torch`, `transformers`, `scikit-learn`, `pandas`, `numpy`, `shap`, `matplotlib`, `streamlit`, `openpyxl`, `pytest`, `python-pptx`; collected Zenodo 2024 (`10.5281/zenodo.11408513`), Hindi Alt 2025, English ISOT, and unseen `Telugu.xlsx`.
2. **Phase 2 — Standardization & Deduplication (`src/data_loader.py`, `src/preprocessor.py`):** Harmonized labels (`1 = Fake, 0 = Real`), repaired mixed Latin-1/CP1252 mojibake in `Telugu.xlsx`, verified language scripts (Devanagari/Telugu/Latin), deduplicated via SHA-256 hashes, and created stratified `70/15/15` splits (`32,419` train / `6,947` val / `6,948` test + `100` unseen E4 Telugu).
3. **Phase 3 — Model Training & E1–E4 Benchmarks (`src/models/`, `src/evaluate.py`):** Trained word+char TF-IDF + Logistic Regression baseline and fine-tuned XLM-RoBERTa & mBERT on Apple Silicon MPS.
4. **Phase 4 — Explainability & Dashboard (`src/explainer.py`, `app.py`):** Built SHAP token attribution and the Streamlit Multilingual News Analyzer with single-language and cross-lingual comparison modes.
5. **Phase 5 — Testing, CI/CD & Documentation (`tests/`, `.github/workflows/ci.yml`, `docs/`):** Added `pytest` unit tests, GitHub Actions CI/CD, competitive analysis, and updated the project presentation.

## Quickstart

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Standardize & split datasets
python -m src.preprocessor

# 3. Train models & run E1–E4 benchmarks
python -m src.evaluate

# 4. Run tests
pytest -v

# 5. Launch Streamlit Multilingual News Analyzer
streamlit run app.py
```

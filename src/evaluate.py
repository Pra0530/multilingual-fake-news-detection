"""E1-E4 Benchmarking, per-language evaluation, and Matplotlib visualization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.calibration import TemperatureScaler
from src.config import (
    CALIBRATION_PATH,
    E1_TFIDF_MODEL_PATH,
    MBERT_MODEL_DIR,
    MBERT_MODEL_NAME,
    RESULTS_DIR,
    TEST_CSV,
    TFIDF_MODEL_PATH,
    TRAIN_CSV,
    UNSEEN_TELUGU_CSV,
    VAL_CSV,
    XLMR_MODEL_DIR,
    XLMR_MODEL_NAME,
)
from src.models.tfidf_baseline import TFIDFBaseline
from src.models.transformer_model import MultilingualTransformer


def compute_metrics(y_true: np.ndarray | list[int], y_pred: np.ndarray | list[int]) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, Macro-F1, and Confusion Matrix."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "support": int(len(y_true)),
    }


def evaluate_by_language(df: pd.DataFrame, preds: np.ndarray) -> dict[str, Any]:
    """Return overall metrics and per-language breakdowns (en, hi, te)."""
    res = {"overall": compute_metrics(df["label"].values, preds), "per_language": {}}
    for lang in sorted(df["language"].unique()):
        mask = (df["language"] == lang).values
        res["per_language"][lang] = compute_metrics(df.loc[mask, "label"].values, preds[mask])
    return res


def plot_benchmark_comparison(results: dict[str, Any], out_dir: Path) -> None:
    """Save Matplotlib bar charts comparing E1-E4 and per-language Macro-F1."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Experiment E1-E4 comparison
    labels = ["E1: Zenodo Only\n(TF-IDF)", "E2: Multi-Source\n(TF-IDF)", "E2: Multi-Source\n(XLM-R)", "E4: Unseen TE\n(TF-IDF)", "E4: Unseen TE\n(XLM-R)"]
    accs = [
        results["E1_zenodo_only"]["overall"]["accuracy"],
        results["E2_multi_source_tfidf"]["overall"]["accuracy"],
        results["E2_multi_source_xlmr"]["overall"]["accuracy"],
        results["E4_cross_source_unseen_te"]["tfidf"]["accuracy"],
        results["E4_cross_source_unseen_te"]["xlmr"]["accuracy"],
    ]
    f1s = [
        results["E1_zenodo_only"]["overall"]["macro_f1"],
        results["E2_multi_source_tfidf"]["overall"]["macro_f1"],
        results["E2_multi_source_xlmr"]["overall"]["macro_f1"],
        results["E4_cross_source_unseen_te"]["tfidf"]["macro_f1"],
        results["E4_cross_source_unseen_te"]["xlmr"]["macro_f1"],
    ]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, accs, width, label="Accuracy", color="#2563eb")
    ax.bar(x + width / 2, f1s, width, label="Macro-F1", color="#10b981")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("E1–E4 Multilingual Fake News Detection Benchmarks")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend()
    for rect in ax.patches:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "e1_e4_benchmarks.png", dpi=150)
    plt.close(fig)

    # 2. Per-language Macro-F1 (E3)
    langs = sorted(results["E2_multi_source_tfidf"]["per_language"].keys())
    tfidf_f1 = [results["E2_multi_source_tfidf"]["per_language"].get(l, {}).get("macro_f1", 0.0) for l in langs]
    xlmr_f1 = [results["E2_multi_source_xlmr"]["per_language"].get(l, {}).get("macro_f1", 0.0) for l in langs]

    x2 = np.arange(len(langs))
    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    ax2.bar(x2 - width / 2, tfidf_f1, width, label="TF-IDF Baseline", color="#f59e0b")
    ax2.bar(x2 + width / 2, xlmr_f1, width, label="Fine-tuned XLM-R", color="#6366f1")
    ax2.set_ylabel("Macro-F1")
    ax2.set_ylim(0, 1.08)
    ax2.set_title("E3: Per-Language Macro-F1 Across 7 Languages")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l.upper() for l in langs])
    ax2.legend()
    for rect in ax2.patches:
        h = rect.get_height()
        ax2.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
    fig2.tight_layout()
    fig2.savefig(out_dir / "e3_per_language_f1.png", dpi=150)
    plt.close(fig2)


def run_all_benchmarks(
    xlmr_train_cap_per_lang: int = 600,
    xlmr_epochs: int = 2,
    train_mbert: bool = True,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train models and run E1-E4 benchmarks, saving models and results."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    unseen_te_df = pd.read_csv(UNSEEN_TELUGU_CSV)

    # E1: Single-source Zenodo Only (TF-IDF)
    e1_train = train_df[train_df["source"] == "zenodo_2024"]
    e1_val = val_df[val_df["source"] == "zenodo_2024"]
    e1_test = test_df[test_df["source"] == "zenodo_2024"]

    if E1_TFIDF_MODEL_PATH.exists():
        e1_model = TFIDFBaseline.load(E1_TFIDF_MODEL_PATH)
    else:
        e1_model = TFIDFBaseline()
        e1_model.train(e1_train["text"].tolist(), e1_train["label"].tolist(), e1_val["text"].tolist(), e1_val["label"].tolist())
        e1_model.save(E1_TFIDF_MODEL_PATH)
    e1_preds = e1_model.predict(e1_test["text"].tolist())
    e1_res = evaluate_by_language(e1_test, e1_preds)
    # Also evaluate E1 model on unseen E4 Telugu to expose single-source overfitting
    e1_unseen_preds = e1_model.predict(unseen_te_df["text"].tolist())
    e1_res["unseen_telugu_e4"] = compute_metrics(unseen_te_df["label"].values, e1_unseen_preds)

    # E2 & E3: Multi-source TF-IDF Baseline (full dataset)
    if TFIDF_MODEL_PATH.exists() and not force_retrain:
        tfidf_multi = TFIDFBaseline.load(TFIDF_MODEL_PATH)
        tfidf_tune = {"best_c": tfidf_multi.c_value, "loaded_cached": True}
    else:
        tfidf_multi = TFIDFBaseline()
        tfidf_tune = tfidf_multi.train(
            train_df["text"].tolist(),
            train_df["label"].tolist(),
            val_df["text"].tolist(),
            val_df["label"].tolist(),
        )
        tfidf_multi.save(TFIDF_MODEL_PATH)
    tfidf_test_preds = tfidf_multi.predict(test_df["text"].tolist())
    e2_tfidf_res = evaluate_by_language(test_df, tfidf_test_preds)
    e2_tfidf_res["tuning"] = tfidf_tune

    # Balanced stratified subset (by language AND label) for Transformer fine-tuning on local MPS/CPU
    def sample_balanced(df: pd.DataFrame, per_lang_cap: int) -> pd.DataFrame:
        parts = []
        per_class = max(50, per_lang_cap // 2)
        for lang in sorted(df["language"].unique()):
            for lbl in (0, 1):
                sub = df[(df["language"] == lang) & (df["label"] == lbl)]
                if len(sub) > per_class:
                    sub = sub.sample(n=per_class, random_state=42)
                if not sub.empty:
                    parts.append(sub)
        return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    tr_sub = sample_balanced(train_df, xlmr_train_cap_per_lang)
    va_sub = sample_balanced(val_df, max(120, xlmr_train_cap_per_lang // 4))

    print(f"Fine-tuning / loading XLM-RoBERTa ({len(tr_sub)} train / {len(va_sub)} val)...", flush=True)
    if (XLMR_MODEL_DIR / "config.json").exists() and not force_retrain:
        xlmr = MultilingualTransformer.load(XLMR_MODEL_DIR, max_length=128)
        xlmr_train_info = {"loaded_cached": True}
    else:
        xlmr = MultilingualTransformer(XLMR_MODEL_NAME, max_length=128)
        xlmr_train_info = xlmr.train(
            tr_sub["text"].tolist(),
            tr_sub["label"].tolist(),
            va_sub["text"].tolist(),
            va_sub["label"].tolist(),
            save_dir=XLMR_MODEL_DIR,
            epochs=xlmr_epochs,
            batch_size=4,
            grad_accum_steps=4,
        )

    # Fit Temperature Scaling on validation subset for calibrated probabilities
    val_probs_xlmr = xlmr.predict_proba(va_sub["text"].tolist(), batch_size=8)
    val_logits_xlmr = np.log(np.clip(val_probs_xlmr, 1e-7, 1.0 - 1e-7))
    scaler = TemperatureScaler()
    fitted_t = scaler.fit(val_logits_xlmr, va_sub["label"].values)
    scaler.save(CALIBRATION_PATH, extra={"model": "xlmr_finetuned", "val_support": len(va_sub)})
    e2_xlmr_calib = {"temperature": round(fitted_t, 4)}

    # Evaluate XLM-R on balanced test subset (fast & representative) + full unseen E4
    te_sub = sample_balanced(test_df, 250)
    xlmr_test_preds = xlmr.predict(te_sub["text"].tolist(), batch_size=8)
    e2_xlmr_res = evaluate_by_language(te_sub, xlmr_test_preds)
    e2_xlmr_res["train_info"] = xlmr_train_info
    e2_xlmr_res["calibration"] = e2_xlmr_calib

    # Optional mBERT comparison (Abstract mentions comparing XLM-RoBERTa with mBERT)
    mbert_res: dict[str, Any] = {}
    if train_mbert:
        try:
            print(f"Fine-tuning / loading mBERT ({len(tr_sub)} train / {len(va_sub)} val)...", flush=True)
            if (MBERT_MODEL_DIR / "config.json").exists():
                mbert = MultilingualTransformer.load(MBERT_MODEL_DIR, max_length=128)
                mbert_info = {"loaded_cached": True}
            else:
                mbert = MultilingualTransformer(MBERT_MODEL_NAME, max_length=128)
                mbert_info = mbert.train(
                    tr_sub["text"].tolist(),
                    tr_sub["label"].tolist(),
                    va_sub["text"].tolist(),
                    va_sub["label"].tolist(),
                    save_dir=MBERT_MODEL_DIR,
                    epochs=xlmr_epochs,
                    batch_size=4,
                    grad_accum_steps=4,
                )
            mbert_preds = mbert.predict(te_sub["text"].tolist(), batch_size=8)
            mbert_res = evaluate_by_language(te_sub, mbert_preds)
            mbert_res["train_info"] = mbert_info
            mbert_unseen_preds = mbert.predict(unseen_te_df["text"].tolist(), batch_size=8)
            mbert_res["unseen_telugu_e4"] = compute_metrics(unseen_te_df["label"].values, mbert_unseen_preds)
        except Exception as exc:
            print(f"Warning: mBERT training/eval skipped due to: {exc}", flush=True)

    # E4: Cross-source evaluation on unseen Telugu.xlsx
    e4_tfidf_preds = tfidf_multi.predict(unseen_te_df["text"].tolist())
    e4_xlmr_preds = xlmr.predict(unseen_te_df["text"].tolist(), batch_size=8)
    e4_res = {
        "tfidf": compute_metrics(unseen_te_df["label"].values, e4_tfidf_preds),
        "xlmr": compute_metrics(unseen_te_df["label"].values, e4_xlmr_preds),
    }

    results = {
        "E1_zenodo_only": e1_res,
        "E2_multi_source_tfidf": e2_tfidf_res,
        "E2_multi_source_xlmr": e2_xlmr_res,
        "E2_multi_source_mbert": mbert_res,
        "E4_cross_source_unseen_te": e4_res,
    }

    with open(RESULTS_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    plot_benchmark_comparison(results, RESULTS_DIR)
    return results


if __name__ == "__main__":
    out = run_all_benchmarks()
    print(json.dumps(out, indent=2))

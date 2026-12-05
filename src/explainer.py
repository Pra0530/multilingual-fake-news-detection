"""SHAP and token-level explainability for TF-IDF and Multilingual Transformer models."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap

from src.models.tfidf_baseline import TFIDFBaseline
from src.models.transformer_model import MultilingualTransformer


class FakeNewsExplainer:
    """Computes token-level attributions pushing predictions toward Fake (1) or Real (0)."""

    def __init__(self, tfidf_model: TFIDFBaseline | None = None, transformer_model: MultilingualTransformer | None = None) -> None:
        self.tfidf_model = tfidf_model
        self.transformer_model = transformer_model

    def explain_tfidf(self, text: str, top_k: int = 12) -> list[dict[str, Any]]:
        """Extract exact linear feature contributions for TF-IDF + LogisticRegression."""
        if self.tfidf_model is None:
            raise ValueError("TFIDFBaseline model is not loaded.")
        tokens = self.tfidf_model.explain_tokens(text, top_k=top_k)
        return [
            {
                "token": tok,
                "weight": round(weight, 4),
                "direction": "Fake" if weight > 0 else "Real",
            }
            for tok, weight in tokens
        ]

    def explain_transformer_shap(self, text: str, top_k: int = 12, max_evals: int = 120) -> list[dict[str, Any]]:
        """Compute SHAP token attributions for XLM-RoBERTa/IndicBERT using shap.Explainer."""
        if self.transformer_model is None:
            raise ValueError("MultilingualTransformer model is not loaded.")

        tokenizer = self.transformer_model.tokenizer

        def predict_fake_prob(texts: list[str] | np.ndarray) -> np.ndarray:
            text_list = [str(t) for t in texts]
            probs = self.transformer_model.predict_proba(text_list, batch_size=8)
            return probs[:, 1]  # P(Fake)

        masker = shap.maskers.Text(tokenizer)
        explainer = shap.Explainer(predict_fake_prob, masker, silent=True)
        shap_values = explainer([text], max_evals=max_evals)

        tokens = shap_values.data[0]
        vals = shap_values.values[0]

        merged: dict[str, float] = {}
        for tok, val in zip(tokens, vals):
            clean_tok = str(tok).replace("▁", "").strip()
            if not clean_tok or len(clean_tok) < 2:
                continue
            merged[clean_tok] = merged.get(clean_tok, 0.0) + float(val)

        sorted_items = sorted(merged.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]
        return [
            {
                "token": tok,
                "weight": round(w, 4),
                "direction": "Fake" if w > 0 else "Real",
            }
            for tok, w in sorted_items
        ]

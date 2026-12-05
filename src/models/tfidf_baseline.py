"""Word + Character-n-gram TF-IDF + Logistic Regression baseline model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline


class TFIDFBaseline:
    """Strong multilingual baseline combining word and character-wb TF-IDF features."""

    def __init__(self, c_value: float = 2.0, max_features_word: int = 40000, max_features_char: int = 40000) -> None:
        self.c_value = c_value
        self.max_features_word = max_features_word
        self.max_features_char = max_features_char
        self.pipeline: Pipeline = self._build_pipeline(c_value)

    def _build_pipeline(self, c_value: float) -> Pipeline:
        features = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=self.max_features_word,
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=self.max_features_char,
                        sublinear_tf=True,
                        min_df=3,
                    ),
                ),
            ]
        )
        clf = LogisticRegression(
            C=c_value,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        return Pipeline([("features", features), ("clf", clf)])

    def train(
        self,
        train_texts: list[str],
        train_labels: list[int],
        val_texts: list[str] | None = None,
        val_labels: list[int] | None = None,
        tune_c: bool = True,
    ) -> dict[str, Any]:
        """Fit TF-IDF + LogisticRegression, optionally tuning C on validation Macro-F1."""
        best_c = self.c_value
        best_f1 = -1.0
        if tune_c and val_texts is not None and val_labels is not None:
            for c_cand in (0.5, 1.0, 2.0, 5.0):
                pipe = self._build_pipeline(c_cand)
                pipe.fit(train_texts, train_labels)
                preds = pipe.predict(val_texts)
                score = f1_score(val_labels, preds, average="macro")
                if score > best_f1:
                    best_f1 = score
                    best_c = c_cand
                    self.pipeline = pipe
            self.c_value = best_c
        else:
            self.pipeline.fit(train_texts, train_labels)
            if val_texts is not None and val_labels is not None:
                best_f1 = f1_score(val_labels, self.pipeline.predict(val_texts), average="macro")

        return {"best_c": best_c, "val_macro_f1": float(best_f1)}

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)

    def explain_tokens(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return top influential n-gram tokens (positive -> Fake, negative -> Real)."""
        union: FeatureUnion = self.pipeline.named_steps["features"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        vec_x = union.transform([text])
        coefs = clf.coef_[0]
        feature_names = union.get_feature_names_out()

        # Contribution = tfidf_weight * logistic_coef
        nonzero_idx = vec_x.nonzero()[1]
        if len(nonzero_idx) == 0:
            return []
        contributions = vec_x.data * coefs[nonzero_idx]
        order = np.argsort(np.abs(contributions))[::-1][:top_k]
        results: list[tuple[str, float]] = []
        for pos in order:
            feat_idx = nonzero_idx[pos]
            raw_name = feature_names[feat_idx]
            # Strip FeatureUnion prefix ('word_tfidf__' / 'char_tfidf__')
            token = raw_name.split("__", 1)[-1]
            results.append((token, float(contributions[pos])))
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "c_value": self.c_value}, path)

    @classmethod
    def load(cls, path: Path) -> "TFIDFBaseline":
        data = joblib.load(path)
        obj = cls(c_value=data.get("c_value", 2.0))
        obj.pipeline = data["pipeline"]
        return obj

"""Unit and integration tests for Multilingual Fake News Detection."""

from __future__ import annotations

import pandas as pd

from src.calibration import TemperatureScaler, classify_with_uncertainty
from src.data_loader import fix_mojibake
from src.evaluate import compute_metrics, evaluate_by_language
from src.explainer import FakeNewsExplainer
from src.models.tfidf_baseline import TFIDFBaseline
from src.preprocessor import NewsArticle, Preprocessor


def test_fix_mojibake_repairs_telugu() -> None:
    corrupted = "à°ªà±†à°°à±\x81à°—à±\x81à°¤à±\x81à°¨à±\x8dà°¨ à°•à°°à±‹à°¨à°¾"
    repaired = fix_mojibake(corrupted)
    assert "పెరుగుతున్న" in repaired
    assert "కరోనా" in repaired


def test_verify_script_languages() -> None:
    assert NewsArticle.verify_script("This is a genuine English news article about policy.", "en")
    assert NewsArticle.verify_script("यह एक हिंदी समाचार लेख है जो जांच के लिए है।", "hi")
    assert NewsArticle.verify_script("ఇది తెలుగు వార్తా కథనం మరియు పరిశీలన కోసం.", "te")
    assert not NewsArticle.verify_script("Short", "en")
    assert not NewsArticle.verify_script("English text only here without Devanagari", "hi")


def test_preprocessor_deduplicates_and_splits() -> None:
    rows = []
    for i in range(10):
        rows.append({"text": f"English fake news article number {i} with extra words.", "language": "en", "label": 1, "source": "s1"})
        rows.append({"text": f"English real news article number {i} with extra words.", "language": "en", "label": 0, "source": "s1"})
        rows.append({"text": f"यह हिंदी समाचार लेख संख्या {i} है जो परीक्षण के लिए है।", "language": "hi", "label": i % 2, "source": "s2"})
    # Add an exact duplicate
    rows.append({"text": "English fake news article number 0 with extra words.", "language": "en", "label": 1, "source": "s1"})

    df = pd.DataFrame(rows)
    prep = Preprocessor()
    clean = prep.standardize(df, verify_language=True)
    assert len(clean) == 30

    tr, va, te = prep.split_data(clean)
    assert len(tr) + len(va) + len(te) == 30
    assert len(tr) > len(va) and len(tr) > len(te)


def test_tfidf_baseline_and_explainer() -> None:
    texts = [
        "SHOCKING miracle cure doctors hate this click now!",
        "BREAKING secret government coverup exposed viral post!",
        "Fake rumor spreading fast on social media today!",
        "The central bank announced updated interest rates on Friday.",
        "Parliament passed the annual budget after three days of debate.",
        "Researchers published peer-reviewed findings in the medical journal.",
    ] * 4
    labels = [1, 1, 1, 0, 0, 0] * 4

    model = TFIDFBaseline(max_features_word=500, max_features_char=500)
    model.train(texts, labels, tune_c=False)
    probs = model.predict_proba(["SHOCKING miracle cure viral post"])
    assert probs.shape == (1, 2)
    assert abs(probs.sum() - 1.0) < 1e-5

    explainer = FakeNewsExplainer(tfidf_model=model)
    tokens = explainer.explain_tfidf("SHOCKING miracle cure viral post", top_k=5)
    assert len(tokens) > 0
    assert {"token", "weight", "direction"}.issubset(tokens[0].keys())


def test_evaluate_metrics_and_by_language() -> None:
    df = pd.DataFrame(
        {
            "language": ["en", "en", "hi", "hi", "te", "te"],
            "label": [0, 1, 0, 1, 0, 1],
        }
    )
    preds = pd.Series([0, 1, 0, 0, 1, 1]).to_numpy()
    res = evaluate_by_language(df, preds)
    assert res["overall"]["support"] == 6
    assert set(res["per_language"].keys()) == {"en", "hi", "te"}
    m = compute_metrics([0, 1], [0, 1])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_calibration_and_uncertainty_band() -> None:
    import numpy as np

    assert classify_with_uncertainty(0.50) == "UNCERTAIN / NEEDS REVIEW"
    assert classify_with_uncertainty(0.80) == "FAKE"
    assert classify_with_uncertainty(0.20) == "REAL"

    scaler = TemperatureScaler(temperature=1.5)
    probs = scaler.apply_to_probs(np.array([[0.1, 0.9]]))
    assert abs(probs.sum() - 1.0) < 1e-5
    assert probs[0, 1] < 0.9


def test_extract_headline_slice() -> None:
    long_text = "First important breaking news sentence about economic policy. Second sentence has more details here."
    sliced = Preprocessor.extract_headline_slice(long_text, max_words=10)
    assert sliced == "First important breaking news sentence about economic policy"

"""Streamlit Multilingual News Analyzer Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.calibration import TemperatureScaler, classify_with_uncertainty
from src.config import (
    CALIBRATION_PATH,
    MBERT_MODEL_DIR,
    MURIL_MODEL_DIR,
    RESULTS_DIR,
    TFIDF_MODEL_PATH,
    XLMR_MODEL_DIR,
)
from src.explainer import FakeNewsExplainer
from src.fact_check import retrieve_live_evidence
from src.models.tfidf_baseline import TFIDFBaseline
from src.models.transformer_model import MultilingualTransformer
from src.preprocessor import NewsArticle

st.set_page_config(
    page_title="Multilingual Fake News Analyzer",
    page_icon="📰",
    layout="wide",
)


@st.cache_resource
def load_tfidf() -> TFIDFBaseline | None:
    if TFIDF_MODEL_PATH.exists():
        return TFIDFBaseline.load(TFIDF_MODEL_PATH)
    return None


@st.cache_resource
def load_transformer(model_dir: Path) -> MultilingualTransformer | None:
    if model_dir.exists() and (model_dir / "config.json").exists():
        return MultilingualTransformer.load(model_dir)
    return None


def predict_single(text: str, model_choice: str) -> tuple[str, float, float, list[dict]]:
    cleaned = NewsArticle.clean_text(text)
    if model_choice == "TF-IDF + Logistic Regression":
        model = load_tfidf()
        if model is None:
            raise RuntimeError("TF-IDF model not trained yet. Run `python -m src.evaluate`.")
        probs = model.predict_proba([cleaned])[0]
        explainer = FakeNewsExplainer(tfidf_model=model)
        tokens = explainer.explain_tfidf(cleaned, top_k=12)
    elif model_choice == "Fine-tuned mBERT":
        model = load_transformer(MBERT_MODEL_DIR)
        if model is None:
            raise RuntimeError("mBERT model not trained yet. Run `python -m src.evaluate`.")
        probs = model.predict_proba([cleaned])[0]
        explainer = FakeNewsExplainer(transformer_model=model)
        tokens = explainer.explain_transformer_shap(cleaned, top_k=10, max_evals=80)
    elif model_choice == "Fine-tuned MuRIL (Indic/Code-Mixed)":
        model = load_transformer(MURIL_MODEL_DIR)
        if model is None:
            raise RuntimeError("MuRIL model not trained yet. Run Colab notebook or `python -m src.evaluate`.")
        probs = model.predict_proba([cleaned])[0]
        explainer = FakeNewsExplainer(transformer_model=model)
        tokens = explainer.explain_transformer_shap(cleaned, top_k=10, max_evals=80)
    else:
        model = load_transformer(XLMR_MODEL_DIR)
        if model is None:
            raise RuntimeError("XLM-RoBERTa model not trained yet. Run `python -m src.evaluate`.")
        probs = model.predict_proba([cleaned])[0]
        scaler = TemperatureScaler.load(CALIBRATION_PATH)
        probs = scaler.apply_to_probs(probs.reshape(1, 2))[0]
        explainer = FakeNewsExplainer(transformer_model=model)
        tokens = explainer.explain_transformer_shap(cleaned, top_k=10, max_evals=80)

    real_prob = float(probs[0]) * 100.0
    fake_prob = float(probs[1]) * 100.0
    verdict = classify_with_uncertainty(fake_prob / 100.0)
    return verdict, fake_prob, real_prob, tokens


def render_token_explanation(tokens: list[dict]) -> None:
    if not tokens:
        st.info("No influential tokens extracted.")
        return
    df_tok = pd.DataFrame(tokens)
    st.dataframe(df_tok, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("📰 Multi-Dataset Cross-Lingual Fake News Analyzer")
    st.caption(
        "Supports **English (EN)**, **Hindi (HI)**, **Telugu (TE)**, **Gujarati (GU)**, **Marathi (MR)**, **Tamil (TA)**, and **Malayalam (ML)** · "
        "Powered by Harmonized Multi-Source Data, XLM-RoBERTa / mBERT / TF-IDF, and SHAP Explainability"
    )

    with st.sidebar:
        st.header("Model Configuration")
        available_models = []
        if XLMR_MODEL_DIR.exists():
            available_models.append("Fine-tuned XLM-RoBERTa")
        if MURIL_MODEL_DIR.exists():
            available_models.append("Fine-tuned MuRIL (Indic/Code-Mixed)")
        if MBERT_MODEL_DIR.exists():
            available_models.append("Fine-tuned mBERT")
        if TFIDF_MODEL_PATH.exists():
            available_models.append("TF-IDF + Logistic Regression")
        if not available_models:
            available_models = ["Fine-tuned XLM-RoBERTa", "TF-IDF + Logistic Regression"]

        model_choice = st.selectbox("Select Model", available_models)
        mode = st.radio("Analysis Mode", ["Single-Language Detection", "Cross-Lingual Comparison"])

        st.markdown("---")
        st.subheader("Live RAG Fact Verification")
        enable_rag = st.checkbox("Enable Live Evidence Retrieval", value=True)
        google_api_key = st.text_input(
            "Google Fact Check API Key (Optional)",
            type="password",
            help="Optional: uses Google Fact Check Tools API + zero-key IFCN RSS feeds (Alt News, BOOM Live, Vishvas News).",
        )

        st.markdown("---")
        st.warning(
            "**Research Disclaimer:** This system is an academic NLP research prototype "
            "trained on public fact-checked datasets (Zenodo 2024, Hindi 2025, English ISOT). "
            "Predictions reflect linguistic patterns, not live external fact verification."
        )

    tab_analyze, tab_benchmarks = st.tabs(["🔍 News Analyzer", "📊 E1–E4 Benchmarks"])

    with tab_analyze:
        if mode == "Single-Language Detection":
            col1, col2 = st.columns([3, 1])
            with col2:
                lang = st.selectbox(
                    "Language",
                    [
                        "English (EN)",
                        "Hindi (HI)",
                        "Telugu (TE)",
                        "Gujarati (GU)",
                        "Marathi (MR)",
                        "Tamil (TA)",
                        "Malayalam (ML)",
                        "Hinglish (Code-Mixed)",
                        "Tenglish (Code-Mixed)",
                        "Kannada (Zero-Shot)",
                        "Punjabi (Zero-Shot)",
                    ],
                )
            with col1:
                text = st.text_area(
                    f"Paste {lang} news article or claim:",
                    height=180,
                    placeholder="Enter English, Hindi (हिन्दी), or Telugu (తెలుగు) news text...",
                )

            if st.button("Analyze News", type="primary"):
                if len(text.strip()) < 15:
                    st.warning("Please enter at least 15 characters of news text.")
                else:
                    with st.spinner("Running classification & SHAP attribution..."):
                        try:
                            verdict, fake_p, real_p, tokens = predict_single(text, model_choice)
                        except RuntimeError as exc:
                            st.error(str(exc))
                            return

                    if verdict == "FAKE":
                        st.error(f"🚨 Verdict: **FAKE NEWS** (Confidence: {fake_p:.1f}%)")
                    elif verdict == "REAL":
                        st.success(f"✅ Verdict: **REAL NEWS** (Confidence: {real_p:.1f}%)")
                    else:
                        st.warning(
                            f"⚠️ Verdict: **UNCERTAIN / NEEDS REVIEW** "
                            f"(Fake: {fake_p:.1f}% | Real: {real_p:.1f}% — within 45%–55% abstention band)"
                        )

                    m1, m2 = st.columns(2)
                    m1.metric("Fake Probability", f"{fake_p:.2f}%")
                    m2.metric("Real Probability", f"{real_p:.2f}%")

                    st.subheader("Explainable AI — Top Influential Tokens (SHAP / Weights)")
                    render_token_explanation(tokens)

                    if enable_rag:
                        st.subheader("Live RAG Fact-Check Evidence (Google ClaimReview & IFCN Feeds)")
                        lang_code = lang.split("(")[-1].rstrip(")").lower()[:2]
                        ev = retrieve_live_evidence(text, language=lang_code, google_api_key=google_api_key)
                        if ev["google_fact_checks"]:
                            st.markdown("**Google Fact Check Tools Matches:**")
                            for hit in ev["google_fact_checks"]:
                                st.markdown(f"- **{hit['source']}** (`{hit['rating']}`): [{hit['title'] or hit['claim_text'][:80]}]({hit['url']})")
                        if ev["ifcn_recent_matches"]:
                            st.markdown("**IFCN Indian Fact-Checker Feed Matches (Alt News / BOOM / Vishvas):**")
                            for hit in ev["ifcn_recent_matches"]:
                                st.markdown(f"- **{hit['source']}**: [{hit['title']}]({hit['url']})")
                        if not ev["google_fact_checks"] and not ev["ifcn_recent_matches"]:
                            st.info("No direct matching ClaimReview or recent IFCN feed entries found for this snippet.")

        else:
            st.subheader("Cross-Lingual Consistency Comparison")
            c1, c2 = st.columns(2)
            with c1:
                lang_a = st.selectbox(
                    "Version A Language",
                    ["English (EN)", "Hindi (HI)", "Telugu (TE)", "Gujarati (GU)", "Marathi (MR)", "Tamil (TA)", "Malayalam (ML)"],
                    index=0,
                )
                text_a = st.text_area("Claim / Article Version A", height=160)
            with c2:
                lang_b = st.selectbox(
                    "Version B Language",
                    ["English (EN)", "Hindi (HI)", "Telugu (TE)", "Gujarati (GU)", "Marathi (MR)", "Tamil (TA)", "Malayalam (ML)"],
                    index=1,
                )
                text_b = st.text_area("Claim / Article Version B", height=160)

            if st.button("Compare Cross-Lingual Consistency", type="primary"):
                if len(text_a.strip()) < 15 or len(text_b.strip()) < 15:
                    st.warning("Please enter at least 15 characters in both text boxes.")
                else:
                    with st.spinner("Analyzing both language versions..."):
                        va, fa, ra, ta = predict_single(text_a, model_choice)
                        vb, fb, rb, tb = predict_single(text_b, model_choice)

                    if va == vb:
                        st.success(f"✅ Cross-Lingual Consistency: **CONSISTENT ({va})** across {lang_a} and {lang_b}.")
                    else:
                        st.warning(f"⚠️ Cross-Lingual Consistency: **DIVERGENT** ({lang_a}: {va}, {lang_b}: {vb}).")

                    r1, r2 = st.columns(2)
                    with r1:
                        st.markdown(f"**{lang_a} Verdict:** `{va}` (Fake: {fa:.1f}%, Real: {ra:.1f}%)")
                        render_token_explanation(ta)
                    with r2:
                        st.markdown(f"**{lang_b} Verdict:** `{vb}` (Fake: {fb:.1f}%, Real: {rb:.1f}%)")
                        render_token_explanation(tb)

    with tab_benchmarks:
        results_file = RESULTS_DIR / "benchmark_results.json"
        if not results_file.exists():
            st.info("No benchmark results found yet. Run `python -m src.evaluate` to generate E1–E4 results.")
        else:
            data = json.loads(results_file.read_text(encoding="utf-8"))
            rows = [
                {"Experiment": "E1: Zenodo Only (TF-IDF)", **data["E1_zenodo_only"]["overall"]},
                {"Experiment": "E2: Multi-Source (TF-IDF)", **data["E2_multi_source_tfidf"]["overall"]},
                {"Experiment": "E2: Multi-Source (XLM-R)", **data["E2_multi_source_xlmr"]["overall"]},
            ]
            if data.get("E2_multi_source_mbert"):
                rows.append({"Experiment": "E2: Multi-Source (mBERT)", **data["E2_multi_source_mbert"]["overall"]})
            rows.extend([
                {"Experiment": "E4: Unseen Telugu.xlsx (TF-IDF)", **data["E4_cross_source_unseen_te"]["tfidf"]},
                {"Experiment": "E4: Unseen Telugu.xlsx (XLM-R)", **data["E4_cross_source_unseen_te"]["xlmr"]},
            ])
            st.dataframe(pd.DataFrame(rows)[["Experiment", "accuracy", "precision", "recall", "macro_f1", "support"]], use_container_width=True, hide_index=True)

            img1 = RESULTS_DIR / "e1_e4_benchmarks.png"
            img2 = RESULTS_DIR / "e3_per_language_f1.png"
            c_img1, c_img2 = st.columns(2)
            if img1.exists():
                c_img1.image(str(img1), caption="E1–E4 Benchmarks")
            if img2.exists():
                c_img2.image(str(img2), caption="E3 Per-Language Macro-F1")


if __name__ == "__main__":
    main()

"""Update the project PPTX with new technologies, 7-language coverage, and E1-E4 results."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

PPTX_PATH = Path("Multilingual_Fake_News_Detection_Major_Project (1).pptx")
RESULTS_PATH = Path("results/benchmark_results.json")


def update_presentation(pptx_path: Path = PPTX_PATH, results_path: Path = RESULTS_PATH) -> None:
    prs = Presentation(str(pptx_path))

    # 1. Update Slide 15 (Software & Hardware Requirements) to document added tools (CI/CD, pytest, openpyxl, etc.)
    if len(prs.slides) >= 15:
        slide15 = prs.slides[14]
        for shape in slide15.shapes:
            if shape.has_text_frame and "Streamlit" in shape.text and "CI/CD" not in shape.text:
                p = shape.text_frame.add_paragraph()
                p.text = (
                    "CI/CD & Testing (GitHub Actions, Pytest, OpenPyXL, SentencePiece, Accelerate) — "
                    "Automated syntax/unit testing, Excel ingestion, and Apple Silicon MPS/GPU acceleration."
                )
                p.font.size = Pt(12)
                break

    # 2. Update Slide 25 (RESULT: EXPERIMENTS COMPARED) with real E1-E4 benchmark metrics if available
    if len(prs.slides) >= 25 and results_path.exists():
        data = json.loads(results_path.read_text(encoding="utf-8"))
        e1 = data.get("E1_zenodo_only", {}).get("overall", {})
        e2_tfidf = data.get("E2_multi_source_tfidf", {}).get("overall", {})
        e2_xlmr = data.get("E2_multi_source_xlmr", {}).get("overall", {})
        e4_xlmr = data.get("E4_cross_source_unseen_te", {}).get("xlmr", {})

        slide25 = prs.slides[24]
        for shape in slide25.shapes:
            if shape.has_text_frame:
                txt = shape.text
                if "83.3%" in txt and e1:
                    shape.text_frame.text = (
                        f"Trains and tests on a single multilingual source (Zenodo 2024).\n"
                        f"Clean baseline, but limited source diversity (Acc: {e1['accuracy']*100:.1f}%, F1: {e1['macro_f1']:.2f})."
                    )
                elif "100% on sample" in txt and e2_xlmr:
                    shape.text_frame.text = (
                        f"Combines Zenodo, Hindi 2025, Tamil, Malayalam & English ISOT across 7 languages.\n"
                        f"TF-IDF Acc: {e2_tfidf.get('accuracy', 0)*100:.1f}% | XLM-R Acc: {e2_xlmr.get('accuracy', 0)*100:.1f}% (F1: {e2_xlmr.get('macro_f1', 0):.2f})."
                    )
                elif "87.5%" in txt and e4_xlmr:
                    shape.text_frame.text = (
                        f"Trains on harmonized multi-source data; tests on unseen Telugu.xlsx.\n"
                        f"Tests true cross-source generalization (Acc: {e4_xlmr['accuracy']*100:.1f}%, F1: {e4_xlmr['macro_f1']:.2f})."
                    )

    # 3. Update Slide 27 (FUTURE SCOPE) to reflect 7-language integration
    if len(prs.slides) >= 27:
        slide27 = prs.slides[26]
        for shape in slide27.shapes:
            if shape.has_text_frame and "Marathi, Gujarati, Tamil" in shape.text:
                shape.text_frame.text = (
                    "The framework now integrates 7 languages (English, Hindi, Telugu, Gujarati, Marathi, Tamil, and Malayalam). "
                    "Future scope focuses on adding low-resource languages lacking public fake-news corpora (Kannada, Punjabi, Haryanvi), "
                    "handling Romanized code-mixed text (Hinglish, Tenglish), and pairing linguistic detection with live RAG fact-checking and image forensics."
                )
                break

    prs.save(str(pptx_path))
    print(f"Updated {pptx_path} successfully.")


if __name__ == "__main__":
    update_presentation()

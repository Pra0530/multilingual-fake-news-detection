# Competitive Analysis: Existing Fake News Detection Apps, Websites & Open-Source Projects

## 1. Existing Ecosystem Landscape

### A. Editorial Fact-Checking Organizations (India & Global)
| Platform | Languages | Strengths | Limitations |
|---|---|---|---|
| **Alt News** (`altnews.in`) | English, Hindi | Deep investigative journalism, image/video origin tracing, high editorial credibility | Manual verification only; slow turnaround (hours/days); limited Telugu/regional scale |
| **BOOM Live** (`boomlive.in`) | English, Hindi, Bengali | IFCN-certified, WhatsApp tip-line, deepfake & multimedia debunks | Human-bottlenecked; cannot score arbitrary user-submitted articles in real time |
| **Vishvas News** (`vishvasnews.com`) | 12+ Indian languages (incl. Hindi, Telugu) | Broad regional reach, IFCN-certified | Reactive to viral claims; no automated explainable NLP classifier API |
| **Google Fact Check Explorer** | Multilingual | Aggregates global IFCN ClaimReview schemas | Only retrieves previously fact-checked claims; fails on newly emerging/unseen articles |

### B. Automated AI / Computational Platforms
| Platform / Project | Technology | Strengths | Limitations |
|---|---|---|---|
| **ClaimBuster** | Supervised NLP (SVM/Transformers) | Detects check-worthy factual claims in political text | English-centric; does not generalize to Devanagari (Hindi) or Telugu scripts |
| **Logically** (`logically.ai`) | Enterprise AI + Human-in-the-loop | Scalable threat intelligence & disinformation tracking | Closed-source proprietary SaaS; not accessible for academic reproducibility |
| **Typical GitHub / Student Repos** | Single-dataset TF-IDF or Monolingual BERT | Quick to prototype; high in-domain accuracy (>95%) | **Single-source overfitting**, train/test **story leakage**, no label harmonization, **black-box** verdicts, no unseen cross-source (E4) testing |

---

## 2. How Our Project Proceeds Better Than Existing Systems

1. **Cross-Lingual + Cross-Source Generalization (No Publisher Overfitting):**
   - Unlike single-dataset GitHub projects that memorize publisher formatting, we harmonize **multiple independent sources** (`Zenodo 2024`, `Hindi Alt 2025`, `English ISOT`, and `Telugu.xlsx`) into a unified `(text, language, label, source)` schema with strict **label inversion/harmonization** (`1=Fake, 0=Real`).
2. **Zero-Leakage SHA-256 Deduplication & Mojibake Repair:**
   - We identified and fixed two major silent failures in public datasets: (a) **15,000+ duplicate stories** across splits, and (b) **mixed Latin-1/CP1252 mojibake** in `Telugu.xlsx` that breaks standard tokenizers.
3. **Rigorous E1–E4 Benchmark Protocol:**
   - Instead of reporting a single inflated accuracy, we benchmark **E1 (Single-Source)** vs **E2 (Multi-Source)** vs **E3 (Per-Language EN/HI/TE)** vs **E4 (Unseen Cross-Source Telugu)**, directly exposing and measuring domain shift.
4. **Transparent Explainable AI (SHAP + Token Weights):**
   - Editorial sites give verdicts without automated token attribution; black-box classifiers give probabilities without reasons. Our system surfaces **SHAP / TF-IDF token weights** showing the exact English, Hindi, and Telugu words driving each Fake/Real prediction.
5. **Interactive Cross-Lingual Consistency Mode:**
   - Our **Streamlit Multilingual News Analyzer** lets fact-checkers test a claim in one language and compare it side-by-side with its translated/parallel version in another language.

---

## 3. Post-Development Suggestions & Roadmap

1. **Live Retrieval-Augmented Fact Verification (RAG):** Connect the analyzer to Google Fact Check Tools API / IFCN ClaimReview feeds so linguistic pattern detection is paired with live evidence retrieval.
2. **Code-Mixed Social Media Support (Hinglish / Tenglish):** Fine-tune **MuRIL** (`google/muril-base-cased`) or **IndicBERT** alongside XLM-RoBERTa on Romanized transliterated datasets.
3. **Full-Dataset Cloud Fine-Tuning:** Scale XLM-RoBERTa fine-tuning from local balanced subsets to the full 32,419-article corpus on T4/A100 GPU with `fp16` and 4–5 epochs.
4. **Confidence Calibration & Uncertainty Abstention:** Apply temperature scaling on validation logits and add an `"Uncertain / Needs Human Review"` band for probabilities between 45% and 55%.
5. **REST API & Browser Extension:** Wrap `predict_single` in a FastAPI endpoint so fact-checkers can highlight suspicious WhatsApp/X posts directly from a browser extension.

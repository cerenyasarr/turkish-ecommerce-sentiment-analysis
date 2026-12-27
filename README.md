# Sentiment Classification of Turkish E-Commerce Product Reviews

[![Course](https://img.shields.io/badge/CEN%20416-Data%20Mining-12284c.svg)](https://github.com/cerenyasarr/turkish-ecommerce-sentiment-analysis)
[![Dataset](https://img.shields.io/badge/Dataset-TRSAv1%20(150k)-f47230.svg)](https://huggingface.co/datasets/maydogan/Turkish_SentimentAnalysis_TRSAv1)
[![Python](https://img.shields.io/badge/Python-3.12-257de0.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-2e9e6b.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-6b7280.svg)](LICENSE)

**Maltepe University — Department of Software Engineering · 2026–2027 Fall**  
**Course Instructor:** Prof. Dr. Önder Tombuş  
**GitHub Repository:** https://github.com/cerenyasarr/turkish-ecommerce-sentiment-analysis  
**Primary Dataset (TRSAv1):** [Hugging Face (`maydogan/Turkish_SentimentAnalysis_TRSAv1`)](https://huggingface.co/datasets/maydogan/Turkish_SentimentAnalysis_TRSAv1) · [Author GitHub (`maydogan23/TRSAv1-Dataset`)](https://github.com/maydogan23/TRSAv1-Dataset) · [Paper DOI](https://doi.org/10.1177/01655515221074328)

---

## Project Summary

This project presents a comparative literature review, systematic Turkish data audit, and controlled empirical evaluation of **four classical data mining classifiers × two Turkish preprocessing pipelines (8 experimental conditions)** on the **TRSAv1** Turkish e-commerce product review benchmark:

- **Primary Metric:** Macro-F1 (`zero_division=0`, explicit 3 classes: `negative`, `neutral`, `positive`), supported by Accuracy, per-class Precision/Recall/F1, all 8 held-out test confusion matrices, same-hardware timing, paired cluster-bootstrap 95% confidence intervals ($B = 2{,}000$), and quantitative + 60-review qualitative error analysis.
- **Zero Data Leakage:** Exact conflicting duplicates removed (8,198), 1,786 near-duplicate groups kept strictly within single partitions via `StratifiedGroupKFold(n_splits=7, seed=42)`, and TF-IDF fitted exclusively on `train` (tuning) and `train+val` (final refit).
- **Key Deliverables:**
  - **Unified Final Report (30 pages):** [CEN416_01_Data_Mining_Final_Report.pdf](CEN416_01_Data_Mining_Final_Report.pdf)
  - **Final Presentation Slides (17 slides):** [Sentiment_Classification_Final_Presentation.pdf](Sentiment_Classification_Final_Presentation.pdf)
  - **Reproducible Notebooks:** `TRSAv1_members1_2_3.ipynb`, `TRSAv1_member4.ipynb`, `TRSAv1_member5.ipynb`, `TRSAv1_member6.ipynb`

---

## Team Task Distribution (Görev Dağılımı)

| Group Member | Student ID | Assigned Role | Completed Responsibilities | Primary Artifacts |
|---|---|---|---|---|
| **Duygu Nur Sertkaya** | `190706005` | Data Preparation & EDA, Text Preprocessing, Feature Extraction & TF-IDF | TRSAv1 download & quality audit, duplicate/near-duplicate detection, class & length EDA visuals, 60-review manual label check; Turkish-aware P1 & negation-preserving P2 (Zeyrek 1.1.0); group-disjoint splits & leakage-free TF-IDF matrices. | `TRSAv1_members1_2_3.ipynb`, `outputs/member1..3/`, `trsa_features/` |
| **Buse Akgül** | `220704031` | Machine Learning Models (1) | Built, tuned, and trained **Multinomial Naive Bayes** & **Logistic Regression** under P1 and P2 (Experiments 1–4); validation grids, confusion matrices, LR negation probes & refit models. | `TRSAv1_member4.ipynb`, `outputs/member4_models/` |
| **Mehmet Gümüş** | `220704009` | Machine Learning Models (2) | Built, tuned, and trained **Linear SVM (`LinearSVC`)** & **Random Forest** under P1 and P2 (Experiments 5–8); validation grids, confusion matrices, SVM/RF feature probes & refit artifacts. | `TRSAv1_member5.ipynb`, `outputs/member5_models/` |
| **Ceren Yaşar** | `220706059` | Model Evaluation, Comparison, Final Reporting & Task Distribution | Same-hardware refit & parity audit, one-time held-out test evaluation (Acc/Prec/Rec/Macro-F1), all 8 test confusion matrices, paired cluster bootstrap (H1–H3), strengths/weaknesses, quantitative & 60-review qualitative error analysis, team **task distribution**, unified final report & `README.md`. | `TRSAv1_member6.ipynb`, `outputs/member6_evaluation/`, `CEN416_01_Data_Mining_Final_Report.pdf`, `README.md` |
| **Mehmet Şenadlı** | `220706028` | Topic Conception, Literature Review & Core Report | Formulated topic, research questions (RQ1–RQ4) & hypotheses (H1–H4); narrative literature review across 32 verified references (2021–2026); core methodology/literature report foundation. | Literature Review & Core Report (Sections 1–6, 13) |
| **Esma Hafif** | `220704056` | Slides & Presentation Content | Designed slide deck architecture, visual storytelling, and presentation content summarizing literature, methodology, empirical findings, and team task distribution. | `Sentiment_Classification_Final_Presentation.pdf` |

---

## Dataset Audit & Partition Summary

- **Source:** [TRSAv1 on Hugging Face](https://huggingface.co/datasets/maydogan/Turkish_SentimentAnalysis_TRSAv1) (`TRSAv1.csv`, 150,000 raw reviews, 50,000 per class, UTF-8, SHA-256 recorded in `outputs/environment.json`)
- **Exclusions:** 11,487 records removed — 8,198 exact duplicates with conflicting labels (52.4% neutral), 3,229 consistent duplicate copies, and 60 records containing no letters.
- **Preprocessing:**
  - **P1 (Baseline):** HTML unescape/strip, NFC Unicode, Turkish-aware case folding (`I → ı`, `İ → i`), URL → `urltoken`, punctuation/emoji → spaces; stop words and negations preserved (**77,041** word types).
  - **P2 (Negation-Preserving Lemmatization):** P1 + **Zeyrek 1.1.0** unambiguous lemmatization protecting negation words (`değil`, `yok`, `hiç`, `hiçbir`, `asla`, `hayır`) and negation morphemes (`Neg`, `Unable`, `Without`) (**52,312** word types, **−32.1%**; 8/8 tested negation pairs distinct).

| Partition (`StratifiedGroupKFold`, `k=7`, `seed=42`) | Negative | Neutral | Positive | Total | Share |
|---|---:|---:|---:|---:|---:|
| **Training** (Folds 3–7) | 32,763 | 31,965 | 34,210 | **98,938** | 71.43% |
| **Validation** (Fold 2) | 6,552 | 6,392 | 6,842 | **19,786** | 14.28% |
| **Held-Out Test** (Fold 1) | 6,552 | 6,394 | 6,843 | **19,789** | 14.29% |
| **Total Retained** | **45,867** (33.11%) | **44,751** (32.31%) | **47,895** (34.58%) | **138,513** | **100.00%** |

---

## Held-Out Test Results (`n = 19,789`)

| Exp | Classifier | Cond. | Selected Param | Accuracy | Macro-F1 | Neg F1 | Neu F1 | Pos F1 | Fit (s)* | Pred (s)* |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | MostFrequent Baseline | – | `positive` | 0.3458 | 0.1713 | 0.0000 | 0.0000 | 0.5139 | 0.01 | 0.0001 |
| 1 | Multinomial NB | P1 | `alpha=0.5` | 0.7975 | 0.7966 | 0.8355 | 0.7162 | 0.8382 | 0.01 | 0.0021 |
| 2 | Multinomial NB | P2 | `alpha=1.0` | 0.7971 | 0.7959 | 0.8340 | 0.7152 | 0.8385 | 0.01 | 0.0021 |
| 3 | Logistic Regression | P1 | `C=1.0` | 0.8073 | 0.8059 | 0.8414 | 0.7274 | 0.8489 | 2.36 | 0.0020 |
| 4 | Logistic Regression | P2 | `C=1.0` | 0.8064 | 0.8051 | 0.8423 | 0.7259 | 0.8471 | 2.08 | 0.0022 |
| 5 | **Linear SVC** | **P1** | **`C=0.1`**† | **0.8088** | **0.8072** | 0.8440 | **0.7282** | **0.8493** | **1.54** | **0.0021** |
| 6 | Linear SVC | P2 | `C=0.1`† | 0.8088 | 0.8071 | **0.8444** | 0.7278 | 0.8492 | 1.55 | 0.0020 |
| 7 | Random Forest | P1 | `n_estimators=150` | 0.7756 | 0.7738 | 0.8165 | 0.6907 | 0.8142 | 157.13 | 1.4555 |
| 8 | Random Forest | P2 | `n_estimators=200`† | 0.7779 | 0.7760 | 0.8189 | 0.6919 | 0.8172 | 244.40 | 2.1223 |

*\*Same-hardware final refit (`n = 118,724`) and test inference (`n = 19,789`) measured in `TRSAv1_member6.ipynb` (Apple Silicon macOS, Python 3.12.15, scikit-learn 1.10.0, `SEED = 42`, `n_jobs = 2` for RF). †Selected value lies on the boundary of the agreed grid.*

### Key Visual Results

![Held-Out Test Macro-F1 & Accuracy Comparison](outputs/member6_evaluation/fig_H1_macro_f1_comparison.png)

![Held-Out Test Confusion Matrices Across All 8 Configurations](outputs/member6_evaluation/fig_H3_confusion_matrices_all8.png)

---

## Paired Cluster Bootstrap (`B = 2,000`) & Hypothesis Verdicts

| Hypothesis | Statement | Verdict | Key Evidence (95% Cluster-Bootstrap CI, `G = 19,328` groups) |
|---|---|---|---|
| **H1** | Four classifiers exhibit measurable Macro-F1 differences on identical splits | **Supported** | 5/6 pairwise classifier contrasts exclude 0. Linear SVC & LR are statistically tied (`Δ = −0.0021`, CI `[−0.0044, +0.0003]`), both decisively outperforming NB (+1.0–1.1 pp) and RF (+2.9–3.3 pp). |
| **H2** | P2 preprocessing changes negative or neutral F1 relative to P1 | **Not supported** | 0/12 P2 − P1 contrasts (Macro-F1, Neg F1, Neu F1 across all 4 models) exclude 0. Conservative P2 (24.75% tokens lemmatized) yields near-zero change under 50k word 1–2 gram TF-IDF. |
| **H3** | Accuracy-best configuration differs from Macro-F1-best | **Not supported** | Both metrics select **Linear SVC (P1)** (0.8088 Acc / 0.8072 Macro-F1) because cleaned TRSAv1 stays nearly balanced. |
| **H4** | Cross-source Macro-F1 differs from in-domain Macro-F1 | **Not tested (optional)** | Outside the core eight-condition TRSAv1 benchmark. |

![Paired Cluster Bootstrap Contrasts](outputs/member6_evaluation/fig_H5_bootstrap_contrasts.png)

---

## Error Analysis Summary

- **Cross-Model Consensus (P2):** All 4 classifiers agree and succeed on **70.04%** (13,860) of test reviews; **12.45%** (2,463) form an irreducible hard core where all 4 fail together. Unique single-model failures: RF **1,068**, NB **546**, LR **101**, Linear SVC **50**.
- **Hardest Slices:** Mixed-label near-duplicate groups (0.54–0.60 Macro-F1; 28.7% all-4-wrong), short reviews ≤ 3 tokens (0.689), ASCII-only reviews (0.725–0.744), and mixed-sentiment contrast markers `ama/fakat/ancak` (0.770). Reviews with explicit negation words (`değil/yok/hiç/asla`) reached **0.8441** Macro-F1, confirming negation preservation worked.

| Qualitative Error Category (60 Stratified Test Errors) | Negative | Neutral | Positive | Total | Share |
|---|---:|---:|---:|---:|---:|
| **Mixed sentiment** | 7 | 7 | 5 | **19** | 31.7% |
| **Label mismatch** | 1 | 10 | 0 | **11** | 18.3% |
| **Negation** | 4 | 1 | 4 | **9** | 15.0% |
| **Neutral or uncertain** | 0 | 5 | 3 | **8** | 13.3% |
| **Domain-specific wording** | 3 | 2 | 1 | **6** | 10.0% |
| **Informal spelling / lexical gap** | 2 | 1 | 2 | **5** | 8.3% |
| **Irony or sarcasm** | 1 | 0 | 1 | **2** | 3.3% |
| **Total Sampled** | **19** | **26** | **15** | **60** | **100.0%** |

![Quantitative Error Analysis](outputs/member6_evaluation/fig_H6_error_analysis.png)

---

## Repository Structure

```text
.
├── CEN416_01_Data_Mining_Final_Report.pdf        # Unified Final Report (30 pages, Sections 1–14, 17 figures)
├── Sentiment_Classification_Final_Presentation.pdf # Final Presentation Slide Deck (17 slides, 16:9)
├── TRSAv1_members1_2_3.ipynb                     # Duygu: Data audit, P1/P2 preprocessing, splits & TF-IDF
├── TRSAv1_member4.ipynb                          # Buse: Multinomial NB & Logistic Regression (Exp 1–4)
├── TRSAv1_member5.ipynb                          # Mehmet Gümüş: Linear SVC & Random Forest (Exp 5–8)
├── TRSAv1_member6.ipynb                          # Ceren: Held-out test evaluation, bootstrap & error analysis
├── trsa_features/                                # Frozen TF-IDF matrices (.npz), labels (.npy), splits.csv, config.json
└── outputs/
    ├── environment.json                          # Dataset SHA-256 & Members 1–3 environment
    ├── member1_data_audit/                       # Audit tables, 5 EDA figures & inspection samples
    ├── member2_preprocessing/                    # Negation tests, P2 token decisions & vocabulary figure
    ├── member3_features/                         # Partition & TF-IDF metadata tables
    ├── member4_models/                           # Validation grids, confusion matrices, LR probes & NB/LR models
    ├── member5_models/                           # Validation grids, confusion matrices, SVM/RF probes & SVM models
    └── member6_evaluation/                       # Held-out test tables, 7 figures, bootstrap, error analysis & JSONs
```

---

## Environment & Reproduction

```bash
# 1. Clone the repository
git clone https://github.com/cerenyasarr/turkish-ecommerce-sentiment-analysis.git
cd turkish-ecommerce-sentiment-analysis

# 2. Create virtual environment (Python 3.12+)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy pandas scipy scikit-learn matplotlib joblib jupyter nbconvert

# 3. Reproduce Member 6's unified test evaluation, cluster bootstrap & error analysis
#    (uses frozen trsa_features/ matrices without refitting any vectorizer)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace TRSAv1_member6.ipynb
```

> **Note on Random Forest `.joblib` files:** `outputs/member5_models/models/*_rf_*_final.joblib` are excluded via `.gitignore` due to file size. `TRSAv1_member6.ipynb` deterministically refits all eight locked configurations (`SEED = 42`) on `X_{p1,p2}_final_trainval.npz` so that timing comparisons are hardware-consistent while verifying saved-model parity for Experiments 1–6 (99.19%–100.00% agreement).

---

## Dataset Links, Citation & Ethics

- **Hugging Face Dataset:** https://huggingface.co/datasets/maydogan/Turkish_SentimentAnalysis_TRSAv1
- **Author GitHub Repository:** https://github.com/maydogan23/TRSAv1-Dataset
- **Citation:** Aydoğan, M. & Kocaman, V. (2023). *TRSAv1: A new benchmark dataset for classifying user reviews on Turkish e-commerce websites*. Journal of Information Science, 49(6), 1711–1725. https://doi.org/10.1177/01655515221074328
- **Ethics & License:** Research use of TRSAv1 for sentiment classification is explicitly permitted with citation [29]. Repository code is licensed under [MIT](LICENSE).

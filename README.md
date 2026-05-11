# Greenwashing Detection Classifier
### Can machine learning tell the difference between real sustainability and marketing spin?

---

## Overview
This project trains a Logistic Regression classifier to detect **greenwashing** — 
the practice of making misleading environmental claims — in consumer-facing product 
descriptions and reviews. It uses TF-IDF vectorization to convert text into numerical 
features and identify linguistic patterns that separate genuine eco-claims from vague 
marketing language.

---

## Key Findings
- The model correctly identifies vague, emotion-driven language ("greener future", 
  "kind to the earth") as greenwashing signals
- Specific, verifiable claims ("third party auditor", "40% lower verified by government 
  testing") are flagged as genuine
- Confidence scores of 52–65% reflect honest uncertainty with a small training dataset 
  — a larger dataset would significantly improve performance
- TF-IDF bigrams (two-word combinations) are more informative than single words for 
  detecting greenwashing patterns

---

## Model Performance
| Metric | Score |
|--------|-------|
| Accuracy | 62% |
| Genuine Precision | 100% |
| Greenwashing Recall | 100% |

*Note: Performance is limited by dataset size (40 samples). This is a proof-of-concept 
demonstrating the NLP pipeline — production deployment would require thousands of 
labeled examples.*

---

## Tools & Libraries
- Python 3
- scikit-learn — TF-IDF vectorization + Logistic Regression
- pandas — data handling
- matplotlib & seaborn — confusion matrix + coefficient visualization
- Jupyter Notebook

---

## Project Structure
greenwashing-detector/
│
├── greenwashing_detector.ipynb   # Main notebook
├── greenwashing_charts.png       # Confusion matrix + top features chart
└── README.md                     # This file
---

## How It Works
1. Reviews are labeled as **Genuine (0)** or **Greenwashing (1)**
2. TF-IDF converts text into weighted word/phrase frequency vectors
3. Logistic Regression learns which words predict each class
4. New text is classified in real time with a confidence score

---

## Live Predictor Example
```python
detect_greenwashing("Our eco-friendly formula is kind to the earth.")
# Verdict: GREENWASHING | Confidence: 59.8%

detect_greenwashing("Certified by an independent third party auditor.")
# Verdict: GENUINE | Confidence: 52.7%
```

---

## Research Context
Greenwashing is a growing concern in ESG marketing research. This project demonstrates 
how NLP classifiers can flag potentially misleading sustainability claims — relevant to 
consumer protection, brand trust research, and AI-assisted marketing analytics.

---

*Built by Navya Bhatt | 2026*
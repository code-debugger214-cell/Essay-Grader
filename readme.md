<div align="center">

  # 🎓 AI Essay Grader & Linguistic Diagnostic Engine

  **An automated, classical Machine Learning & NLP scoring pipeline built on the Hewlett Foundation ASAP dataset.**  
  *Predicts essay quality scores and delivers actionable, percentile-backed linguistic feedback in under 50ms.*

  [![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
  [![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
  [![QWK Metric](https://img.shields.io/badge/QWK%20Score-0.7734-emerald?style=for-the-badge&logo=target)](https://github.com/Ayushbaghel1901/AI-Essay-Grader)
  [![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

  [Features](#-key-features) • [Architecture](#-system-architecture) • [ML Benchmarks](#-ml-benchmarks--results) • [Local Setup](#-quick-start) • [API Specs](#-api-reference)

</div>

---

## 📌 Executive Summary

Manual essay grading for coaching institutes, educational platforms, and tutors is **slow, unscalable, and susceptible to grader fatigue**. Existing LLM API solutions are often **expensive, slow (multi-second latency), and prone to hallucinated feedback**.

**AI Essay Grader** provides a ultra-fast, deterministic, zero-API-cost alternative powered by classical Natural Language Processing (TF-IDF vectorization) and Ensemble Machine Learning (Random Forest Regressor). Trained on **1,783 real-world student essays** from the ASAP (Automated Student Assessment Prize) benchmark dataset, the system achieves a **Quadratic Weighted Kappa (QWK) of 0.7734 on unseen test data**, matching expert human-grader correlation bounds ($0.60 - 0.75$).

---

## ✨ Key Features

- **⚡ Dual-Scale Scoring System:** Predicts official rubric scores on the **2–12 scale** alongside a normalized **0–100 UI score** for intuitive student comprehension.
- **📊 Percentile-Backed Linguistic Diagnostics:** Evaluates 5 core structural metrics against empirical dataset distributions ($P_{10}, P_{25}, P_{75}, P_{90}$):
  - 📏 **Word Count & Sentence Count** (Volume & Depth)
  - 🧠 **Vocabulary Richness** (Type-Token Ratio / Lexical Diversity)
  - ✍️ **Average Sentence Length** (Syntactic Complexity)
  - 🔍 **Grammar Error Heuristic** (Capitalization & Repeated Word Detection)
- **🚀 Sub-50ms Inference:** Pure CPU-bound inference utilizing serialized scikit-learn models without external API calls or GPU requirements.
- **🎨 Glassmorphic UI:** Custom modern web interface featuring animated fluid background blobs, dynamic badges, real-time error handling, and fully responsive layouts.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Student Submits Essay Text] --> B[Flask Web Server /score]
    
    subgraph Feature Extraction & Vectorization Pipeline
        B --> C[Extract 5 Structural Features]
        B --> D[TF-IDF Vectorizer 500 n-grams]
        C --> E[Word Count, Sentence Count, Vocab Richness, Avg Sent Length, Grammar Errors]
        D --> F[Sparse TF-IDF Matrix]
        E --> G[Feature Fusion Concatenate]
        F --> G
    end

    subgraph Machine Learning Scoring Engine
        G --> H[Random Forest Regressor model.pkl]
        H --> I[Raw Continuous Score]
        I --> J[Clip & Round to Rubric Scale 2-12]
        I --> K[Linear Rescale to Percentage Scale 0-100]
    end

    subgraph Percentile Diagnostic Engine
        C --> L[Compare against thresholds.pkl]
        L --> M[Generate Feature Classification: Good / Mild Notes / Notable]
    end

    J --> N[JSON API Response]
    K --> N
    M --> N
    N --> O[Dynamic Web UI Render]
```

---

## 🧪 ML Benchmarks & Methodology

### 1. Dataset & Stratified Split
- **Source:** [Hewlett Foundation Automated Student Assessment Prize (ASAP)](https://www.kaggle.com/c/asap-aes) - Essay Set 1.
- **Sample Size:** 1,783 persuasive student essays (Score range: $2 \dots 12$).
- **Split Ratio:** $70\%$ Train ($1,247$), $15\%$ Validation ($267$), $15\%$ Test ($268$).
- **Sampling Strategy:** Stratified train/val/test split preserving domain score distributions.

### 2. Feature Engineering & Representation
The system combines **engineered domain features** with **unigram/bigram n-gram term frequencies**:
1. **$5 \times$ Engineered Linguistic Features:** Calculated directly via Regex string extraction.
2. **$500 \times$ TF-IDF Text Features:** Extracted using sub-linear TF scaling across unigrams and bigrams.
3. **Merged Matrix:** Total feature dimension of $505$ features per essay instance.

### 3. Model Comparison Table

Evaluation relies on **Quadratic Weighted Kappa (QWK)**, the global standard metric for essay grading that penalizes larger score discrepancies quadratically rather than linearly.

| Model | Architecture Details | Validation QWK | Test QWK | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Naive Baseline** | Predicts mean training score | `0.0000` | N/A | Benchmark |
| **Ridge Regression** | L2 Regularized Linear Model ($\alpha=1.0$) | `0.8032` | — | Evaluated |
| **Random Forest** | 100 Ensemble Trees (Optimized) | **`0.8364`** | **`0.7734`** | **Selected** |

> 💡 **Result Note:** A Test QWK of **`0.7734`** places this light model within the top bracket of inter-human rater reliability ($0.60 \dots 0.75$), validating that statistical NLP heuristics correlate strongly with human essay assessment.

---

## 📊 Diagnostic Feedback Rules Matrix

The diagnostic engine maps raw extracted metrics against dataset percentile thresholds (`thresholds.pkl`):

```
Percentile Buckets:  [ P10 ] ------- [ P25 ] ------- [ P75 ] ------- [ P90 ]
```

| Metric | Bottom 10% ($\le P_{10}$) | 10%–25% ($P_{10}\dots P_{25}$) | Middle ($P_{25}\dots P_{75}$) | 75%–90% ($P_{75}\dots P_{90}$) | Top 10% ($> P_{90}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Grammar Errors** | 🟢 Good | 🟢 Good | 🟢 Good | 🟡 Mild Notes | 🔴 Notable |
| **Vocab Richness** | 🔴 Notable | 🟡 Mild Notes | 🟢 Good | 🟢 Good | 🟢 Good |
| **Word Count** | 🔴 Notable | 🟡 Mild Notes | 🟢 Good | 🟡 Mild Notes | 🔴 Notable |
| **Sentence Count**| 🔴 Notable | 🟡 Mild Notes | 🟢 Good | 🟡 Mild Notes | 🔴 Notable |
| **Avg Sent Length**| 🔴 Notable | 🟡 Mild Notes | 🟢 Good | 🟡 Mild Notes | 🔴 Notable |

---

## 📁 Repository Directory Structure

```
AI-Essay-Grader/
│
├── app.py                  # Flask Web Server & Endpoint Route Handlers
├── model.pkl               # Serialized Random Forest Regressor Model
├── vectorizer.pkl          # Serialized TF-IDF Vectorizer (500 features)
├── thresholds.pkl          # Empirical Percentile Thresholds (P10, P25, P75, P90)
├── requirements.txt        # Production Dependencies
├── runtime.txt             # Python Runtime Specification (Python 3.10+)
├── .gitignore              # Ignored Files & Data Exclusions
│
├── notebooks/
│   └── Essay_reader.ipynb  # Comprehensive Data Cleaning, EDA & Modeling Pipeline
│
└── templates/
    └── index.html          # Modern Glassmorphic Frontend (HTML5/CSS3/JS)
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.9+** installed on your system.
- Git for cloning the repository.

### 1. Clone the Repository
```bash
git clone https://github.com/Ayushbaghel1901/AI-Essay-Grader.git
cd AI-Essay-Grader
```

### 2. Create & Activate a Virtual Environment
```bash
# On macOS / Linux:
python3 -m venv venv
source venv/bin/activate

# On Windows (PowerShell):
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Web Application
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

---

## 🔌 API Reference

### Evaluate Essay

- **URL:** `/score`
- **Method:** `POST`
- **Content-Type:** `application/json`

#### Request Payload
```json
{
  "essay": "Dear local newspaper, I strongly believe that computers have a positive effect on student learning..."
}
```

#### Success Response (`200 OK`)
```json
{
  "predicted_score": 8,
  "raw_score": 8.3142,
  "score_out_of_100": 63,
  "feedback": [
    "word_count: value=336.00 (middle range) -> good",
    "sentence_count: value=28.00 (middle range) -> good",
    "vocab_richness: value=0.53 (middle range) -> good",
    "avg_sentence_length: value=12.00 (middle range) -> good",
    "grammar_errors: value=3.00 (middle range) -> good"
  ]
}
```

#### Error Response (`400 Bad Request`)
```json
{
  "error": "Missing or empty 'essay' field in JSON request body"
}
```

---

## 🛠️ Retraining the Model

To re-train the models or experiment with new feature engineering techniques:

1. Download the [ASAP Kaggle Dataset (`training_set_rel3.tsv`)](https://www.kaggle.com/c/asap-aes/data).
2. Create a `data/` directory in the repository root and place `training_set_rel3.tsv` inside it.
3. Launch Jupyter Lab / Notebook:
   ```bash
   jupyter notebook notebooks/Essay_reader.ipynb
   ```
4. Run all cells. The pipeline will automatically train the models, save `model.pkl`, `vectorizer.pkl`, and `thresholds.pkl`, and output QWK metrics.

---

## ⚠️ Known Limitations

In the interest of engineering transparency, the following technical trade-offs are noted:

1. **Top-Score Variance:** The model tends to underpredict top-tier scores ($11-12$) due to extreme class imbalance in student essay corpora.
2. **Punctuation Dependency:** Sentence boundary parsing relies on standard punctuation (`.!?`). Essays lacking standard punctuation may yield distorted sentence length calculations.
3. **Domain Specificity:** Calibrated specifically for persuasive student writing (ASAP Essay Set 1). Rubric thresholds may differ for narrative or expository writing.

---

## 🔮 Future Roadmap

- [ ] **Transformer Integration:** Fine-tune DeBERTa-v3 / BERT models to benchmark against classical Random Forest baselines.
- [ ] **LLM Feedback Synthesis:** Integrate local LLM agents for deep semantic and thematic essay recommendations.
- [ ] **Multi-Prompt Extension:** Support all 8 ASAP essay prompts with prompt-specific rubric calibration.

---

## 📄 License & Attribution

Distributed under the **MIT License**. See `LICENSE` for more information.  
Special thanks to **The William and Flora Hewlett Foundation** for providing the ASAP AES benchmark dataset.
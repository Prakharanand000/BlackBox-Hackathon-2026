# The Data Gamblers: BlackBox Hackathon

**Digital Doppelganger Challenge | UC Davis MSBA | March 2026**

**Team:** Prakhar Anand, Vaishali Hireraddi, Aishwarya Srivastava

---

## Results

| Metric | Score |
|--------|-------|
| **Pearson Correlation** | **0.1661** |
| **Accuracy** | **65.6%** |
| **Leaderboard Position** | **1st Place** |
| Submissions Used | 18 of 35 |
| Predictions Made | 12,513 |

---

## The Challenge

233 real people completed extensive personality surveys (Big Five, NFC, CRT, demographics, political views, media habits). Given their training answers, predict how 150 of them would respond to **84 unseen test questions** across 6 categories:

1. **Personal Background** - demographics, health, employment
2. **Political & Social Views** - ideology, social attitudes
3. **News Sharing Preferences** - importance of headline, source, etc.
4. **News Sharing Behavior** - likelihood to share specific headlines
5. **Information Sharing Behavior** - accuracy determination methods
6. **Media Trust & Accuracy** - source trustworthiness, headline accuracy

Scored on **accuracy** (how close to the true answer) and **Pearson correlation** (whether you know WHO is different from WHO).

---

## Our Approach: V18 Hybrid Pipeline

Our best model (Run 15, V18) uses a four-layer architecture:

```
Data (233 personas x 3 formats: JSON, TXT, CSV)
        |
        v
EDA + Parsing + Feature Engineering
  - Parse Q&A pairs from JSON
  - Extract Big Five, NFC, CRT from TXT via regex
  - spaCy 300-dim embeddings + cosine similarity matrix
  - Merge 4 survey CSVs (778 features), z-scores, PCA (10 dims), 10 composites
        |
        v
Layer 1: Dual Prediction Engines
  - Claude API: 12K char persona text + 84 Qs per call (strong categories)
  - 5 Hand-crafted ML functions (weak categories)
        |
        v
Layer 2: Adaptive Blending
  - Agreement-aware weighting (agree: 60% ML, disagree: 20% ML)
        |
        v
Layer 3: Persona Bias Shift
  - Extraversion -> sharing, NFC -> skepticism, polarity -> political
        |
        v
Layer 4: Variance Scaling
  - center + (pred - center) * 1.12, NFC-modulated
        |
        v
Output: 12,513 predictions (r = 0.166, acc = 65.6%)
```

---

## Score Progression

| Run | Approach | Correlation | Accuracy | Key Insight |
|-----|----------|-------------|----------|-------------|
| 1 | LLaMA 3.2 zero-shot | -0.002 | 47.9% | Local LLM can't reason about persona profiles |
| 2 | Heuristic rules | 0.031 | 55.6% | Demographics easy, behavior needs personality |
| 3 | Personality inference | 0.087 | 62.1% | Big Five traits predict behavior (Political r=0.255) |
| 5 | PCA composites | 0.094 | 61.7% | PCA helped Info Sharing but hurt Politics |
| **7** | **Claude API** | **0.141** | **66.6%** | **Breakthrough: LLM reasoning on full persona text** |
| 7b | XGBoost/LightGBM | 0.118 | 62.3% | Question-blind, overfit on 233 samples |
| 12 | V8 + ML blend (35%) | 0.148 | 66.4% | Fixed blend works but ceiling at 0.148 |
| 13 | LLaMA fine-tuning | -0.015 | 50.0% | Failed: mode collapse, 233 samples too few |
| **15** | **V18: Adaptive + variance** | **0.166** | **65.6%** | **Best: Adaptive blend + variance scaling** |

---

## The 5 ML Functions

These are expert systems encoding psychometric theory, not trained models:

| Function | Scale | What It Predicts | Key Drivers |
|----------|-------|-----------------|-------------|
| `ml_sharing_7()` | 1-7 | News sharing likelihood | Extraversion (0.7), self-monitoring (0.5), NFC (-0.3) |
| `ml_trust_100()` | 0-100 | Media trustworthiness | Source baselines + NFC*7 + CRT*5 + financial*3 |
| `ml_sharing_6()` | 1-6 | Sharing/humor/accuracy | CRT for fake detection, Extraversion |
| `ml_importance_7()` | 1-7 | Importance of sharing factors | NFC, |polarity|, closure |
| `ml_accuracy_det_5()` | 1-5 | Accuracy determination | NFC, CRT, financial literacy |

---

## Category Results (V8 vs V18)

| Category | V8 (Claude Only) | V18 (Final) | Gain |
|----------|-----------------|-------------|------|
| Personal Background | 0.264 | 0.272 | +0.008 |
| Political & Social Views | 0.345 | 0.347 | +0.002 |
| Information Sharing | 0.074 | 0.146 | **+0.072 (+97%)** |
| News Sharing Behavior | 0.077 | 0.100 | +0.023 (+30%) |
| Media Trust & Accuracy | 0.054 | 0.070 | +0.016 (+30%) |
| News Sharing Preferences | 0.053 | 0.041 | -0.012 (regressed) |
| **Overall** | **0.141** | **0.166** | **+0.025** |

Net tradeoff: 1% accuracy cost for 18% correlation gain.

---

## Repository Structure

```
blackbox-hackathon/
├── README.md
├── notebooks/
│   └── blackbox_pipeline.ipynb      # Full pipeline: 57 cells, 15 runs, all code + outputs
├── docs/
│   ├── blackbox_hackathon_solution_deep_dive.pdf   # Detailed technical report (9 sections, 6 diagrams)
│   └── ml_functions_reference.xlsx                  # Complete ML function specs (10 columns x 5 functions)
└── presentation/
    └── The_Data_Gamblers_x_BlackBox.pptx            # 4-slide presentation deck
```

---

## Technical Stack

- **Python**: pandas, numpy, scikit-learn (StandardScaler, PCA, Ridge, RandomForest)
- **NLP**: spaCy `en_core_web_md` (300-dim embeddings), regex parsing
- **LLM**: Claude Sonnet API (prompt-engineered for persona reasoning)
- **ML (tried)**: XGBoost, LightGBM, LoRA/Unsloth (LLaMA fine-tuning)
- **ML (final)**: 5 hand-crafted expert systems using psychometric coefficients

---

## Key Takeaway

Predicting individual survey responses is about understanding what makes each person unique. Claude understood WHAT each person is like from their text. The ML models knew HOW personality traits statistically translate to survey answers. The adaptive blending knew WHEN to trust which engine. And the variance scaling made sure we expressed those differences loudly enough for the correlation metric to pick them up.

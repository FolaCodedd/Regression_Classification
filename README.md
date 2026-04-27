# STAT53894 – Assignment 4: The Predictive Modeling Challenge

**Author:** Folayinka Afolabi  
**Student ID:** 991843165  
**Dataset:** [Bank Marketing – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing)

---

## Overview

This project applies supervised machine learning techniques to a real-world bank telemarketing dataset. Two prediction tasks are tackled:

| Task | Target Variable | Type |
|------|----------------|------|
| Regression | `duration` – length of last phone call (seconds) | Continuous |
| Classification | `y` – did the client subscribe to a term deposit? | Binary (yes / no) |

---

## Dataset Description

The dataset contains results of direct phone-based marketing campaigns run by a Portuguese bank. Key variables include:

| Variable | Type | Description |
|----------|------|-------------|
| `age` | Integer | Client's age in years |
| `job` | Categorical | Type of employment (e.g., admin, blue-collar, retired) |
| `marital` | Categorical | Marital status (married, single, divorced) |
| `education` | Categorical | Highest education level attained |
| `default` | Binary | Whether the client has credit in default |
| `balance` | Integer | Average yearly account balance (euros) |
| `housing` | Binary | Whether the client has a housing loan |
| `loan` | Binary | Whether the client has a personal loan |
| `contact` | Categorical | Communication channel (cellular or telephone) |
| `month` | Date | Month of last contact |
| `duration` | Integer | **Regression target** – last call length in seconds |
| `campaign` | Integer | Number of contacts during current campaign |
| `pdays` | Integer | Days since last contact from a previous campaign |
| `previous` | Integer | Number of contacts before this campaign |
| `poutcome` | Categorical | Outcome of the previous marketing campaign |
| `y` | Binary | **Classification target** – subscribed to term deposit? |

---

## Project Structure

```
Assignment4_Folayinka_Afolabi_991843165.ipynb
├── Task 1 – Dataset Selection & Problem Definition
├── Task 2 – Linear Regression (Predicting Call Duration)
├── Task 3 – Classification Model Comparison
└── Task 4 – Precision-Recall Evaluation
```

---

## Tasks

### Task 1 – Dataset Selection & Problem Definition

- Loaded the Bank Marketing dataset (semicolon-separated CSV)
- Identified regression and classification targets
- Converted object columns to `category` dtype
- Confirmed no missing values

---

### Task 2 – Linear Regression: Predicting Call Duration

**Predictors used:**
- Numerical: `age`, `balance`, `campaign`
- Categorical (one-hot encoded): `job`, `education`

**Model:** OLS Linear Regression via `statsmodels`

**Results:**
- **R²:** 0.0051 (0.51%) — the model explains very little variance in call duration
- **RMSE:** 259.36 seconds (~4.3 minutes)

**Top 3 Predictors by Coefficient Magnitude:**

| Predictor | Effect vs. Reference (`admin.`) |
|-----------|-------------------------------|
| `job_unemployed` | +49.68 seconds longer calls |
| `job_retired` | +49.38 seconds longer calls |
| `job_self-employed` | +24.10 seconds longer calls |

**Interpretation:** Clients with more flexible schedules (unemployed, retired, self-employed) tend to stay on calls longer. However, the model's low R² suggests call duration is largely driven by factors not captured here (e.g., client mood, interest level).

---

### Task 3 – Classification Model Comparison

**Predictors used:**
- Numerical: `age`, `balance_scaled` (MinMax), `campaign`, `duration`
- Categorical (one-hot encoded): `job`, `marital`, `education`
- Target encoded: `y` → 1 (yes), 0 (no)

**Train/Test Split:** 80% / 20% (stratified sample of 5,000 records)

**Models compared:**

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 88.9% | 78.26% | 14.52% | 0.2449 |
| Naive Bayes | 78.0% | 28.76% | 52.42% | 0.3714 |
| LDA | 89.0% | 68.42% | 20.97% | ~0.32 |

**Best Model: Naive Bayes**  
Since **False Negatives are more costly** in this business context (missing a real subscriber = lost revenue), Naive Bayes was selected for its superior **Recall (52.42%)** and **F1 Score (0.3714)**.

---

### Task 4 – Precision-Recall Evaluation

Using the best model (Naive Bayes), a Precision-Recall curve was plotted and an optimal classification threshold was determined by maximizing the F1 score.

**Optimal Threshold: 0.5791**

| Metric | Value |
|--------|-------|
| Precision | 32.17% |
| Recall | 52.42% |
| F1 Score | 0.3980 |

**Justification:** The bank should accept lower precision (roughly 1 in 3 flagged clients actually converts) in exchange for catching more than half of all real subscribers. False Negatives represent missed revenue, making high Recall the priority.

---

## Dependencies

```python
pandas
numpy
scikit-learn
statsmodels
matplotlib
seaborn
```

Install all dependencies:

```bash
pip install pandas numpy scikit-learn statsmodels matplotlib seaborn
```

---

## How to Run

1. Download the [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) and place `bank-full.csv` in the same directory as the notebook.
2. Install the required dependencies (see above).
3. Open the notebook and run all cells in order.

---

## Key Takeaways

- **Regression:** Employment type is the strongest predictor of call duration, but overall model fit is poor — call duration is difficult to predict from demographic data alone.
- **Classification:** Naive Bayes, despite lower accuracy, is the most business-appropriate model due to its high recall, minimizing missed sales opportunities.
- **Threshold Tuning:** Adjusting the classification threshold from the default 0.5 to 0.5791 optimizes the F1 score and aligns model behavior with the business objective.

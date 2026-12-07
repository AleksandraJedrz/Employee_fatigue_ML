# Employee_fatigue_ML
Machine learning project predicting work-related fatigue in Germany using Logistic Regression and Random Forest (Python, Scikit-Learn).

# Beyond Working Hours: Predicting Work-Related Fatigue in Germany

## 📌 Overview
This Data Mining and Machine Learning project investigates the key drivers of **work-related fatigue among employees in Germany**. Developed as an analytical project at the SGH Warsaw School of Economics, the study goes beyond standard working hours to evaluate how job demands, schedule autonomy, workplace support, and demographics impact employee exhaustion.

A core focus of this repository is **cost-sensitive threshold optimization**—translating predictive probabilities into actionable HR and organizational well-being interventions while balancing the operational costs of false positives and false negatives.

---

## 📊 Dataset
* **Source:** Based on survey data from the **European Social Survey (ESS)** (Round 10, Germany).
* **Preprocessing:** The repository includes a cleaned, ready-to-use dataset (`Dinh_Jędrzejczyk_Panchangam.csv`) filtered for valid working respondents, with handled missing codes and engineered features ready for classification modeling.

---

## 🚀 Methodology & Workflow
1. **Exploratory Data Analysis (EDA) & Preprocessing:**
   * Data cleaning, handling survey-specific missing values, and feature selection across 15 socio-demographic and workplace variables.
   * Analyzing relationships between weekly work hours, overtime expectations, schedule control, managerial support, and reported fatigue.
2. **Predictive Modeling:**
   * Trained and compared **Logistic Regression** and **Random Forest** classifiers using a unified preprocessing pipeline.
   * Tuned hyperparameters via **5-fold Stratified Cross-Validation** (achieving a test **ROC-AUC ≈ 0.70**).
3. **Cost-Sensitive Decision Optimization:**
   * Defined an asymmetric business cost matrix: **False Negative (FN) = 2** (missing an exhausted employee) vs. **False Positive (FP) = 1** (flagging a non-fatigued employee).
   * Derived and applied an optimal probability threshold of **0.33** ($\frac{1}{1+2}$), increasing recall to **73.1%** and reducing hypothetical misclassification costs compared to the default 0.50 cutoff.

---

## 📂 Repository Files
* **`employee_fatigue_model.ipynb`** – Full Jupyter Notebook containing data preprocessing, EDA, predictive modeling, evaluation metrics, and detailed methodology.
* **`germany_fatigue_data.csv`** – Cleaned dataset ready for modeling.
* **`employee_fatigue_presentation.pdf`** – Executive presentation summarizing research motivation, model comparison, cost-benefit analysis, and business recommendations.
* **`README.md`** – Project documentation.

---

## 🔍 Key Findings & Business Recommendations
* **Top Predictors:** Work schedule control, usual weekly working hours, expected overtime frequency, and managerial support for work-life balance are the strongest predictors of fatigue.
* **Actionable Strategy:** Pilot the **Random Forest model at a 0.33 decision threshold** to prioritize voluntary, confidential well-being check-ins and workload reviews for high-risk groups.

---

## 🛠️ Tech Stack
* **Programming Language:** Python
* **Data Analysis & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn` (LogisticRegression, RandomForestClassifier, StratifiedKFold)

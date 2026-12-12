# Credit Default Risk & Probability of Default (PD) Scoring Engine

## Project Overview

This project develops a machine learning-based credit risk scoring engine to estimate the probability of default (PD) and classify loan applicants according to their credit risk.

Using the German Credit dataset, the project explores data analysis, preprocessing, model development, threshold selection, and cost-sensitive evaluation. The main objective is to demonstrate how predictive modeling can support credit risk assessment and lending decisions.

## Business Problem

Financial institutions need to assess the risk that a borrower may fail to meet their credit obligations.

A credit scoring model can support this process by estimating the likelihood of default. However, classification decisions involve a trade-off:

- **False Negative (FN):** An actual defaulter is classified as a non-defaulter.
- **False Positive (FP):** A non-defaulter is classified as a potential defaulter.

The relative business impact of these errors depends on the bank's risk appetite and lending policy.

## Dataset

- **Source:** [UCI Machine Learning Repository – Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- **Observations:** 1,000
- **Features:** 20 input features
- **Target:** Binary credit classification

### Target Definition

The original UCI target coding was converted into a binary variable:

| Target | Meaning |
|---|---|
| 0 | Good credit / Non-default |
| 1 | Bad credit / Default |

The dataset contains 700 non-default observations (70%) and 300 default observations (30%).

The dataset is downloaded directly from the UCI source when the notebook is executed.

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Dataset structure and data type inspection.
- Missing-value and duplicate checks.
- Target distribution analysis.
- Numerical feature distributions and descriptive statistics.
- Categorical feature analysis against default rates.
- Outlier investigation using the IQR method.

### 2. Data Preprocessing
- Train-test split with stratification.
- Standardization of numerical features using `StandardScaler`.
- One-hot encoding of categorical features using `OneHotEncoder`.
- Preprocessing integrated into a Scikit-learn Pipeline to help prevent data leakage during model training and cross-validation.

### 3. Model Development

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Logistic Regression was developed as the baseline model. Random Forest and XGBoost were added for comparative evaluation.

### 4. Model Evaluation

The models were assessed using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix

### 5. Probability of Default and Threshold Analysis

The Logistic Regression pipeline generates predicted probabilities that can be interpreted as estimated default risk scores.

Different classification thresholds were investigated to demonstrate how changing the decision boundary affects default detection and classification errors.

Out-of-fold (OOF) predictions generated through stratified cross-validation were also used for threshold analysis and model comparison.

### 6. Cost-Sensitive Analysis

Illustrative cost scenarios were explored to examine the impact of assigning different relative costs to false positives and false negatives.

These assumptions are analytical examples only and do not represent the actual cost structure or lending policy of a specific financial institution.

## Key Results

### Baseline Model Comparison

The following results were obtained on the test set using a classification threshold of 0.50:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7800 | 0.6667 | 0.5333 | 0.5926 | 0.8040 | 0.6351 |
| Random Forest | 0.7500 | 0.6389 | 0.3833 | 0.4792 | 0.7889 | 0.5986 |
| XGBoost | 0.7600 | 0.6765 | 0.3833 | 0.4894 | 0.7896 | 0.6243 |

Logistic Regression achieved the strongest baseline results across most of the reported metrics, while XGBoost achieved the highest precision.

### Illustrative Threshold Analysis

For Logistic Regression, lowering the classification threshold from 0.50 to 0.20 produced the following changes:

| Metric | Threshold 0.50 | Threshold 0.20 |
|---|---:|---:|
| Accuracy | 78.00% | 65.50% |
| Precision | 66.67% | 45.87% |
| Recall | 53.33% | 83.33% |
| F1-score | 59.26% | 59.17% |
| False Positives | 16 | 59 |
| False Negatives | 28 | 10 |

The lower threshold increased default detection (Recall) and reduced false negatives, but also increased false positives.

This illustrates why threshold selection should reflect business priorities rather than relying on a single performance metric.

## Model Artifact

The trained Logistic Regression pipeline is saved as:

`credit_default_risk_project/results/credit_scoring_system.pkl`

The saved artifact includes the preprocessing steps and trained classifier, allowing the complete pipeline to be loaded for subsequent predictions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook

## Repository Structure

```text
credit-default-risk-scoring/
?
??? README.md
??? requirements.txt
??? .gitignore
?
??? credit_default_risk_project.ipynb
?
??? credit_default_risk_project/
?   ??? figures/
?   ??? results/
?       ??? credit_scoring_system.pkl
?
???
```

The notebook downloads the dataset from UCI and creates the project output directories when executed.

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/your-username/credit-default-risk-scoring.git
   ```

2. Navigate to the project directory:

   ```bash
   cd credit-default-risk-scoring
   ```

3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open the project notebook and execute the cells in order.

An internet connection is required to download the dataset from UCI.

## Limitations and Practical Considerations

- The dataset contains only 1,000 observations; results may not generalize to larger or more recent lending populations.
- The test set was used for model evaluation and comparison. Further validation on an independent dataset is required before operational deployment.
- The Random Forest model used class weighting, while Logistic Regression and XGBoost did not. Therefore, the model comparison is not fully controlled for class imbalance treatment.
- Cost scenarios are illustrative assumptions, not actual bank loss estimates.
- No classification threshold is presented as universally optimal or approved for operational use.
- Features such as `personal_status_sex` and `foreign_worker` require careful fairness, ethical, and regulatory review before any real-world use.
- Additional probability calibration and stability analysis would be necessary before using predicted probabilities in a production credit decision system.

## Disclaimer

This project is developed for educational and portfolio demonstration purposes. It is not a production-ready credit decision system and should not be used to make real lending decisions without appropriate independent validation, governance, fairness assessment, and regulatory review.

## Author

Developed as a machine learning and quantitative credit risk portfolio project.
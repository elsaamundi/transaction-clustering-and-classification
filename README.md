# transaction-clustering-and-classification
# Transaction Behavior Clustering and Fraud Detection Pipeline

This repository contains an end-to-end Machine Learning pipeline developed to analyze transaction behavior, detect anomalies, and identify financial fraud. The project transitions from an unsupervised clustering approach to a supervised classification model.

## 📁 Repository Structure

- `data_clustering_inverse.csv` : Prepared transaction dataset including customer demographics, financial balances, and transaction details with preprocessed categorical and scaled numerical features.
- `classification_pipeline.pkl` : The trained and serialized Scikit-Learn Pipeline containing the `ColumnTransformer` (OneHotEncoder for categorical features) and the optimized classification model.
- `notebook.ipynb` : The main Jupyter Notebook detailing Data Preprocessing, Feature Engineering, Splitting, and Model Evaluation.

## 🛠️ Tech Stack & Pipeline Architecture

- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `seaborn`, `matplotlib`
- **Machine Learning:** `scikit-learn`
- **Model Deployment & Export:** `joblib`

### Preprocessing Layer (ColumnTransformer)
To prevent data leakage and ensure an automated production-ready workflow, all transformations are bundled inside a Scikit-Learn `Pipeline`:
- **Categorical Features:** Processed via `OneHotEncoder(handle_unknown='ignore')` (e.g., `TransactionAmount_bin`).
- **Numerical Features:** Maintained via `"passthrough"` since the source dataset was scaled during the exploratory data phase.

## 📊 Model Evaluation and Performance

Multiple classification models were trained and cross-validated using a stratified 80/20 train-test split to ensure class balance.

### 1. Decision Tree Classifier
- **Test Set Accuracy:** 99.71%
- **Classification Performance:**
```text
              precision    recall  f1-score   support

     Class 0       0.99      1.00      1.00       118
     Class 1       1.00      1.00      1.00       115
     Class 2       1.00      0.99      1.00       116

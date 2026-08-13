# Credit Card Fraud Detection

A machine learning pipeline for detecting fraudulent credit card transactions,
built to handle severe class imbalance and compare multiple classifiers on the
metrics that actually matter for fraud detection.

- Preprocessed transaction data with **feature standardization**, **SMOTE**
  oversampling, and **random undersampling** to address class imbalance
- Trained and evaluated **Logistic Regression**, **Random Forest**, and
  **Decision Tree** classifiers
- Compared models on **Precision, Recall, and F1-Score** (not accuracy —
  misleading on a ~0.35% fraud rate dataset)
- Delivered a clear model comparison with confusion matrices, PR/ROC curves,
  and feature importance

## Project Structure

```
cc_fraud_detection/
├── data/
│   └── creditcard_transactions.csv   # synthetic transaction data (50K rows, ~0.35% fraud)
├── src/
│   └── generate_data.py              # generates the synthetic dataset
├── notebooks/
│   └── Credit_Card_Fraud_Detection.ipynb   # full pipeline: EDA -> resampling -> models -> evaluation
├── outputs/
│   ├── model_comparison.csv          # precision/recall/F1/ROC-AUC per model
│   └── plots/                        # all chart images from the notebook
├── requirements.txt
└── README.md
```

## Setup (VS Code)

1. Open this folder in VS Code (`File > Open Folder...`)
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Install the Jupyter extension in VS Code (if not already installed)
4. Open `notebooks/Credit_Card_Fraud_Detection.ipynb`, select the `.venv`
   kernel, and run all cells

## Regenerating the data

The dataset is synthetic (built to mimic the structure of the well-known
Kaggle "Credit Card Fraud Detection" dataset — `Time`, `Amount`, anonymized
`V1`-`V14` features, and a binary `Class` label). To regenerate it:

```bash
python src/generate_data.py
```

## Pipeline Overview

1. **EDA** — visualize the class imbalance and amount distribution by class
2. **Train/test split** — stratified, so fraud ratio is preserved in both sets
3. **Standardization** — `Time` and `Amount` scaled with `StandardScaler`
4. **Class imbalance handling** — SMOTE oversampling (primary) and random
   undersampling (compared), applied to the training set only
5. **Model training** — Logistic Regression, Random Forest, Decision Tree,
   all trained on the SMOTE-balanced set
6. **Evaluation** — Precision, Recall, F1, ROC-AUC, confusion matrices,
   and Precision-Recall / ROC curves, all measured on the untouched,
   real-distribution test set
7. **Comparison** — bar chart of Precision/Recall/F1 across models, plus
   Random Forest feature importance

## Why Precision/Recall/F1, not Accuracy

With fraud at ~0.35% of transactions, a model that predicts "not fraud" for
every transaction would score over 99% accuracy while catching zero fraud.
Precision, Recall, and F1 are what actually validate whether a model is doing
its job:
- **Precision** — of the transactions flagged as fraud, how many really were?
- **Recall** — of all actual fraud, how much did the model catch?
- **F1-Score** — the balance between the two

## Notes

- Random seed is fixed (`42`) throughout so results are reproducible.
- SMOTE/undersampling are applied **only to the training set** — the test set
  keeps its real, imbalanced distribution so evaluation reflects production
  reality.

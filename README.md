# Credit Card Fraud Detection

A machine learning project that classifies credit card transactions as fraudulent or legitimate, comparing three models: **Support Vector Machine (RBF kernel)**, **Decision Tree**, and **Random Forest**.

Built by **Safwan Zahid** and **Jorge Vasquez**.

## Project Overview

**Problem.** Card fraud is rare compared with normal spending: in this dataset only about 9% of transactions are fraudulent. A model can score over 90% accuracy by predicting "not fraud" every time while catching no fraud at all. The challenge is to catch as much fraud as possible without flagging too many legitimate purchases.

**Goal.** Build and compare classifiers that predict whether a transaction is fraudulent from simple behavioral signals: how far from home it happened, how its price compares with the cardholder's usual spending, and whether it was online or used a chip or PIN.

**What this project does:**

- Explores the data to understand the class imbalance and which features relate most to fraud.
- Handles the imbalance with **SMOTE**, which creates synthetic fraud examples for training only, so the test set still reflects real conditions.
- Trains three different kinds of models: a margin-based **SVM**, a rule-based **Decision Tree**, and an ensemble **Random Forest**.
- Evaluates them with metrics suited to imbalanced data (precision, recall, F1, ROC AUC and precision-recall curves), not just accuracy.
- Lowers the decision threshold to 0.4, because missing a fraud usually costs more than reviewing a false alarm.

**Outcome.** The Random Forest performed best, catching 1,740 of 1,741 fraudulent test transactions with no false alarms. See [Results](#results).

## Pipeline

```mermaid
flowchart TD
    A[("Kaggle dataset<br/>1,000,000 transactions")] --> B["Random sample<br/>100,000 transactions"]
    B --> C["Exploratory analysis<br/>class balance · missing values · correlations"]
    B --> D{"Stratified 80/20 split"}
    D -->|80%| E["Training data<br/>80,000 rows · 8.7% fraud"]
    D -->|20%| F["Test set, held out<br/>20,000 rows · 1,741 fraud"]
    E --> G["StandardScaler<br/>fit on training data only"]
    G -.->|"same scaling applied"| F
    G --> H["SMOTE oversampling<br/>146,076 rows · 50% fraud"]
    H --> I{"80/20 split"}
    I --> J["Model training<br/>116,860 rows"]
    I --> K["Validation<br/>29,216 rows"]
    J --> L["SVM (RBF, calibrated)"]
    J --> M["Decision Tree"]
    J --> N["Random Forest"]
    L & M & N --> O["Predict fraud probability<br/>on the test set"]
    F --> O
    O --> P["Threshold 0.4"]
    P --> Q["Evaluation<br/>classification report · confusion matrix<br/>ROC curve · precision-recall curve"]
```

## Dataset

[Credit Card Fraud dataset on Kaggle](https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud) (`card_transdata.csv`).

Each row is a transaction with these features:

| Feature | Description |
|---|---|
| `distance_from_home` | Distance from home where the transaction happened |
| `distance_from_last_transaction` | Distance from the previous transaction |
| `ratio_to_median_purchase_price` | Purchase price relative to the cardholder's median purchase |
| `repeat_retailer` | Whether the transaction was at a previously used retailer |
| `used_chip` | Whether the card's chip was used |
| `used_pin_number` | Whether a PIN was used |
| `online_order` | Whether it was an online order |
| `fraud` | Target: 1 = fraud, 0 = not fraud |

The dataset is not included in this repository. Download it from Kaggle to run the notebook.

## Approach

1. **Exploration:** class balance, missing values, a feature correlation heatmap, and the features most correlated with fraud.
2. **Preprocessing:** a random sample of 100,000 transactions, a stratified 80/20 train/test split, and standard scaling fitted only on the training data.
3. **Class imbalance:** fraud is the minority class, so **SMOTE** oversampling is applied to the training set only. The test set keeps the real class distribution.
4. **Modeling:** SVM, Decision Tree, and Random Forest are trained on the resampled data, with a validation split for checking overfitting.
5. **Evaluation:** each model is scored on the held-out test set with a decision threshold of 0.4, using accuracy, a classification report (precision, recall, F1), a confusion matrix, an ROC curve with AUC, and a precision-recall curve with average precision.

## Results

Results on the held-out test set (20,000 transactions, 1,741 of them fraud), using a 0.4 decision threshold:

| Model | Test Accuracy | Fraud Precision | Fraud Recall | Fraud F1 | ROC AUC | Missed Frauds | False Alarms |
|---|---|---|---|---|---|---|---|
| SVM (RBF, calibrated) | 99.00% | 90.19% | 99.31% | 94.53% | 0.9997 | 12 | 188 |
| Decision Tree | 99.98% | 99.83% | 99.89% | 99.86% | 0.9993 | 2 | 3 |
| **Random Forest** | **99.995%** | **100.00%** | **99.94%** | **99.97%** | **1.0000** | **1** | **0** |

**Key findings**

- **Random Forest performed best.** It missed only 1 of 1,741 fraudulent transactions and raised no false alarms.
- **The SVM caught almost all fraud** (99.3% recall), but flagged 188 legitimate transactions as fraud. Its lower precision makes it the weakest of the three here.
- **`ratio_to_median_purchase_price` is the strongest predictor** of fraud (about 55% of the Random Forest's feature importance), followed by `distance_from_home` and `online_order`.
- The very high scores reflect this dataset: fraud is defined by clear patterns in a few features, which tree-based models capture almost perfectly. Real-world transaction data is much noisier.

## Running it

### Locally (VS Code or Jupyter)

1. Clone this repository.
2. Download `card_transdata.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud) and put it in a `data/` folder:
   ```
   credit-card-fraud-detection/
     data/card_transdata.csv
     fraud_detection.ipynb
   ```
3. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
4. Open `fraud_detection.ipynb` in VS Code (with the Jupyter extension), select the `.venv` kernel, and click **Run All**. Or run `jupyter notebook fraud_detection.ipynb`.

Training the SVM takes a few minutes.

### On Kaggle

Create a new notebook, add the dataset as input, and upload `fraud_detection.ipynb`. The notebook detects the Kaggle input path automatically.

## Tools

Python, pandas, NumPy, scikit-learn, imbalanced-learn, Matplotlib, Seaborn

# Telco Customer Churn Prediction: Random Forest vs Neural Network (PyTorch)

**Course:** Machine Learning  
**Student:** Naheel Qunaibi  
**Problem Type:** Supervised Binary Classification  

## Project Overview
This project predicts whether a telecom customer will churn (`Churn`: Yes/No) using the Kaggle **Telco Customer Churn** dataset (7,043 customers, 20 features). The classes are imbalanced (~73.5% stay / 26.5% churn), so evaluation focuses on **ROC-AUC, F1-score, Precision, and Recall** rather than Accuracy alone.

## Dataset
- **Source:** [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Cleaning decisions:**
  - Dropped `customerID` (identifier with no predictive value).
  - Converted `TotalCharges` to numeric; the 11 blank entries all had `tenure = 0` (brand-new customers), so they were imputed with `0.0`.
  - Encoded target `Churn`: Yes = 1, No = 0.
- **Preprocessing:** 80/20 stratified train/test split (`random_state=42`), `StandardScaler` for numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`), and `OneHotEncoder` for categorical features, fit inside CV folds via `Pipeline` to avoid data leakage.

## Methods & Hyperparameters Compared
Two machine learning techniques were compared using **Stratified 5-Fold Cross-Validation** (scored by ROC-AUC):

1. **Random Forest**
   - `n_estimators`: [100, 300]
   - `max_depth`: [5, 10, None]
   - `min_samples_leaf`: [1, 5]
   - `class_weight`: [None, 'balanced']
2. **Neural Network (PyTorch MLP)**
   - Hidden layer architectures: `(32,)`, `(64, 32)`, `(128, 64)`
   - Regularization: Dropout (`0.0` vs `0.3`) and L2 weight decay (`0.0` vs `1e-3`)
   - Learning rate: `1e-3` vs `1e-2`
   - Imbalance handling: `BCEWithLogitsLoss` with `pos_weight`

## Final Results (Held-Out Test Set)

| Model | ROC-AUC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| **Random Forest** | **0.8400** | **0.5369** | **0.4893** | **0.5947** | **0.7921** |
| **Neural Network** | 0.8371 | 0.4771 | 0.4580 | 0.4973 | 0.7850 |

- **Best Random Forest configuration:** `n_estimators=100`, `max_depth=10`, `min_samples_leaf=5`, `class_weight=None` (CV ROC-AUC = **0.8480**).
- **Best Neural Network configuration:** `(64, 32)`, Dropout = 0.3, Weight Decay = 1e-3, learning rate = 1e-3 (CV ROC-AUC = **0.8433 ± 0.0119**).

## Key Findings
- **RF overfitting:** Increasing `max_depth` from 5 to `None` pushed training ROC-AUC to ~1.00 while CV AUC stayed near ~0.845, showing that depth must be controlled via cross-validation.
- **NN regularization:** Adding Dropout and L2 weight decay raised CV AUC from 0.8340 (unregularized `(32,)`) to 0.8433 (`(64, 32)`). Validation loss plateaued after ~5 epochs while training loss kept decreasing, indicating mild overfitting.
- **Feature importance (RF):** Month-to-month contracts, short tenure, and `TotalCharges` / `MonthlyCharges` (fiber-optic internet, electronic check payment) are the strongest predictors of churn.
- **Model trade-off:** Random Forest achieved higher ROC-AUC (0.8400 vs 0.8371), F1, Precision, and Recall, while also providing native feature importance; the Neural Network required scaling, dropout, and weight decay tuning and remained harder to interpret.

## Repository Structure
```text
├── telco-customer-churn-prediction.ipynb   # Main notebook with full results and plots
├── README.md
└── requirements.txt

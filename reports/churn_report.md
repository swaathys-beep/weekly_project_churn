# Customer Churn Prediction — Final Report

## 1. Project Overview
Developed a machine learning pipeline to predict customer churn using the Telco Customer Churn dataset. The goal is to identify customers who may discontinue their services and help businesses take proactive retention measures.

## 2. Data & Preprocessing
- Dataset: Telco Customer Churn
- Total records: 7,043
- Features: 23 input features
- Preprocessing: Missing value imputation, standard scaling for numerical features, and one-hot encoding for categorical features.
- Data split: Training and held-out testing datasets.

## 3. Final Model
**Random Forest Classifier**

The model was trained using a preprocessing pipeline with 200 trees and balanced class weights to improve churn detection.

## 4. Model Evaluation

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8217 |
| Churn F1-score | 0.5860 |
| Accuracy | 76.4% |
| Churn Recall | 62.8% |

**Confusion Matrix:**

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 842 | 193 |
| Actual Yes | 139 | 235 |

The model correctly identified 235 churn customers out of 374 actual churn customers in the test set.

## 5. Prediction Pipeline
- Saved trained pipeline using Joblib (`models/final_churn_model.joblib`).
- Developed `predict_new.py` to read customer data from a CSV.
- Generated churn probabilities, predictions, and labels.
- Successfully tested predictions on 10 sample customers and exported `predictions.csv`.

## 6. Conclusion
The Random Forest model achieved an ROC-AUC of 0.8217, showing good ability to distinguish customers likely to churn from those likely to stay. This pipeline can support customer retention efforts, although further threshold tuning and improvements in churn recall may help reduce missed churners.

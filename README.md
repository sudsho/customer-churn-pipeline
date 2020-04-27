# customer-churn-pipeline

End-to-end ML pipeline for predicting telco customer churn.

## Problem

Telcos want to know which subscribers are likely to leave so retention offers can be
targeted before the customer is gone. Public benchmark dataset is the IBM Telco
Customer Churn dataset (Kaggle: blastchar/telco-customer-churn) which has ~7k labelled
customers with demographics, plan info, and churn flag.

## Pipeline

```
       +---------------+      +-----------------+      +-----------------+
csv -> | data + clean  | ---> | preprocessor    | ---> | XGBClassifier   |
       | (src/data,    |      | (scaler + ohe)  |      | (GridSearchCV)  |
       |  preprocess)  |      +-----------------+      +-----------------+
       +---------------+                                       |
                                                               v
                                                       models/*.pkl
                                                               |
                                                               v
                                                  +---------------------+
                                                  | FastAPI app         |
                                                  |  POST /predict      |
                                                  |  GET  /health       |
                                                  |  GET  /metrics      |
                                                  +---------------------+
                                                               |
                                              uvicorn / docker / docker-compose
```

1. ingest CSV
2. clean (TotalCharges has empty strings, fill with median)
3. encode (StandardScaler for numerics, OneHotEncoder for categoricals)
4. train XGBoost (with optional GridSearchCV)
5. evaluate (accuracy / precision / recall / f1 / roc auc)
6. persist artifacts (`models/churn_xgb.pkl`, `models/preprocessor.pkl`, `artifacts/metrics.json`)
7. serve via FastAPI: `POST /predict`, `GET /health`, `GET /metrics`

## Quickstart

```
pip install -r requirements.txt
make train      # writes models/*.pkl and artifacts/metrics.json
make serve      # starts uvicorn at :8000
```

Then:
```
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d @sample_request.json
```

## Tests

```
make test
```

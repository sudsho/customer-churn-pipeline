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

## Local Docker

```
make docker-build       # build the image
docker-compose up       # bring up the api with mounted models/ volume
```

The compose file mounts `./models` and `./artifacts` read-only, so train locally
once with `make train` before bringing up the api.

## Production deploy notes

- the FastAPI app is stateless. for staging, an EC2 t3.small with the docker
  image behind nginx is enough for low traffic.
- model artifacts live in S3 (`s3://my-bucket/customer-churn/<version>/`). on
  startup the container pulls the latest version (configurable via
  `MODEL_VERSION` env var) before starting uvicorn.
- `GET /health` is wired to the load balancer health check.
- scrape `GET /metrics` from a cron job and persist to a metrics store
  (Cloudwatch / Datadog) for tracking model drift.
- to retrain, run `make train-grid` which uses `configs/grid.yaml` and writes a
  new `models/churn_xgb_grid.pkl`.

## Layout

```
src/
  data.py           csv loader + required-col check
  preprocess.py     clean + ColumnTransformer (scaler + one-hot)
  model.py          xgboost factory
  train.py          fit, evaluate, persist
  predict.py        ChurnPredictor class + batch CLI
  evaluate.py       compute_metrics
  logging_config.py shared logger setup
  api/
    main.py         FastAPI app: /predict /health /metrics
    schemas.py      pydantic request/response models
    deps.py         lazy-loaded predictor
configs/
  default.yaml
  grid.yaml
tests/
  test_data.py
  test_preprocess.py
  test_model.py
  test_evaluate.py
  test_predict.py
  test_api.py
notebooks/
  eda.ipynb
```

## Dataset

IBM Telco Customer Churn (`data/Telco-Customer-Churn.csv`).
Source: IBM Sample Data Sets, popularised on Kaggle as
`blastchar/telco-customer-churn`. ~7k rows, 21 columns, binary `Churn` target.

## License

MIT.

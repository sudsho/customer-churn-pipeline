"""Train script: load data, preprocess, fit model, persist artifacts."""

import argparse
import json
import logging
import os

import joblib
import yaml
from sklearn.model_selection import GridSearchCV, train_test_split

from src.data import load_csv
from src.evaluate import compute_metrics
from src.model import build_model
from src.preprocess import build_preprocessor, clean, split_xy

log = logging.getLogger(__name__)


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def train(cfg):
    df = load_csv(cfg["data"]["path"])
    df = clean(df)
    X, y = split_xy(df, target=cfg["data"]["target"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        stratify=y,
    )

    pre = build_preprocessor()
    Xt_train = pre.fit_transform(X_train)
    Xt_test = pre.transform(X_test)

    if "grid" in cfg:
        base = build_model(cfg["model"].get("base_params", {}))
        grid = cfg["grid"]
        cv = cfg.get("cv", {}).get("folds", 3)
        scoring = cfg.get("cv", {}).get("scoring", "roc_auc")
        gs = GridSearchCV(base, grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=1)
        gs.fit(Xt_train, y_train)
        log.info("best params: %s", gs.best_params_)
        log.info("best cv score: %.4f", gs.best_score_)
        model = gs.best_estimator_
    else:
        model = build_model(cfg["model"]["params"])
        model.fit(Xt_train, y_train)

    y_pred = model.predict(Xt_test)
    y_proba = model.predict_proba(Xt_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_proba)
    log.info("test metrics: %s", metrics)

    os.makedirs(os.path.dirname(cfg["artifacts"]["model_path"]), exist_ok=True)
    joblib.dump(model, cfg["artifacts"]["model_path"])
    joblib.dump(pre, cfg["artifacts"]["preprocessor_path"])

    metrics_path = cfg["artifacts"].get("metrics_path")
    if metrics_path:
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

    return metrics


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    metrics = train(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

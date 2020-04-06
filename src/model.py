"""Model factory."""

from xgboost import XGBClassifier


def build_model(params=None):
    """Return an XGBClassifier with sensible defaults overridden by `params`."""
    defaults = dict(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )
    if params:
        defaults.update(params)
    return XGBClassifier(**defaults)

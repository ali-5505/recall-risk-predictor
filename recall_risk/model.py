"""Machine learning: predict which vehicle/components get a recall in the next 6 months."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from . import config
from .detect import spike_alerts
from .features import FEATURES


def add_alert_feature(panel, min_count, ratio):
    alert = spike_alerts(panel, min_count, ratio).astype("int8")
    g = alert.groupby(panel["key_id"])
    # Any spike in the last 3 months (this month included)
    panel["alert3"] = pd.concat([alert, g.shift(1).fillna(0), g.shift(2).fillna(0)], axis=1).max(axis=1).astype("int8")
    return panel


def split(panel, data_end):
    """Train on older months, test on newer months. Rows right after a recall are dropped (news noise)."""
    usable = panel[(panel["s12"] >= 1) & ~panel["recent_recall"]]
    # The last 6 months can't be labeled yet: we don't know the future
    usable = usable[usable["month"] <= data_end - config.HORIZON_MONTHS]
    tr_s, tr_e = config.month_index(*config.TRAIN_START), config.month_index(*config.TRAIN_END)
    te_s = config.month_index(*config.TEST_MODEL_START)
    train = usable[(usable["month"] >= tr_s) & (usable["month"] <= tr_e)]
    test = usable[usable["month"] >= te_s]
    return train, test


def train_model(train):
    rng = np.random.default_rng(config.RANDOM_STATE)
    # Keep every positive, sample the negatives so training stays fast on a laptop
    keep = (train["label"] == 1) | (rng.random(len(train)) < config.NEGATIVE_SAMPLE_RATE)
    t = train[keep]
    cat_idx = [FEATURES.index("system_code")]
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
        categorical_features=cat_idx, random_state=config.RANDOM_STATE,
    )
    model.fit(t[FEATURES].to_numpy(dtype="float32"), t["label"].to_numpy())
    return model


def precision_at_k(df, score_col, k):
    # Each month, look at the k highest-risk vehicles: what share actually got recalled?
    top = df.sort_values(score_col, ascending=False).groupby("month").head(k)
    return float(top["label"].mean()) if len(top) else 0.0


def evaluate(model, test):
    X = test[FEATURES].to_numpy(dtype="float32")
    y = test["label"].to_numpy()
    scored = test[["key_id", "month", "label", "s6"]].copy()
    scored["score"] = model.predict_proba(X)[:, 1]
    # Baseline: just rank by complaints in the last 6 months
    scored["baseline"] = scored["s6"]

    out = {
        "test_rows": int(len(test)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, scored["score"])),
        "pr_auc": float(average_precision_score(y, scored["score"])),
        "baseline_roc_auc": float(roc_auc_score(y, scored["baseline"])),
        "baseline_pr_auc": float(average_precision_score(y, scored["baseline"])),
        "precision_at_k": precision_at_k(scored, "score", config.TOP_K),
        "baseline_precision_at_k": precision_at_k(scored, "baseline", config.TOP_K),
    }
    out["lift_at_k"] = out["precision_at_k"] / out["positive_rate"] if out["positive_rate"] else 0.0
    curves = {
        "model": precision_recall_curve(y, scored["score"]),
        "baseline": precision_recall_curve(y, scored["baseline"]),
    }
    return out, curves


def importance(model, test, n=20000):
    sample = test.sample(min(n, len(test)), random_state=config.RANDOM_STATE)
    if sample["label"].nunique() < 2:
        return pd.Series(0.0, index=FEATURES)
    r = permutation_importance(
        model, sample[FEATURES].to_numpy(dtype="float32"), sample["label"].to_numpy(),
        scoring="average_precision", n_repeats=3, random_state=config.RANDOM_STATE,
    )
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)


def watchlist(model, panel, key_index, data_end, n=20):
    # Current risk ranking: the latest month of data, excluding vehicles just recalled
    now = panel[(panel["month"] == data_end) & ~panel["recent_recall"] & (panel["s12"] >= 1)].copy()
    if now.empty:
        return now
    now["risk"] = model.predict_proba(now[FEATURES].to_numpy(dtype="float32"))[:, 1]
    cols = ["make", "model", "year", "system", "s6", "s12", "risk"]
    return now.sort_values("risk", ascending=False).head(n)[cols]

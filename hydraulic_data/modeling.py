"""Prespecified development-only experiments for pump-leakage diagnosis."""
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import BASE_FEATURES, DEVELOPMENT_IDS, FEATURE_SETS

FROZEN_SEED = 42
# Inclusive training end, validation start and validation end in published row order.
FOLDS = {"A": (518, 733, 1464), "B": (1250, 1465, 1767)}
METRICS = ["macro_f1", "missed_severe_rate", "false_alarm_rate"]
KEYS = ["fold", "model", "feature_set"]


def estimator(model):
    if model == "majority":
        return DummyClassifier(strategy="most_frequent")
    if model == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="lbfgs", max_iter=2000))
    if model == "forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                      bootstrap=True, class_weight=None, random_state=FROZEN_SEED, n_jobs=1)
    raise ValueError(f"Unknown model: {model}")


def predict_blocks(features, target, regimes):
    if not all(obj.index.equals(DEVELOPMENT_IDS) for obj in (features, target, regimes)):
        raise ValueError("Expected aligned, development-only inputs")
    if (features.columns.tolist() != FEATURE_SETS["temporal"]
            or not np.isfinite(features.to_numpy()).all() or not target.isin([0, 1, 2]).all()):
        raise ValueError("Invalid baseline feature schema, values or labels")
    configurations = [("majority", "reference")] + [
        (model, feature_set) for model in ("logistic", "forest") for feature_set in FEATURE_SETS
    ]
    blocks = []
    for fold, (train_end, start, end) in FOLDS.items():
        training = slice(1, train_end)
        validation = slice(start, end)
        for model, feature_set in configurations:
            columns = FEATURE_SETS.get(feature_set, BASE_FEATURES)
            fitted = estimator(model)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                fitted.fit(features.loc[training, columns], target.loc[training])
            predicted = fitted.predict(features.loc[validation, columns])
            blocks.append(pd.DataFrame({
                "fold": fold, "cycle_id": target.loc[validation].index, "regime_id": regimes.loc[validation],
                "model": model, "feature_set": feature_set, "y_true": target.loc[validation], "y_pred": predicted,
            }))
    return pd.concat(blocks, ignore_index=True)


def diagnostic_metrics(rows):
    actual, predicted = rows["y_true"], rows["y_pred"]
    if not actual.isin([0, 1, 2]).all() or not predicted.isin([0, 1, 2]).all():
        raise ValueError("Unexpected leakage class")
    cm = confusion_matrix(actual, predicted, labels=[0, 1, 2])
    counts = cm.sum(axis=1)
    recall = np.divide(cm.diagonal(), counts, out=np.full(3, np.nan), where=counts > 0)
    misses, alarms = cm[2, :2].sum(), cm[0, 1:].sum()
    return {
        "macro_f1": f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0),
        "missed_severe": misses, "missed_severe_rate": misses / counts[2] if counts[2] else np.nan,
        "false_alarms": alarms, "false_alarm_rate": alarms / counts[0] if counts[0] else np.nan,
        **{f"n_{i}": n for i, n in enumerate(counts)},
        **{f"recall_{i}": value for i, value in enumerate(recall)},
        **{f"cm_{i}{j}": cm[i, j] for i in range(3) for j in range(3)},
    }


def summarize(predictions):
    return pd.DataFrame([
        dict(zip(KEYS, key), **diagnostic_metrics(rows))
        for key, rows in predictions.groupby(KEYS, sort=False)
    ])


def rank_candidates(metrics):
    trained = metrics.loc[metrics.model.ne("majority")].copy()
    trained["loss"] = np.maximum.reduce([1 - trained.macro_f1, trained.missed_severe_rate,
                                          trained.false_alarm_rate])
    ranked = trained.groupby(["model", "feature_set"], as_index=False).agg(
        worst_loss=("loss", "max"), worst_miss=("missed_severe_rate", "max"),
        worst_alarm=("false_alarm_rate", "max"), mean_f1=("macro_f1", "mean"))
    ranked["features"] = ranked.feature_set.map({k: len(v) for k, v in FEATURE_SETS.items()})
    ranked["model_order"] = ranked.model.map({"logistic": 0, "forest": 1})
    return ranked.sort_values(["worst_loss", "worst_miss", "worst_alarm", "mean_f1", "features", "model_order"],
                              ascending=[True, True, True, False, True, True]).drop(columns="model_order")


def temporal_differences(metrics):
    indexed = metrics.set_index(KEYS)
    return indexed.xs("temporal", level="feature_set")[METRICS] - indexed.xs("statistical", level="feature_set")[METRICS]


def regime_sensitivity(predictions):
    differences = []
    for fold, block in predictions.groupby("fold"):
        for omitted in block.regime_id.unique():
            remaining = block.loc[block.regime_id.ne(omitted) & block.model.ne("majority")]
            delta = temporal_differences(summarize(remaining)).reset_index()
            differences.append(delta.assign(omitted_regime=omitted))
    return pd.concat(differences, ignore_index=True)

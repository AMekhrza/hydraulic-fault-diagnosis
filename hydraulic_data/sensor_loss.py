"""Paired single-sensor interventions on the frozen development blocks."""
from itertools import product

import numpy as np
import pandas as pd

from .features import CONTROL_PARENTS, DEVELOPMENT_IDS, FROZEN_FEATURES, PHYSICAL
from .modeling import FOLDS, FROZEN_SEED, estimator

SENSORS = tuple(c.name for c in PHYSICAL)
SEEDS = (FROZEN_SEED, 0, 1, 7, 19, 73, 101, 202)
SCENARIOS = {"loss": (FROZEN_SEED,), "removal": SEEDS}
GROUP_COUNTS = {"A": 16, "B": 5}
KEYS = ["scenario", "sensor", "fold", "seed"]
ROW_FIELDS = ["cycle_id", "regime_id", "y_true"]
PAIR_COLUMNS = [*KEYS, *ROW_FIELDS, "y_full", "y_variant"]
METRICS = ("macro_f1", "weak_recall", "severe_to_healthy_rate", "severe_to_weak_rate",
           "severe_error_rate", "false_alarm_rate")
MARGIN = 0.02
ADJUSTED_ALPHA = 0.05 / len(SENSORS)


def sensor_columns():
    """Include every shared feature, in the order used by the fitted forest."""
    columns = {s: [c for c in FROZEN_FEATURES if s in CONTROL_PARENTS[c]] for s in SENSORS}
    if (len(columns) != 14 or len(set(FROZEN_FEATURES)) != 33
            or any(not CONTROL_PARENTS[c] or not set(CONTROL_PARENTS[c]) <= set(SENSORS)
                   for c in FROZEN_FEATURES)):
        raise ValueError("Invalid frozen sensor dependencies")
    for sensor, names in columns.items():
        expected = {"PS2": 7, "FS1": 7, "EPS1": 5}.get(sensor, 1 if sensor.startswith("TS") else 2)
        if len(names) != expected:
            raise ValueError(f"Unexpected number of dependent features for {sensor}")
    return columns


def paired_predictions(features, metadata, reference):
    """Verify both complete forests before making any single-channel intervention."""
    if (not features.index.equals(DEVELOPMENT_IDS) or not metadata.index.equals(DEVELOPMENT_IDS)
            or tuple(features.columns) != FROZEN_FEATURES or not np.isfinite(features.to_numpy()).all()
            or not metadata.y_true.isin([0, 1, 2]).all() or metadata.regime_id.isna().any()):
        raise ValueError("Expected finite, ordered, development-only inputs")
    disabled = sensor_columns()
    primary = {}
    for fold, (end, first, last) in FOLDS.items():
        if first - end - 1 != 214 or last > DEVELOPMENT_IDS[-1]:
            raise ValueError("Unexpected validation boundaries")
        validation = metadata.loc[first:last]
        saved = reference.loc[reference.fold.eq(fold)]
        pd.testing.assert_frame_equal(validation, saved[["y_true", "regime_id"]])
        if validation.regime_id.nunique() != GROUP_COUNTS[fold]:
            raise ValueError("Unexpected validation regime coverage")
        model = estimator("forest").fit(features.loc[:end], metadata.y_true.loc[:end])
        np.testing.assert_array_equal(model.predict(features.loc[first:last]), saved.combined)
        primary[fold] = model
    print(f"Reproduced all {len(reference)} frozen predictions before intervention.", flush=True)

    pairs = []
    for fold, (end, first, last) in FOLDS.items():
        train, valid = features.loc[:end], features.loc[first:last]
        target = metadata.y_true.loc[:end]
        rows = metadata.loc[first:last].reset_index().assign(fold=fold)
        medians = train.median()
        primary_full = reference.loc[first:last, "combined"].to_numpy()
        for sensor, columns in disabled.items():
            masked = valid.copy()
            masked.loc[:, columns] = medians.loc[columns].to_numpy()
            prediction = primary[fold].predict(masked)
            pairs.append(rows.assign(scenario="loss", sensor=sensor, seed=FROZEN_SEED,
                                     y_full=primary_full, y_variant=prediction))

        for seed in SEEDS:
            full = primary_full
            if seed != FROZEN_SEED:
                model = estimator("forest").set_params(random_state=seed)
                full = model.fit(train, target).predict(valid)
            for sensor, columns in disabled.items():
                reduced = estimator("forest").set_params(random_state=seed)
                reduced.fit(train.drop(columns=columns), target)
                prediction = reduced.predict(valid.drop(columns=columns))
                pairs.append(rows.assign(scenario="removal", sensor=sensor, seed=seed,
                                         y_full=full, y_variant=prediction))
            print(f"Completed block {fold}, seed {seed}, {len(disabled)} removals.", flush=True)
    return pd.concat(pairs, ignore_index=True)[PAIR_COLUMNS]


def validate_pairs(pairs, reference):
    """Check all paired IDs, labels and full-model predictions, including saved-only replay."""
    if (list(pairs) != PAIR_COLUMNS or pairs.isna().any().any()
            or not all(pd.api.types.is_integer_dtype(pairs[c])
                       for c in ("seed", "cycle_id", "y_true", "y_full", "y_variant"))
            or not pairs[["y_true", "y_full", "y_variant"]].isin([0, 1, 2]).all().all()):
        raise ValueError("Invalid paired prediction schema or class")
    expected = {(scenario, sensor, fold, seed) for scenario, seeds in SCENARIOS.items()
                for sensor, fold, seed in product(SENSORS, FOLDS, seeds)}
    grouped = pairs.groupby(KEYS, sort=False)
    if set(grouped.groups) != expected:
        raise ValueError("Incomplete or unexpected sensor comparisons")
    blocks = {fold: rows.reset_index() for fold, rows in reference.groupby("fold")}
    for (_, _, fold, seed), rows in grouped:
        saved = blocks[fold]
        if not rows[ROW_FIELDS].reset_index(drop=True).equals(saved[ROW_FIELDS]):
            raise ValueError("Unpaired validation cycles, regimes or labels")
        if seed == FROZEN_SEED and not np.array_equal(rows.y_full, saved.combined):
            raise ValueError("Full seed-42 predictions differ from the frozen reference")
    if pairs.groupby(["fold", "seed", "cycle_id"]).y_full.nunique().max() != 1:
        raise ValueError("Inconsistent full-model predictions within a seed")


def rates(cm):
    """Score one or many 3-by-3 confusion matrices, with true classes on rows."""
    support = cm.sum(axis=-1)
    with np.errstate(invalid="ignore"):
        f1 = 2 * np.diagonal(cm, axis1=-2, axis2=-1) / (support + cm.sum(axis=-2))
        macro = np.where((support > 0).all(axis=-1), f1.mean(axis=-1), np.nan)
        weak = cm[..., 1, 1] / support[..., 1]
        missed = cm[..., 2, 0] / support[..., 2]
        understated = cm[..., 2, 1] / support[..., 2]
        severe_errors = cm[..., 2, :2].sum(axis=-1) / support[..., 2]
        alarms = cm[..., 0, 1:].sum(axis=-1) / support[..., 0]
    return np.stack((macro, weak, missed, understated, severe_errors, alarms), axis=-1)


def regime_matrices(rows):
    """Return one pair of confusion matrices per regime, in first-appearance order."""
    codes, regimes = pd.factorize(rows.regime_id, sort=False)
    matrices = np.zeros((len(regimes), 2, 3, 3), dtype=np.int64)
    for arm, column in enumerate(("y_full", "y_variant")):
        np.add.at(matrices[:, arm], (codes, rows.y_true.to_numpy(), rows[column].to_numpy()), 1)
    return regimes, matrices


def metric_row(key, regime, matrices):
    full, variant = rates(matrices)
    row = dict(key, regime_id=regime)
    row.update({f"n_{i}": count for i, count in enumerate(matrices[0].sum(axis=1))})
    for arm, cm in zip(("full", "variant"), matrices):
        row.update({f"{arm}_cm_{i}{j}": cm[i, j] for i, j in np.ndindex(3, 3)})
        row[f"{arm}_severe_errors"] = cm[2, :2].sum()
        row[f"{arm}_false_alarms"] = cm[0, 1:].sum()
    for name, a, b in zip(METRICS, full, variant):
        row.update({f"full_{name}": a, f"variant_{name}": b, f"delta_{name}": b - a})
    return row


def bootstrap_weights(fold):
    """Each row counts how often each complete regime enters one paired resample."""
    n = GROUP_COUNTS[fold]
    if fold == "A":
        draws = np.random.default_rng(42).integers(n, size=(10_000, n))
    else:
        draws = np.array(list(product(range(n), repeat=n)))
    weights = np.zeros((len(draws), n), dtype=np.int64)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return weights


def paired_changes(matrices):
    scores = rates(matrices)
    return scores[..., 1, :] - scores[..., 0, :]


def uncertainty_rows(key, primary, weights, seed_deltas):
    # Pool counts before scoring. A repeated regime contributes all its cycles again.
    bootstrap = paired_changes(np.tensordot(weights, primary, axes=1))
    omitted = paired_changes(primary.sum(axis=0) - primary)
    for i, name in enumerate(METRICS):
        valid = bootstrap[:, i][np.isfinite(bootstrap[:, i])]
        lo, hi = np.quantile(valid, [0.025, 0.975], method="inverted_cdf")
        row = dict(key, seed=FROZEN_SEED, metric=name, delta=seed_deltas[FROZEN_SEED][i],
                   ci_low=lo, ci_high=hi, valid_draws=len(valid), total_draws=len(weights),
                   loo_min=np.nanmin(omitted[:, i]), loo_max=np.nanmax(omitted[:, i]))
        if name == "macro_f1":
            lower = np.quantile(valid, ADJUSTED_ALPHA, method="inverted_cdf")
            row.update(adjusted_lower=lower, lower_above_margin=lower > -MARGIN)
        if key["scenario"] == "removal":
            values = np.array([seed_deltas[seed][i] for seed in SEEDS])
            row.update(seed_min=values.min(), seed_median=np.median(values), seed_max=values.max(),
                       sign_change=values.min() < 0 < values.max())
            if name == "macro_f1":
                row["seed_margin_crossing"] = values.min() <= -MARGIN < values.max()
        yield row


def summarize_pairs(pairs, reference):
    validate_pairs(pairs, reference)
    weights = {fold: bootstrap_weights(fold) for fold in FOLDS}
    metrics, uncertainty = [], []
    for (scenario, sensor, fold), runs in pairs.groupby(["scenario", "sensor", "fold"], sort=False):
        key = dict(scenario=scenario, sensor=sensor, fold=fold)
        seed_deltas = {}
        for seed, rows in runs.groupby("seed", sort=False):
            regimes, matrices = regime_matrices(rows)
            if len(regimes) != GROUP_COUNTS[fold]:
                raise ValueError("Unexpected number of validation regimes")
            if seed == FROZEN_SEED:
                primary = matrices
            total = matrices.sum(axis=0)
            seed_deltas[seed] = paired_changes(total)
            run = dict(key, seed=seed)
            metrics.append(metric_row(run, "all", total))
            metrics.extend(metric_row(run, regime, cm) for regime, cm in zip(regimes, matrices))
        uncertainty.extend(uncertainty_rows(key, primary, weights[fold], seed_deltas))
    return pd.DataFrame(metrics), pd.DataFrame(uncertainty)

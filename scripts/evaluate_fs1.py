"""Reproduce the development-only transfer and FS1 substitution experiment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hydraulic_data.dataset import load_channel
from hydraulic_data.metadata import RAW_DIR, RESULTS_DIR
from hydraulic_data.features import (
    DEVELOPMENT_IDS, FEATURE_SENSOR, FEATURE_SETS, PHYSICAL, development_data,
)
from hydraulic_data.modeling import FOLDS, diagnostic_metrics, estimator

# Inclusive published cycle IDs. Each diagnostic pair changes precharge from 130 to 90 bar.
WINDOWS = {
    "same_3": ((211, 333), (610, 732)),
    "same_20": ((943, 1065), (1342, 1464)),
    "cross_3_to_20": ((211, 333), (1342, 1464)),
}
WINDOWS.update({fold: ((1, end), (start, last)) for fold, (end, start, last) in FOLDS.items()})
VARIANTS = ("mean", "q75")
DIAGNOSTICS = ["macro_f1", "recall_1", "missed_severe", "cm_21", "cm_20", "false_alarms"]
Q75_FEATURE_SENSOR = {("FS1_q75" if name == "FS1_mean" else name): sensor
                      for name, sensor in FEATURE_SENSOR.items()}


def describe_shift(features, q75, target, regimes):
    physical = features[["FS1_mean", "TS3_mean", "PS2_mean", "EPS1_mean"]].assign(FS1_q75=q75)
    for fold, (end, start, last) in FOLDS.items():
        train, valid = physical.loc[:end], physical.loc[start:last]
        print(fold, pd.concat([train.median(), valid.median()], axis=1,
                              keys=["training_median", "validation_median"]).round(4).to_string())
        print("FS1 flow by leakage class (L/min):")
        for rows in (train, valid):
            print(rows.groupby(target)[["FS1_mean", "FS1_q75"]].median().round(4).to_string())
        low, high = train.TS3_mean.quantile([0.05, 0.95])
        print("TS3 outside central training 90%:", (~valid.TS3_mean.between(low, high)).sum(), "/", len(valid))
    strata = physical.groupby([regimes, target])
    counts = strata.size().unstack()
    supported = counts.fillna(0).min(axis=1).ge(10)
    for feature in ["FS1_mean", "FS1_q75"]:
        medians = strata[feature].median().unstack().loc[supported]
        ordered = medians[0].gt(medians[1]) & medians[1].gt(medians[2])
        print(feature, "healthy > weak > severe:", ordered.sum(), "/", len(medians))


def verify_windows(target, regimes):
    cooler = {"same_3": (3, 3), "same_20": (20, 20), "cross_3_to_20": (3, 20)}
    for name, (training, validation) in WINDOWS.items():
        if validation[0] - training[1] - 1 < 214 or validation[1] > DEVELOPMENT_IDS[-1]:
            raise ValueError(f"Invalid separation or scope in {name}")
        if name in FOLDS:
            continue
        for bounds, setting, pressure in zip((training, validation), cooler[name], (130, 90)):
            ids = target.loc[slice(*bounds)].index
            counts = pd.crosstab(regimes.loc[ids], target.loc[ids])
            expected = {f"{setting}/{valve}/{pressure}": ([10] * 3 if valve != 100 else [11] * 3)
                        for valve in (73, 80, 90, 100)}
            if counts.columns.tolist() != [0, 1, 2] or counts.T.to_dict("list") != expected:
                raise ValueError(f"Unexpected regime or class coverage in {name}, {bounds}")
            # Run boundaries use the condition triplet plus the leakage label.
            for left, right in ((bounds[0] - 1, bounds[0]), (bounds[1], bounds[1] + 1)):
                if regimes[left] == regimes[right] and target[left] == target[right]:
                    raise ValueError(f"Window cuts a condition series at {right}")


def paired_predictions():
    features, target, regimes = development_data()
    verify_windows(target, regimes)
    if features.columns.tolist() != FEATURE_SETS["temporal"]:
        raise ValueError("Unexpected baseline features or feature order")
    channel = next(c for c in PHYSICAL if c.name == "FS1")
    fs1 = load_channel(RAW_DIR, channel, DEVELOPMENT_IDS)
    modified = features.rename(columns={"FS1_mean": "FS1_q75"}).copy()
    modified["FS1_q75"] = np.quantile(fs1, 0.75, axis=1, method="linear")
    if modified.columns.tolist() != list(Q75_FEATURE_SENSOR):
        raise ValueError("Unexpected feature substitution")
    describe_shift(features, modified["FS1_q75"], target, regimes)
    saved = pd.read_csv(RESULTS_DIR / "model_development/baseline_predictions.csv")
    saved = saved.loc[(saved.model == "forest") & (saved.feature_set == "temporal")]
    fits = {}
    blocks = []
    for name, (training, validation) in WINDOWS.items():
        train = slice(*training)
        ids = target.loc[slice(*validation)].index
        rows = pd.DataFrame({"regime_id": regimes.loc[ids], "y_true": target.loc[ids]})
        for variant, frame in zip(VARIANTS, (features, modified)):
            if name in FOLDS and variant == "mean":
                ref = saved.loc[saved.fold.eq(name)].set_index("cycle_id")
                if not rows.equals(ref[["regime_id", "y_true"]]):
                    raise ValueError(f"Baseline reference rows disagree in {name}")
                rows[variant] = ref.y_pred
            else:
                key = (training, variant)
                if key not in fits:
                    fits[key] = estimator("forest").fit(frame.loc[train], target.loc[train])
                rows[variant] = fits[key].predict(frame.loc[ids])
        blocks.append(rows.assign(comparison=name).reset_index())
    return pd.concat(blocks, ignore_index=True)


def scores(rows, variant):
    return pd.Series(diagnostic_metrics(rows.rename(columns={variant: "y_pred"})))


def differences(rows, first, second):
    """Signed score changes. Predictions must correspond to the same cycles."""
    return (scores(rows, second) - scores(rows, first))[DIAGNOSTICS]


def sensitivity(rows, first, second):
    valve = rows.regime_id.str.split("/").str[1]
    return pd.DataFrame({v: differences(rows.loc[valve.ne(v)], first, second)
                         for v in sorted(valve.unique())}).T


def evaluate(paired):
    blocks = {name: rows for name, rows in paired.groupby("comparison", sort=False)}
    metrics = pd.DataFrame({(name, variant): scores(rows, variant)
                            for name, rows in blocks.items() for variant in VARIANTS}).T
    print(metrics[DIAGNOSTICS + ["n_0", "n_1", "n_2"]].round(5).to_string())
    print("Confusion counts (true class by predicted class):")
    print(metrics[[f"cm_{i}{j}" for i in range(3) for j in range(3)]].astype(int).to_string())
    print("Q75 minus mean; omit one valve setting (counts refer to retained cycles):")
    print(pd.concat({k: sensitivity(rows, "mean", "q75") for k, rows in blocks.items()
                     if k not in FOLDS}).round(5).to_string())
    print("Matched minus cross-cooler training on identical 20% validation cycles:")
    cross = blocks["cross_3_to_20"].set_index("cycle_id")
    matched = blocks["same_20"].set_index("cycle_id")
    if not matched[["regime_id", "y_true"]].equals(cross[["regime_id", "y_true"]]):
        raise ValueError("Unpaired control predictions")
    for variant in VARIANTS:
        rows = matched.assign(cross=cross[variant])
        print(variant, differences(rows, "cross", variant).round(5).to_dict())
        print(sensitivity(rows, "cross", variant).round(5).to_string())
    delta = metrics.xs("q75", level=1) - metrics.xs("mean", level=1)
    original = delta.loc[list(FOLDS)]
    advance = (original.missed_severe.lt(0).any()
               and original[["missed_severe", "cm_20", "false_alarms"]].le(0).all().all()
               and original[["recall_1", "macro_f1"]].ge(0).all().all())
    print("Advance FS1_q75 under the frozen rule:", advance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    if output.exists() or not output.parent.is_dir():
        parser.error(f"Choose a new file in an existing directory: {output}")
    paired = paired_predictions()
    evaluate(paired)
    paired.to_csv(output, mode="x", index=False, lineterminator="\n")

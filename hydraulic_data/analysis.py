import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import load_channel, pump_target
from .metadata import CHANNELS, FAULT_COLUMNS, N_CYCLES, PROFILE_LEVELS, TARGET
from .splits import series_ids

LAGS = (1, 5, 10, 20)
COLORS = ("#255c99", "#c06917", "#923654")
CONDITION_LABELS = {
    "cooler_condition": "Заданный режим охладителя, %",
    "valve_condition": "Состояние клапана, %",
    "accumulator_pressure": "Давление предварительной зарядки гидроаккумулятора, бар",
    "stability_flag": "Флаг стабильности",
}


def summarize_sensors(raw_dir: Path, profile: pd.DataFrame) -> tuple:
    """Read and summarize only the cycles passed in from the development selection."""
    if len(profile) >= N_CYCLES:
        raise ValueError("Signal analysis requires a separate development subset")
    labels = pump_target(profile).to_numpy()
    cycles = pd.DataFrame(index=profile.index)
    quality = []
    envelopes = {}
    cycle_hashes = [hashlib.sha256() for _ in profile.index]
    for channel in CHANNELS:
        matrix = load_channel(raw_dir, channel, profile.index)
        means = matrix.mean(axis=1)
        deviations = matrix.std(axis=1, ddof=0)
        hashes = [hashlib.sha256(row.tobytes()).digest() for row in matrix]
        for cycle_hash, digest in zip(cycle_hashes, hashes, strict=True):
            cycle_hash.update(digest)
        cycles[f"{channel.name}_mean"] = means
        cycles[f"{channel.name}_std"] = deviations
        quality.append({
            "channel": channel.name, "unit": channel.unit, "cycles": len(matrix),
            "missing": 0, "infinite": 0, "minimum": matrix.min(), "maximum": matrix.max(),
            "zero_samples": int((matrix == 0).sum()),
            "all_zero_cycles": int(np.all(matrix == 0, axis=1).sum()),
            "constant_cycles": int(np.all(matrix == matrix[:, :1], axis=1).sum()),
            "exact_repeated_cycles": len(matrix) - len(set(hashes)),
        })
        envelopes[channel.name] = {
            label: np.quantile(matrix[labels == label], (0.25, 0.5, 0.75), axis=0)
            for label in PROFILE_LEVELS[TARGET]
        }
    repeated_cycles = len(cycle_hashes) - len({digest.digest() for digest in cycle_hashes})
    return cycles, pd.DataFrame(quality), envelopes, repeated_cycles


def sensor_statistics(cycles: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    return (
        cycles.groupby(target).describe(percentiles=[0.25, 0.5, 0.75])
        .stack(level=0, future_stack=True).rename_axis(index=[TARGET, "statistic"]).reset_index()
    )


def condition_counts(profile: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    levels = [PROFILE_LEVELS[column] for column in (*columns, TARGET)]
    index = pd.MultiIndex.from_product(levels, names=[*columns, TARGET])
    counts = profile.groupby([*columns, TARGET]).size().reindex(index, fill_value=0).rename("cycles")
    group_totals = counts.groupby(level=list(columns)).transform("sum")
    return pd.DataFrame({"cycles": counts, "share_within_condition": counts / group_totals}).reset_index()


def describe_series(profile: pd.DataFrame) -> pd.DataFrame:
    cycle_id = profile.index.to_series()
    return (
        profile[list(FAULT_COLUMNS)].assign(cycle_id=cycle_id).groupby(series_ids(profile))
        .agg(first_cycle_id=("cycle_id", "min"), last_cycle_id=("cycle_id", "max"),
             cycles=("cycle_id", "size"), **{column: (column, "first") for column in FAULT_COLUMNS})
    )


def autocorrelations(cycles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lag in LAGS:
        previous = cycles.copy(deep=False)
        previous.index = cycles.index + lag
        paired = cycles.index.intersection(previous.index)
        for statistic in cycles:
            current_values = cycles.loc[paired, statistic]
            prior_values = previous.loc[paired, statistic]
            correlation = np.nan
            if current_values.nunique() > 1 and prior_values.nunique() > 1:
                correlation = current_values.corr(prior_values)
            rows.append({"statistic": statistic, "lag_cycles": lag, "pairs": len(paired), "pearson_r": correlation})
    return pd.DataFrame(rows)

"""Development-only feature definitions for pump leakage experiments."""
import hashlib
from io import BytesIO
from itertools import islice

import numpy as np
import pandas as pd

from .dataset import load_channel
from .metadata import CHANNELS, CYCLE_SECONDS, DEVELOPMENT_END, RAW_DIR, RESULTS_DIR
from .splits import development_profile

DEVELOPMENT_IDS = pd.RangeIndex(1, DEVELOPMENT_END + 1, name="cycle_id")
TEMPORAL_SENSORS = ("FS1", "PS2", "EPS1")
PHYSICAL = [c for c in CHANNELS if c.kind == "physical"]
BASE_FEATURES = [f"{c.name}_{stat}" for c in PHYSICAL for stat in ("mean", "std")]
TEMPORAL_STATS = ("half_difference", "mean_abs_step")
EXTRA_FEATURES = [f"{sensor}_{stat}" for sensor in TEMPORAL_SENSORS for stat in TEMPORAL_STATS]
FEATURE_SETS = {"statistical": BASE_FEATURES, "temporal": BASE_FEATURES + EXTRA_FEATURES}
FEATURE_SENSOR = {col: col.split("_", 1)[0] for col in FEATURE_SETS["temporal"]}
HYDRAULIC = {
    "loaded_flow": ("PS2", "FS1"),
    "delivery_slope": ("PS2", "FS1"),
    "power_ratio": ("PS2", "FS1", "EPS1"),
}
TEMPERATURE_MEANS = {f"TS{i}_mean" for i in range(1, 5)}
TRIMMED = [col for col in FEATURE_SETS["temporal"] if col not in TEMPERATURE_MEANS]
FROZEN_FEATURES = (*TRIMMED, *HYDRAULIC)
CONTROL_PARENTS = {**{k: (v,) for k, v in FEATURE_SENSOR.items()}, **HYDRAULIC}
CYCLE_STATISTICS_SHA256 = "2a01a173550fca5f6b3526f24b73a761ef8f5c09c75c1a04ce84ac5b86ca5679"


def second_means(matrix, frequency):
    if (not isinstance(frequency, (int, np.integer)) or frequency <= 0 or matrix.ndim != 2
            or not len(matrix) or matrix.shape[1] != CYCLE_SECONDS * frequency
            or not np.isfinite(matrix).all()):
        raise ValueError("Expected finite complete 60-second cycles at the specified frequency")
    return matrix.reshape(len(matrix), CYCLE_SECONDS, frequency).mean(axis=2)


def temporal_statistics(seconds):
    if (seconds.ndim != 2 or not len(seconds) or seconds.shape[1] != CYCLE_SECONDS
            or not np.isfinite(seconds).all()):
        raise ValueError("Expected finite 60-second cycles")
    midpoint = CYCLE_SECONDS // 2
    contrast = seconds[:, midpoint:].mean(axis=1) - seconds[:, :midpoint].mean(axis=1)
    steps = np.abs(np.diff(seconds, axis=1)).mean(axis=1)
    return contrast, steps


def baseline_statistics(results_dir=RESULTS_DIR):
    content = (results_dir / "features" / "cycle_statistics.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != CYCLE_STATISTICS_SHA256:
        raise ValueError("Development cycle statistics checksum mismatch")
    frame = pd.read_csv(BytesIO(content), index_col="cycle_id")[BASE_FEATURES]
    if not frame.index.equals(DEVELOPMENT_IDS) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Invalid development cycle statistics")
    return frame


def development_data(raw_dir=RAW_DIR, results_dir=RESULTS_DIR):
    split_dir = results_dir / "splits"
    profile, _ = development_profile(raw_dir, split_dir)
    ids = profile.index
    if not ids.equals(DEVELOPMENT_IDS):
        raise ValueError("Unexpected development cycle IDs")
    membership = pd.read_csv(split_dir / "cycle_ids.csv", index_col="cycle_id")
    target = profile.pump_leakage.rename("y_true")
    features = baseline_statistics(results_dir)
    for channel in PHYSICAL:
        if channel.name in TEMPORAL_SENSORS:
            matrix = load_channel(raw_dir, channel, ids)
            for stat, values in zip(TEMPORAL_STATS, temporal_statistics(second_means(matrix, channel.frequency_hz))):
                features[f"{channel.name}_{stat}"] = values
    return features[FEATURE_SETS["temporal"]], target, membership.loc[ids, "regime_id"]


def bounded_matrix(path, width, count=len(DEVELOPMENT_IDS)):
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= DEVELOPMENT_END:
        raise ValueError("Invalid development prefix length")
    with path.open("rb") as stream:
        matrix = np.loadtxt(islice(stream, count), ndmin=2)
    if matrix.shape != (count, width) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid development matrix in {path.name}")
    return matrix


def hydraulic_features(p, q, w):
    if (p.ndim != 2 or not len(p) or p.shape[1] != CYCLE_SECONDS
            or q.shape != p.shape or w.shape != p.shape
            or not all(np.isfinite(a).all() for a in (p, q, w))):
        raise ValueError("Expected aligned finite pressure, flow and power arrays with 60 seconds per cycle")
    order = np.argsort(p, axis=1, kind="stable")
    low, high = order[:, :15], order[:, -15:]
    ph, qh, wh = [np.take_along_axis(x, high, axis=1) for x in (p, q, w)]
    pl, ql = [np.take_along_axis(x, low, axis=1) for x in (p, q)]
    dp = np.median(ph, axis=1) - np.median(pl, axis=1)
    power = wh.sum(axis=1)
    if (dp <= 0).any() or (power <= 0).any():
        raise ValueError("Undefined pressure slope or power ratio")
    flow = np.median(qh, axis=1)
    return {"loaded_flow": flow, "delivery_slope": (flow - np.median(ql, axis=1)) / dp,
            "power_ratio": (ph * qh).sum(axis=1) / (0.6 * power)}


def controlled_features(*, verify_formulas=False):
    x = baseline_statistics(RESULTS_DIR)
    seconds = {}
    for c in CHANNELS:
        if c.name in TEMPORAL_SENSORS:
            m = bounded_matrix(RAW_DIR / f"{c.name}.txt", c.samples_per_cycle)
            seconds[c.name] = second_means(m, c.frequency_hz)
            for stat, values in zip(TEMPORAL_STATS, temporal_statistics(seconds[c.name])):
                x[f"{c.name}_{stat}"] = values
    p, q, w = (seconds[k] for k in ("PS2", "FS1", "EPS1"))
    features = hydraulic_features(p, q, w)
    if verify_formulas:
        # Independent cycle-by-cycle calculation with the original second as tie-breaker.
        check = []
        for pressure, flow, power in zip(p, q, w):
            order = sorted(range(60), key=lambda t: (pressure[t], t))
            high, low = order[-15:], order[:15]
            qh = np.median(flow[high])
            slope = (qh - np.median(flow[low])) / (np.median(pressure[high]) - np.median(pressure[low]))
            ratio = sum(pressure[t]*flow[t] for t in high) / (0.6*sum(power[t] for t in high))
            check.append((qh, slope, ratio))
        np.testing.assert_allclose(check, np.column_stack(list(features.values())), rtol=1e-12, atol=1e-12)
    result = x.assign(**features)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite corrective features")
    return result

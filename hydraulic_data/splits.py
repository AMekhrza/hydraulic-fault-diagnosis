import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import load_profile, pump_target
from .metadata import FAULT_COLUMNS, PROFILE_LEVELS, REGIME_COLUMNS, TARGET
from .source import sha256

TEST_FRACTION = 0.20
GROUP_SEED = 42
GROUP_DRAWS = 1000
LABELS = PROFILE_LEVELS[TARGET]


def series_ids(profile: pd.DataFrame) -> pd.Series:
    faults = profile[list(FAULT_COLUMNS)]
    boundaries = faults.ne(faults.shift()).any(axis=1) | profile.index.to_series().diff().ne(1)
    return boundaries.cumsum().rename("series_id")


def class_counts(profile: pd.DataFrame) -> dict[str, int]:
    counts = pump_target(profile).value_counts()
    return {str(label): int(counts.get(label, 0)) for label in LABELS}


def coverage(profile: pd.DataFrame, is_test: np.ndarray) -> dict:
    return {
        split: {"cycles": len(subset), "classes": class_counts(subset)}
        for split, subset in (("development", profile.loc[~is_test]), ("final_test", profile.loc[is_test]))
    }


def has_all_classes(counts: dict) -> bool:
    return all(count > 0 for subset in counts.values() for count in subset["classes"].values())


def plan_splits(profile: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    series = series_ids(profile)
    regimes = profile[list(REGIME_COLUMNS)].astype(str).agg("/".join, axis=1).rename("regime_id")
    target_size = TEST_FRACTION * len(profile)
    row_offsets = np.arange(len(profile))

    boundaries = np.flatnonzero(series.diff().fillna(0).to_numpy())
    boundaries = sorted(boundaries, key=lambda start: (abs(len(profile) - start - target_size), -start))
    temporal = None
    for start in boundaries:
        counts = coverage(profile, row_offsets >= start)
        if has_all_classes(counts):
            temporal = {"first_test_cycle_id": int(profile.index[start]), "coverage": counts}
            break

    regime_names, regime_codes = np.unique(regimes, return_inverse=True)
    label_totals = np.zeros((len(regime_names), len(LABELS)), dtype=int)
    np.add.at(label_totals, (regime_codes, pump_target(profile).to_numpy()), 1)
    totals = label_totals.sum(axis=0)
    generator = np.random.default_rng(GROUP_SEED)
    best_key = None
    grouped = None
    for _ in range(GROUP_DRAWS):
        order = generator.permutation(len(regime_names))
        cumulative = label_totals[order].cumsum(axis=0)
        for index in np.flatnonzero(((cumulative > 0) & (cumulative < totals)).all(axis=1)):
            groups = tuple(sorted(regime_names[order[:index + 1]].tolist()))
            key = (abs(cumulative[index].sum() - target_size), groups)
            if best_key is None or key < best_key:
                best_key = key
                grouped = {"held_out_regimes": list(groups)}
    if grouped:
        group_test = regimes.isin(grouped["held_out_regimes"]).to_numpy()
        grouped["coverage"] = coverage(profile, group_test)

    if temporal:
        method = "late_contiguous_block"
        is_test = profile.index >= temporal["first_test_cycle_id"]
    elif grouped:
        method = "held_out_regimes"
        is_test = group_test
    else:
        raise ValueError("Neither a contiguous test block nor a regime split covers all target classes")

    membership = pd.DataFrame({
        "subset": np.where(is_test, "final_test", "development"),
        "series_id": series,
        "regime_id": regimes,
    }, index=profile.index)
    candidates = {"late_contiguous_block": temporal, "held_out_regimes": grouped}
    definition = {
        "method": method, "target_test_fraction": TEST_FRACTION,
        "criteria": "Closest to target test size with all classes on both sides; the last contiguous block in published cycle order has priority",
        "cycle_id_rule": "1-based row in the source files",
        "series_columns": list(FAULT_COLUMNS), "regime_columns": list(REGIME_COLUMNS),
        "group_seed": GROUP_SEED, "group_draws": GROUP_DRAWS,
        "candidates": candidates,
        "selected_coverage": candidates[method]["coverage"],
    }
    return membership, definition


def write_split(raw_dir: Path, split_dir: Path) -> dict:
    profile_path = raw_dir / "profile.txt"
    membership, definition = plan_splits(load_profile(raw_dir))
    split_dir.mkdir(parents=True, exist_ok=True)
    membership_path = split_dir / "cycle_ids.csv"
    membership.to_csv(membership_path, lineterminator="\n")
    definition["cycle_ids_sha256"] = sha256(membership_path)
    definition["profile_sha256"] = sha256(profile_path)
    (split_dir / "definition.json").write_text(json.dumps(definition, indent=2) + "\n", encoding="utf-8")
    return definition


def development_profile(raw_dir: Path, split_dir: Path) -> tuple[pd.DataFrame, dict]:
    definition = json.loads((split_dir / "definition.json").read_text(encoding="utf-8"))
    membership_path = split_dir / "cycle_ids.csv"
    if sha256(raw_dir / "profile.txt") != definition["profile_sha256"]:
        raise ValueError("Split was defined for a different source profile")
    if sha256(membership_path) != definition["cycle_ids_sha256"]:
        raise ValueError("Split membership does not match its definition")
    profile = load_profile(raw_dir)
    membership = pd.read_csv(membership_path, index_col="cycle_id")
    if not membership.index.equals(profile.index) or set(membership["subset"]) != {"development", "final_test"}:
        raise ValueError("Split must assign every cycle exactly once, in source order")
    development = profile.loc[membership["subset"].eq("development")].copy()
    if len(development) != definition["selected_coverage"]["development"]["cycles"]:
        raise ValueError("Unexpected number of development cycles")
    return development, definition

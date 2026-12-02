import json

import numpy as np
import pandas as pd
import pytest

from hydraulic_data import analysis
from hydraulic_data.dataset import load_profile
from hydraulic_data.metadata import PROFILE_LEVELS, RAW_DIR, RESULTS_DIR, TARGET
from hydraulic_data.splits import development_profile, plan_splits, write_split


def test_official_split_reproduces_saved_cycle_membership(tmp_path):
    rebuilt = write_split(RAW_DIR, tmp_path)
    saved = RESULTS_DIR / "splits"
    assert rebuilt == json.loads((saved / "definition.json").read_text(encoding="utf-8"))
    assert (tmp_path / "cycle_ids.csv").read_bytes() == (saved / "cycle_ids.csv").read_bytes()

    profile = load_profile(RAW_DIR)
    development, _ = development_profile(RAW_DIR, saved)
    membership = pd.read_csv(saved / "cycle_ids.csv", index_col="cycle_id")
    test_ids = membership.index[membership["subset"].eq("final_test")]
    assert development.index.intersection(test_ids).empty
    assert development.index.union(test_ids).equals(profile.index)
    assert set(development[TARGET]) == set(profile.loc[test_ids, TARGET]) == {0, 1, 2}
    assert membership.groupby("series_id")["subset"].nunique().max() == 1
    if rebuilt["method"] == "held_out_regimes":
        assert membership.groupby("regime_id")["subset"].nunique().max() == 1


def test_group_fallback_keeps_repeated_regimes_together():
    profile = pd.DataFrame(
        [(cooler, 100, label, 130, 0) for label in range(3) for cooler in (3, 20, 100)],
        columns=list(PROFILE_LEVELS), index=pd.RangeIndex(1, 10, name="cycle_id"),
    )
    membership, definition = plan_splits(profile)

    assert definition["method"] == "held_out_regimes"
    assert definition["candidates"]["late_contiguous_block"] is None
    assert membership.groupby("regime_id")["subset"].nunique().max() == 1


def test_changed_membership_is_rejected(tmp_path):
    write_split(RAW_DIR, tmp_path)
    path = tmp_path / "cycle_ids.csv"
    contents = path.read_text(encoding="utf-8")
    path.write_text(contents.replace("development", "final_test", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="membership does not match"):
        development_profile(RAW_DIR, tmp_path)


def test_signal_analysis_loads_only_development_cycles(monkeypatch):
    development, _ = development_profile(RAW_DIR, RESULTS_DIR / "splits")

    def load_development_only(raw_dir, channel, selected_rows):
        assert raw_dir == RAW_DIR
        assert selected_rows.equals(development.index)
        return np.zeros((len(selected_rows), 3))

    monkeypatch.setattr(analysis, "load_channel", load_development_only)
    cycles, _, _, _ = analysis.summarize_sensors(RAW_DIR, development)
    assert cycles.index.equals(development.index)

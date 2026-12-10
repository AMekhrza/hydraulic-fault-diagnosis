import os
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hydraulic_data.dataset import load_channel, load_profile, pump_target, read_matrix, validate_dataset
from hydraulic_data.metadata import CHANNELS, RAW_DIR


def write_text(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_profile_and_sensor_follow_source_cycle_order(tmp_path):
    write_text(tmp_path / "profile.txt", "100\t90\t2\t90\t0\n3\t73\t0\t130\t1\n20\t100\t1\t100\t0\n")
    sensor = write_text(tmp_path / "sensor.txt", "21\t22\n1\t2\n11\t12\n")
    profile = load_profile(tmp_path, n_cycles=3)

    assert profile.index.tolist() == [1, 2, 3]
    assert pump_target(profile).tolist() == [2, 0, 1]
    selected = profile.iloc[[0, 2]]
    np.testing.assert_array_equal(read_matrix(sensor, 3, 2, selected.index), [[21, 22], [11, 12]])
    assert pump_target(selected).tolist() == [2, 1]


@pytest.mark.parametrize("content, message", [
    ("1\t2\n", "expected shape"),
    ("1\t2\t3\n4\t5\t6\n", "expected shape"),
    ("1\t2\n3\t4\t5\n", "could not read"),
    ("1\t2\n3\n", "1 missing"),
    ("1\t2\n\n", "2 missing"),
    ("1\t2\n3\t\n", "1 missing"),
    ("1\t2\n3\tinf\n", "1 infinite"),
    ("1\t2\n3\tbad\n", "could not read"),
])
def test_matrix_rejects_bad_shape_and_values(tmp_path, content, message):
    path = write_text(tmp_path / "sensor.txt", content)
    with pytest.raises(ValueError, match=message):
        read_matrix(path, 2, 2)


def test_selected_cycles_must_be_unique_and_sorted(tmp_path):
    path = write_text(tmp_path / "sensor.txt", "1\t2\n3\t4\n")
    with pytest.raises(ValueError, match="unique, sorted"):
        read_matrix(path, 2, 2, pd.Index([2, 1]))


@pytest.mark.parametrize("bad_label", ["-1", "3", "0.5"])
def test_pump_labels_are_validated_before_integer_conversion(tmp_path, bad_label):
    write_text(tmp_path / "profile.txt", f"100\t100\t{bad_label}\t130\t0\n")
    with pytest.raises(ValueError, match="invalid pump_leakage labels"):
        load_profile(tmp_path, n_cycles=1)


@pytest.mark.skipif(os.environ.get("HYDRAULIC_FULL_DATASET_TESTS") != "1", reason="Archived full-signal validation")
def test_official_dataset_structure_dimensions_and_profile_counts():
    report = validate_dataset(RAW_DIR)
    assert report["cycles"] == 2205
    assert report["samples_per_cycle"] == 43680
    assert report["cycle_duration_seconds"] == 60
    assert report["profile_shape"] == [2205, 5]
    assert len(report["channels"]) == 17
    assert sum(channel["kind"] == "physical" for channel in report["channels"].values()) == 14
    assert {entry["sampling_hz"] for entry in report["channels"].values()} == {1, 10, 100}
    assert all(entry["missing"] == entry["infinite"] == 0 for entry in report["channels"].values())
    assert pump_target(load_profile(RAW_DIR)).value_counts().to_dict() == {0: 1221, 1: 492, 2: 492}


def test_official_subset_mapping_matches_original_rows():
    ids = pd.Index([1, 3, 21], name="cycle_id")
    channel = next(channel for channel in CHANNELS if channel.name == "FS1")
    with (RAW_DIR / "FS1.txt").open() as stream:
        originals = [np.fromstring(line, sep="\t") for index, line in enumerate(islice(stream, max(ids)), 1) if index in ids]
    np.testing.assert_allclose(load_channel(RAW_DIR, channel, ids), originals, rtol=1e-15, atol=0)


@pytest.mark.parametrize("ids", [[], [1768], [1, 1768], [1.5], [2, 1], [1, 1]])
def test_invalid_development_ids_rejected_before_io(tmp_path, ids):
    with pytest.raises(ValueError):
        load_channel(tmp_path, CHANNELS[0], pd.Index(ids))

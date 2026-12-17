from collections import Counter
from io import BytesIO
from itertools import product
import sys

import numpy as np
import pandas as pd
import pytest

from hydraulic_data import sensor_loss as sl
from hydraulic_data.features import DEVELOPMENT_IDS, FROZEN_FEATURES
from hydraulic_data.modeling import diagnostic_metrics
from scripts import evaluate_sensors as experiment


@pytest.fixture(scope="module")
def reference():
    return experiment.saved_comparison()


@pytest.fixture(scope="module")
def metadata():
    return experiment.development_metadata()


@pytest.fixture(scope="module")
def features():
    values = np.arange(1., 1768)[:, None] ** 2 + np.arange(33)
    return pd.DataFrame(values, index=DEVELOPMENT_IDS, columns=FROZEN_FEATURES)


def expected_columns(sensor):
    names = {sensor + "_std"}
    if not sensor.startswith("TS"):
        names.add(sensor + "_mean")
    if sensor in ("PS2", "FS1", "EPS1"):
        names.update([sensor + "_half_difference", sensor + "_mean_abs_step", "power_ratio"])
    if sensor in ("PS2", "FS1"):
        names.update(["loaded_flow", "delivery_slope"])
    return names


def test_all_sensor_dependencies():
    columns = sl.sensor_columns()
    assert tuple(columns) == ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1",
                              "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1")
    for sensor, names in columns.items():
        assert set(names) == expected_columns(sensor)
        assert names == [c for c in FROZEN_FEATURES if c in expected_columns(sensor)]
    assert set().union(*columns.values()) == set(FROZEN_FEATURES)


def test_bounded_metadata_streams(monkeypatch, metadata):
    class Guard(BytesIO):
        def __next__(self):
            if self.tell() == len(self.getvalue()):
                pytest.fail("Read past the last development cycle")
            return super().__next__()

    original = type(experiment.RAW_DIR).open

    def bounded(path, *args, **kwargs):
        if path.name in ("profile.txt", "cycle_ids.csv"):
            count = 1767 + int(path.suffix == ".csv")
            with original(path, "rb") as stream:
                return Guard(b"".join(next(stream) for _ in range(count)))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(type(experiment.RAW_DIR), "open", bounded)
    pd.testing.assert_frame_equal(experiment.development_metadata(), metadata)


def test_bad_inputs_stop_before_fit(monkeypatch, features, metadata, reference):
    monkeypatch.setattr(sl, "estimator", lambda _: pytest.fail("Unexpected fit"))
    for bad in (features.iloc[:-1], features.iloc[::-1], features.iloc[:, :-1], features.iloc[:, ::-1],
                features.assign(PS1_mean=np.inf), features.assign(FS1_std=np.nan)):
        with pytest.raises(ValueError):
            sl.paired_predictions(bad, metadata, reference)
    for bad in (metadata.iloc[::-1], metadata.assign(y_true=0.5)):
        with pytest.raises(ValueError):
            sl.paired_predictions(features, bad, reference)
    with pytest.raises(AssertionError):
        sl.paired_predictions(features, metadata, reference.iloc[::-1])


def test_both_frozen_forests_checked_before_intervention(monkeypatch, features, metadata, reference):
    calls = []

    class WrongForest:
        def fit(self, x, y):
            return self

        def predict(self, x):
            calls.append(x.index[0])
            result = reference.loc[x.index, "combined"].to_numpy(copy=True)
            if x.index[0] == 1465:
                result[0] = (result[0] + 1) % 3
            return result

    monkeypatch.setattr(sl, "estimator", lambda _: WrongForest())
    with pytest.raises(AssertionError):
        sl.paired_predictions(features, metadata, reference)
    assert calls == [733, 1465]


def test_paired_fits_and_training_medians(monkeypatch, features, metadata, reference, tmp_path):
    original = features.copy()
    fits, losses = Counter(), Counter()
    expected = {frozenset(expected_columns(s)): s for s in sl.SENSORS}

    class Recorder:
        seed = 42

        def set_params(self, *, random_state):
            self.seed = random_state
            return self

        def fit(self, x, y):
            self.end = x.index[-1]
            self.start, self.last = {518: (733, 1464), 1250: (1465, 1767)}[self.end]
            self.removed = frozenset(original.columns.difference(x.columns))
            sensor = expected[self.removed] if self.removed else "full"
            fits[self.end, self.seed, sensor] += 1
            pd.testing.assert_series_equal(y, metadata.y_true.loc[:self.end])
            pd.testing.assert_frame_equal(x, original.loc[:self.end].drop(columns=list(self.removed)))
            return self

        def predict(self, x):
            valid = original.loc[self.start:self.last].drop(columns=list(self.removed))
            assert x.index.equals(valid.index) and x.columns.equals(valid.columns)
            changed = frozenset(x.columns[x.ne(valid).any()])
            if changed:
                assert self.seed == 42 and not self.removed
                losses[self.end, expected[changed]] += 1
                for col in changed:
                    assert x[col].eq(np.median(original.loc[:self.end, col])).all()
            if self.seed == 42 and not changed and not self.removed:
                return reference.loc[x.index, "combined"].to_numpy()
            return np.full(len(x), self.seed % 3)

    monkeypatch.setattr(sl, "estimator", lambda name: Recorder())
    pairs = sl.paired_predictions(features, metadata, reference)
    seeds = (42, 0, 1, 7, 19, 73, 101, 202)
    assert fits == Counter(product((518, 1250), seeds, ("full", *sl.SENSORS)))
    assert losses == Counter(product((518, 1250), sl.SENSORS))
    pd.testing.assert_frame_equal(features, original)
    metrics, intervals = sl.summarize_pairs(pairs, reference)
    assert len(metrics) == 2898 and len(intervals) == 336
    experiment.sensor_figure(intervals, tmp_path / "figure.png")
    assert len(pairs) == 130410 and pairs.groupby(sl.KEYS).ngroups == 252
    assert (pairs.loc[pairs.seed.ne(42), "y_full"] == pairs.loc[pairs.seed.ne(42), "seed"] % 3).all()
    for column, value in (("seed", 202), ("fold", "B"), ("cycle_id", 1768), ("regime_id", "x"),
                          ("y_true", 2), ("y_full", 2), ("y_variant", -1)):
        invalid = pairs.copy()
        invalid.loc[0, column] = value
        with pytest.raises(ValueError):
            sl.validate_pairs(invalid, reference)
    with pytest.raises(ValueError):
        sl.validate_pairs(pairs.iloc[1:], reference)
    with pytest.raises(ValueError):
        sl.validate_pairs(pd.concat([pairs, pairs.iloc[:1]], ignore_index=True), reference)


def test_rates_and_absent_classes():
    cm = np.array([[8, 1, 1], [1, 3, 0], [1, 2, 2]])
    expected = [(16/20 + 6/10 + 4/8) / 3, 3/4, 1/5, 2/5, 3/5, 2/10]
    np.testing.assert_allclose(sl.rates(cm), expected)
    cm[0] = 0
    assert np.isnan(sl.rates(cm)[[0, 5]]).all()
    cm[2] = 0
    np.testing.assert_allclose(sl.rates(cm), [np.nan, .75, np.nan, np.nan, np.nan, np.nan])


def test_regime_resampling_preserves_pairs_and_support(reference):
    for fold, count in (("A", 16), ("B", 5)):
        rows = reference.loc[reference.fold.eq(fold)].rename(columns={"combined": "y_full", "baseline": "y_variant"})
        regimes, matrices = sl.regime_matrices(rows)
        weights = sl.bootstrap_weights(fold)
        assert len(regimes) == count and (weights.sum(axis=1) == count).all()
        if fold == "A":
            assert weights.shape == (10000, 16)
            np.testing.assert_array_equal(weights, sl.bootstrap_weights(fold))
            continue
        assert len(weights) == 3125
        draws = np.tensordot(weights, matrices, axes=1)
        valid = np.isfinite(sl.paired_changes(draws)).sum(axis=0)
        np.testing.assert_array_equal(valid, [3092, 3124, 3124, 3124, 3124, 3093])
        indices = [0, 1, 1, 3, 4]
        expanded = pd.concat([rows.loc[rows.regime_id.eq(regimes[i])] for i in indices])
        sample = np.ravel_multi_index(indices, (5,) * 5)
        for arm, col in enumerate(("y_full", "y_variant")):
            matrix = pd.crosstab(expanded.y_true, expanded[col]).reindex(index=range(3), columns=range(3), fill_value=0)
            np.testing.assert_array_equal(draws[sample, arm], matrix)
            score = diagnostic_metrics(expanded.rename(columns={col: "y_pred"}))
            assert sl.rates(matrix.to_numpy())[0] == pytest.approx(score["macro_f1"])


def test_uncertainty_signs_multiplicity_and_strict_margin(monkeypatch):
    assert sl.ADJUSTED_ALPHA == .05 / 14
    # Supply a difference exactly on the provisional boundary, avoiding subtraction round-off.
    bootstrap = np.zeros((10000, 6))
    bootstrap[:35, 0] = -.03
    bootstrap[35, 0] = -.02
    results = iter([bootstrap, np.zeros((5, 6))])
    monkeypatch.setattr(sl, "paired_changes", lambda _: next(results))
    deltas = {seed: np.full(6, value) for seed, value in zip(sl.SEEDS, [-.02, .1, .2, 0, 0, .3, -.1, .4])}
    rows = list(sl.uncertainty_rows({"scenario": "removal"}, np.zeros((5, 2, 3, 3)), np.zeros((10000, 5)), deltas))
    first = rows[0]
    assert first["ci_low"] == 0 and first["adjusted_lower"] == -.02
    assert not first["lower_above_margin"]
    assert first["sign_change"] and first["seed_margin_crossing"]
    assert (first["seed_min"], first["seed_median"], first["seed_max"]) == (-.1, .05, .4)


def test_saved_only_replay_and_figure(monkeypatch, tmp_path):
    from matplotlib.figure import Figure

    def forbidden(*args, **kwargs):
        pytest.fail("Saved-only replay attempted to read raw data or train a forest")

    for name in ("development_metadata", "controlled_features", "paired_predictions"):
        monkeypatch.setattr(experiment, name, forbidden)
    monkeypatch.setattr(sl, "estimator", forbidden)
    published = experiment.RESULTS_DIR / "sensor_loss"
    output = tmp_path / "replay"
    monkeypatch.setattr(sys, "argv", ["evaluate_sensors", "--from-predictions",
                                     str(published / "predictions.csv"), "--output", str(output)])
    figures = []
    save = Figure.savefig

    def capture(figure, path, **kwargs):
        assert kwargs["dpi"] == 300
        figures.append(figure)
        return save(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    experiment.main()
    for name in ("metrics.csv", "uncertainty.csv"):
        expected = (published / name).read_bytes().replace(b"\r\n", b"\n")
        assert (output / "sensor_loss" / name).read_bytes() == expected
    with pytest.raises(SystemExit):
        experiment.main()
    figure, = figures
    assert len(figure.axes) == 2
    intervals = pd.read_csv(published / "uncertainty.csv").query("metric == 'macro_f1'")
    for ax, scenario in zip(figure.axes, ("loss", "removal")):
        for i, fold in enumerate(("A", "B")):
            data = intervals.loc[intervals.scenario.eq(scenario) & intervals.fold.eq(fold)]
            data = data.set_index("sensor").loc[list(sl.SENSORS)]
            lines, points = ax.collections[2*i:2*i+2]
            np.testing.assert_allclose(points.get_offsets()[:, 0], data.delta, atol=1e-14)
            np.testing.assert_allclose(np.array(lines.get_segments())[:, :, 0],
                                       data[["ci_low", "ci_high"]], atol=1e-14)
            labels = ax.texts[15*i:15*(i+1)]
            assert labels[0].get_text() == fold
            displayed = [float(t.get_text().replace(",", ".").replace("−", "-")) for t in labels[1:]]
            np.testing.assert_allclose(displayed, data.delta, atol=.0005, rtol=0)

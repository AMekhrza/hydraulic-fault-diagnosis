import numpy as np
import pandas as pd
import pytest
from io import BytesIO
from sklearn.preprocessing import StandardScaler

from hydraulic_data import features as f, modeling as m
from hydraulic_data.dataset import read_matrix
from hydraulic_data.metadata import RESULTS_DIR


def test_selected_rows_stop_at_last_requested_line(monkeypatch, tmp_path):
    class GuardedInput(BytesIO):
        def __next__(self):
            if self.tell() >= len(b"1\t2\n3\t4\n5\t6\n"):
                pytest.fail("Reader requested a line beyond the allowed boundary")
            return super().__next__()

    path = tmp_path / "signal.txt"
    monkeypatch.setattr(type(path), "open", lambda *args: GuardedInput(b"1\t2\n3\t4\n5\t6\nforbidden"))
    np.testing.assert_array_equal(read_matrix(path, 4, 2, pd.Index([1, 3])), [[1, 2], [5, 6]])


def test_statistics_checksum_is_portable_and_detects_changed_values(tmp_path):
    source = (RESULTS_DIR / "features/cycle_statistics.csv").read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "features").mkdir()
    path = tmp_path / "features/cycle_statistics.csv"
    path.write_bytes(source.replace(b"\n", b"\r\n"))
    pd.testing.assert_frame_equal(f.baseline_statistics(tmp_path), f.baseline_statistics())
    header, data = source.split(b"\n", 1)
    fields = data.split(b",", 2)
    path.write_bytes(header + b"\n" + b",".join([fields[0], b"0", fields[2]]))
    with pytest.raises(ValueError, match="checksum"):
        f.baseline_statistics(tmp_path)


@pytest.mark.parametrize("frequency", [10, 100])
def test_one_second_features(frequency):
    step = np.repeat([2.0, 5.0], 30 * frequency)
    matrix = np.stack([np.ones_like(step), step, step[::-1]])
    shifts, changes = f.temporal_statistics(f.second_means(matrix, frequency))
    np.testing.assert_allclose(shifts, [0, 3, -3])
    np.testing.assert_allclose(changes, [0, 3 / 59, 3 / 59])


@pytest.mark.parametrize("sensor", [c.name for c in f.PHYSICAL])
def test_sensor_mapping(sensor):
    for name, columns in f.FEATURE_SETS.items():
        disabled = {col for col in columns if f.FEATURE_SENSOR[col] == sensor}
        expected = {f"{sensor}_mean", f"{sensor}_std"}
        if name == "temporal" and sensor in f.TEMPORAL_SENSORS:
            expected.update(f"{sensor}_{stat}" for stat in f.TEMPORAL_STATS)
        assert disabled == expected
        assert {f.FEATURE_SENSOR[col] for col in columns if col not in disabled} == {
            c.name for c in f.PHYSICAL if c.name != sensor
        }


def test_selected_rows_and_baseline(monkeypatch):
    requested = []

    def dev_only(raw_dir, channel, ids):
        assert ids.equals(f.DEVELOPMENT_IDS)
        requested.append(channel.name)
        return np.broadcast_to(0.0, (len(ids), channel.samples_per_cycle))

    monkeypatch.setattr(f, "load_channel", dev_only)
    x, y, groups = f.development_data()
    assert sorted(requested) == sorted(f.TEMPORAL_SENSORS)
    assert x.index.equals(y.index) and y.index.equals(groups.index)
    assert x.shape == (1767, 34)
    saved = pd.read_csv(RESULTS_DIR / "features/cycle_statistics.csv", index_col="cycle_id")
    pd.testing.assert_frame_equal(x[f.BASE_FEATURES], saved[f.BASE_FEATURES])
    for fold, (train_end, start, end) in m.FOLDS.items():
        assert start - train_end - 1 == 214
        train = y.loc[:train_end]
        val = y.loc[start:end]
        assert train.index.intersection(val.index).empty
        assert set(groups.loc[:train_end]).isdisjoint(groups.loc[start:end])
        expected = {"A": ([312, 83, 123], [404, 164, 164], 16),
                    "B": ([716, 247, 287], [221, 41, 41], 5)}[fold]
        assert train.value_counts().sort_index().tolist() == expected[0]
        assert val.value_counts().sort_index().tolist() == expected[1]
        assert groups.loc[start:end].nunique() == expected[2]


def test_scaler_fits_only_training_rows(monkeypatch):
    calls = []
    fit = StandardScaler.fit

    def capture(self, x, *args, **kwargs):
        calls.append((x.index[0], x.index[-1], len(x), x.shape[1]))
        return fit(self, x, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", capture)
    ids = f.DEVELOPMENT_IDS
    x = pd.DataFrame(0.0, index=ids, columns=f.FEATURE_SETS["temporal"])
    target = pd.Series(np.arange(len(ids)) % 3, index=ids)
    m.predict_blocks(x, target, pd.Series("group", index=ids))
    assert calls == [(1, 518, 518, 28), (1, 518, 518, 34),
                     (1, 1250, 1250, 28), (1, 1250, 1250, 34)]


def test_error_denominators_and_recall():
    rows = pd.DataFrame({"y_true": [0, 0, 1, 2, 2, 2], "y_pred": [1, 0, 1, 0, 1, 2]})
    stats = m.diagnostic_metrics(rows)
    assert stats["missed_severe_rate"] == 2 / 3
    assert stats["false_alarm_rate"] == 1 / 2
    assert stats["cm_20"] == 1 and stats["recall_2"] == 1 / 3
    assert stats["macro_f1"] == pytest.approx((0.5 + 0.5 + 0.5) / 3)
    absent = m.diagnostic_metrics(rows.loc[rows.y_true.eq(1)])
    assert np.isnan(absent["missed_severe_rate"]) and np.isnan(absent["false_alarm_rate"])


def test_minimax_selection_considers_practical_errors_and_breaks_ties():
    rows = [(fold, model, fs, f1, miss, alarm)
            for fold in m.FOLDS
            for model, fs, f1, miss, alarm in [
                ("logistic", "statistical", .7, .2, .2), ("logistic", "temporal", .7, .2, .2),
                ("forest", "statistical", .7, .2, .2), ("forest", "temporal", .85, .6, .05)]]
    metrics = pd.DataFrame(rows, columns=m.KEYS + m.METRICS)
    ranks = m.rank_candidates(metrics)
    assert list(zip(ranks.model, ranks.feature_set)) == [
        ("logistic", "statistical"), ("forest", "statistical"), ("logistic", "temporal"), ("forest", "temporal")]
    metrics.loc[(metrics.model == "logistic") & (metrics.fold == "B"), "false_alarm_rate"] = .9
    assert m.rank_candidates(metrics).iloc[0].model == "forest"


def test_published_results_match_predictions_and_majority_reference():
    predictions = pd.read_csv(RESULTS_DIR / "model_development/baseline_predictions.csv")
    metrics = pd.read_csv(RESULTS_DIR / "model_development/baseline_metrics.csv")
    pd.testing.assert_frame_equal(m.summarize(predictions), metrics)
    assert len(predictions) == 5175 and len(metrics) == 10
    for (fold, _, _), rows in predictions.groupby(m.KEYS):
        _, start, end = m.FOLDS[fold]
        assert rows.cycle_id.tolist() == list(range(start, end + 1))
    for fold, severe, healthy in [("A", 164, 404), ("B", 41, 221)]:
        ref = metrics[(metrics.fold == fold) & (metrics.model == "majority")].iloc[0]
        assert ref.missed_severe == ref.n_2 == severe
        assert ref.false_alarms == 0 and ref.n_0 == healthy


def test_profile_tampering_rejected_before_feature_extraction(tmp_path):
    (tmp_path / "profile.txt").write_text("3\t100\t0\t90\t1\n", encoding="ascii")
    with pytest.raises(ValueError, match="different source profile"):
        f.development_data(raw_dir=tmp_path)


@pytest.mark.parametrize("matrix", [
    np.ones(60), np.empty((0, 60)), np.zeros((2, 59)),
    np.full((1, 60), np.inf), np.full((1, 60), np.nan),
])
def test_temporal_features_require_complete_finite_cycles(matrix):
    with pytest.raises(ValueError, match="60-second"):
        f.second_means(matrix, 1)


def test_metrics_reject_unknown_labels():
    for truth, prediction in [(3, 0), (1, np.nan)]:
        with pytest.raises(ValueError, match="leakage class"):
            m.diagnostic_metrics(pd.DataFrame({"y_true": [truth], "y_pred": [prediction]}))

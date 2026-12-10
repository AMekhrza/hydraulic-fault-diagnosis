import sys

import numpy as np
import pandas as pd
import pytest

from hydraulic_data import features as f
from scripts import compare_features as c


def test_locked_schema_dependencies_and_estimator():
    physical = ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2",
                "TS1", "TS2", "TS3", "TS4", "VS1")
    columns = [f"{s}_{k}" for s in physical for k in ("mean", "std")
               if not (s.startswith("TS") and k == "mean")]
    columns.extend(f"{s}_{k}" for s in ("FS1", "PS2", "EPS1") for k in ("half_difference", "mean_abs_step"))
    parents = {col: {col.split("_")[0]} for col in columns}
    parents.update(loaded_flow={"FS1", "PS2"}, delivery_slope={"FS1", "PS2"},
                   power_ratio={"FS1", "PS2", "EPS1"})
    assert tuple(parents) == f.FROZEN_FEATURES
    assert {k: set(f.CONTROL_PARENTS[k]) for k in f.FROZEN_FEATURES} == parents
    params = c.estimator("forest").get_params()
    assert [params[k] for k in ("n_estimators", "min_samples_leaf", "max_features", "bootstrap",
                                "class_weight", "random_state", "n_jobs")] == [300, 3, "sqrt", True, None, 42, 1]


def test_reject_misaligned_inputs_before_fitting():
    x = pd.DataFrame(0., index=c.DEVELOPMENT_IDS, columns=f.FROZEN_FEATURES)
    y = pd.Series(0, index=x.index)
    rows = pd.read_csv(c.OUTPUT, index_col="cycle_id")[["fold"]]
    with pytest.raises(ValueError, match="features or target"):
        c.fit_arm(rows, x, y.iloc[::-1], "combined")
    with pytest.raises(ValueError, match="feature order"):
        c.fit_arm(rows, x.iloc[:, ::-1], y, "combined")
    with pytest.raises(ValueError, match="validation cycles"):
        c.fit_arm(rows.iloc[::-1], x, y, "combined")


def test_pressure_ranking_and_units():
    p = np.arange(60, dtype=float)[None, :]
    q = 10 - .1*p
    w = np.full_like(p, 1000)
    high = slice(45, 60)
    expected = (p[:, high]*q[:, high]).sum() / 9000
    x = f.hydraulic_features(p, q, w)
    for key, value in zip(c.HYDRAULIC, [4.8, -.1, expected]):
        assert x[key][0] == pytest.approx(value)
    with pytest.raises(ValueError):
        f.hydraulic_features(w, q, w)


def test_reader_stops_before_next_cycle(tmp_path):
    p = tmp_path / "signal.txt"
    p.write_bytes(b"1 2\n3 4\nforbidden invalid row\n")
    np.testing.assert_array_equal(f.bounded_matrix(p, 2, count=2), [[1, 2], [3, 4]])


def test_balanced_research_gate():
    ref = dict(macro_f1=.4, cm_20=2)
    stats = dict(macro_f1=.51, recall_1=.5, recall_2=.7, cm_20=2, n_2=41,
                 false_alarm_rate=11/221)
    assert c.qualifies(stats, ref)
    for key, value in dict(cm_20=3, false_alarm_rate=12/221, recall_1=.49,
                           recall_2=.69, macro_f1=.44).items():
        assert not c.qualifies({**stats, key: value}, ref)


def test_fallback_dependencies_and_equations(monkeypatch):
    monkeypatch.setattr(c, "DEVELOPMENT_IDS", pd.RangeIndex(1, 3))
    def fake_matrix(path, width):
        level = {"PS1": 3, "PS2": 1, "FS1": 2, "CE": 4, "CP": 5, "SE": 9}
        return np.full((2, width), float(level.get(path.stem, 1)))
    monkeypatch.setattr(c, "bounded_matrix", fake_matrix)
    x, parents = c.fallback_features()
    assert x.shape == (2, 148) and list(x) == list(parents)
    assert set(parents["average_CE_CP_SE"]) == {
        "TS3", "TS4", "ambient_temperature", "FS2", "PS2", "FS1", "EPS1"}
    assert (x["average_CE_CP_SE"] == 6).all() and (x["diff_PS1_PS2"] == 2).all()
    assert set(f.CONTROL_PARENTS["loaded_flow"]) == {"FS1", "PS2"}
    assert [len(v) for v in c.ARMS.values()] == [37, 30, 33, 33]


def test_training_boundaries_and_weights(monkeypatch):
    calls = []
    class Recorder:
        def set_params(self, **params):
            assert params == {"class_weight": "balanced"}
        def fit(self, x, y):
            assert x.index.equals(y.index)
            calls.append((x.index.min(), x.index.max()))
        def predict(self, x):
            return np.zeros(len(x), dtype=int)
    monkeypatch.setattr(c, "estimator", lambda _: Recorder())
    x = pd.DataFrame(0., index=c.DEVELOPMENT_IDS, columns=f.FROZEN_FEATURES)
    rows = pd.concat([x.loc[start:end].assign(fold=f)
                      for f, (_, start, end) in c.FOLDS.items()])
    c.fit_arm(rows, x, x.iloc[:, 0], "weighted")
    assert calls == [(1, 518), (1, 1250)]
    assert (rows.weighted == 0).all()


def test_saved_corrective_predictions_and_research_decision():
    rows = pd.read_csv(c.OUTPUT, index_col="cycle_id")
    assert set(rows.columns) == {"y_true", "regime_id", "fold", "baseline", *c.ARMS}
    old = pd.read_csv(c.RESULTS_DIR / "model_development/baseline_predictions.csv").query(
        "model == 'forest' and feature_set == 'temporal'").set_index("cycle_id")
    pd.testing.assert_frame_equal(rows[["y_true", "regime_id", "fold", "baseline"]],
                                 old.rename(columns={"y_pred": "baseline"})[
                                     ["y_true", "regime_id", "fold", "baseline"]])
    for fold, matrix in [("A", [[404, 0, 0], [15, 149, 0], [0, 0, 164]]),
                         ("B", [[221, 0, 0], [5, 36, 0], [0, 4, 37]])]:
        block = rows[rows.fold == fold]
        np.testing.assert_array_equal(pd.crosstab(block.y_true, block.combined), matrix)
    assert c.ranks(rows) == ["combined"]


def test_invalid_hydraulic_inputs(tmp_path):
    x = np.arange(60, dtype=float)[None, :]
    for invalid in [x[:, :-1], x.repeat(2, axis=0), np.full_like(x, np.nan), np.full_like(x, np.inf)]:
        with pytest.raises(ValueError, match="aligned finite"):
            f.hydraulic_features(x, invalid, x)
    with pytest.raises(ValueError, match="prefix length"):
        f.bounded_matrix(tmp_path / "missing", 60, count=1768)


def test_published_comparison_checksum_and_alignment(tmp_path, monkeypatch):
    archived = c.OUTPUT.read_bytes()
    copy = tmp_path / "changed.csv"
    copy.write_bytes(archived + b"0")
    monkeypatch.setattr(c, "OUTPUT", copy)
    with pytest.raises(ValueError, match="checksum"):
        c.saved_comparison()
    copy.write_bytes(archived)
    monkeypatch.setattr(c, "RESULTS_DIR", tmp_path)
    directory = tmp_path / "model_development"
    directory.mkdir()
    baseline = pd.read_csv(
        f.RESULTS_DIR / "model_development/baseline_predictions.csv")
    baseline.iloc[::-1].to_csv(directory / "baseline_predictions.csv", index=False)
    with pytest.raises(AssertionError):
        c.saved_comparison()


def test_report_and_figure_use_saved_predictions_only(monkeypatch, tmp_path):
    from matplotlib.figure import Figure

    def unexpected_fit_or_raw_read(*args, **kwargs):
        pytest.fail("Saved-result operation tried to fit or extract features")

    monkeypatch.setattr(c, "estimator", unexpected_fit_or_raw_read)
    monkeypatch.setattr(c, "controlled_features", unexpected_fit_or_raw_read)
    monkeypatch.setattr(c, "RAW_DIR", tmp_path / "no_signals")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare_features"])
    c.main()
    assert not list(tmp_path.iterdir())

    rendered = []
    savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        rendered.append(figure)
        assert kwargs["dpi"] == 300
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    output = tmp_path / "comparison.png"
    monkeypatch.setattr(sys, "argv", ["compare_features", "--figure", str(output)])
    c.main()

    figure, = rendered
    labels, f1_plot, f1_values, recall_plot, recall_values = figure.axes
    rows = pd.read_csv(c.OUTPUT)
    variants = {"baseline": c.BASE, **c.ARMS}
    assert [int(t.get_text().split("(")[1].split(")")[0]) for t in labels.texts] == [
        len(columns) for columns in variants.values()
    ]
    assert [i for i, t in enumerate(labels.texts) if "выбран" in t.get_text()] == [3]
    for plot, values, metric in [(f1_plot, f1_values, "macro_f1"), (recall_plot, recall_values, "recall_1")]:
        headers, cells = values.texts[:2], values.texts[2:]
        assert [t.get_text() for t in headers] == ["A", "B"]
        assert len(cells) == 10 and len(plot.lines) == 15
        for row, variant in enumerate(variants):
            connector, *markers = plot.lines[3 * row:3 * row + 3]
            expected = []
            for col, fold in enumerate(("A", "B")):
                block = rows[rows.fold.eq(fold)]
                matrix = pd.crosstab(block.y_true, block[variant]).reindex(
                    index=range(3), columns=range(3), fill_value=0).to_numpy()
                if metric == "macro_f1":
                    value = (2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))).mean()
                    label = f"{value:.4f}"
                else:
                    value = matrix[1, 1] / matrix[1].sum()
                    label = f"{100 * value:.1f}"
                expected.append(value)
                np.testing.assert_allclose(markers[col].get_xdata(), [value])
                np.testing.assert_array_equal(markers[col].get_ydata(), [row])
                assert markers[col].get_marker() == ("o", "D")[col]
                cell = cells[2 * row + col]
                assert cell.get_text() == label.replace(".", ",")
                assert cell.get_position()[1] == row
            np.testing.assert_allclose(connector.get_xdata(), expected)
            np.testing.assert_array_equal(connector.get_ydata(), [row, row])
    assert output.read_bytes().startswith(b"\x89PNG")
    for option in ("--figure", "--output"):
        monkeypatch.setattr(sys, "argv", ["compare_features", option, str(output)])
        with pytest.raises(SystemExit) as exc:
            c.main()
        assert exc.value.code == 2

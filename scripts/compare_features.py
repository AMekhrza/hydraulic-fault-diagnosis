"""Locked corrective comparisons. Run as a module; --report uses saved predictions only."""
import argparse
from pathlib import Path
from io import BytesIO
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hydraulic_data.metadata import CHANNELS, RAW_DIR, RESULTS_DIR
from hydraulic_data.features import (
    DEVELOPMENT_IDS, FEATURE_SETS, FROZEN_FEATURES, HYDRAULIC, TRIMMED, bounded_matrix,
    controlled_features,
)
from hydraulic_data.modeling import FOLDS, diagnostic_metrics, estimator
from hydraulic_data.splits import development_profile

OUTPUT = RESULTS_DIR / "model_development/feature_comparison_predictions.csv"
BASE = FEATURE_SETS["temporal"]
ARMS = {"engineering": BASE + list(HYDRAULIC), "selection": TRIMMED,
        "combined": list(FROZEN_FEATURES), "weighted": list(FROZEN_FEATURES)}
PARENTS = {c.name: c.inputs or (c.name,) for c in CHANNELS}
# Equations 1a-1f of Sohn et al. (2026), in publication order.
INTERACTIONS = [
    ("diff", "PS1", "PS2"), ("diff", "PS3", "PS4"), ("diff", "PS5", "PS6"),
    ("ratio", "PS1", "PS6"), ("ratio", "FS1", "FS2"), ("diff", "FS1", "FS2"),
    ("diff", "TS1", "TS2"), ("diff", "TS3", "TS4"), ("ratio", "EPS1", "CE"),
    ("average", "CE", "CP", "SE"), ("product", "PS1", "FS1"), ("product", "TS1", "EPS1"),
]


def fallback_features():
    values, parents = {}, {}
    for c in CHANNELS:
        m = bounded_matrix(RAW_DIR / f"{c.name}.txt", c.samples_per_cycle)
        q25, median, q75 = np.quantile(m, [.25, .5, .75], axis=1)
        stats = dict(mean=m.mean(axis=1), std=m.std(axis=1), min=m.min(axis=1),
                     max=m.max(axis=1), rms=np.sqrt((m*m).mean(axis=1)),
                     median=median, q25=q25, q75=q75)
        for stat, vector in stats.items():
            name = f"{c.name}_{stat}"
            values[name], parents[name] = vector, PARENTS[c.name]
    for operation, *channels in INTERACTIONS:
        name = "_".join([operation, *channels])
        a, b, *rest = [values[f"{c}_mean"] for c in channels]
        if operation == "diff":
            vector = a - b
        elif operation == "ratio":
            vector = a / (b + 1e-6)
        elif operation == "average":
            vector = (a + b + rest[0]) / 3
        else:
            vector = a * b
        values[name] = vector
        parents[name] = tuple(sorted({p for c in channels for p in PARENTS[c]}))
    return pd.DataFrame(values, index=DEVELOPMENT_IDS), parents


def qualifies(m, ref):
    return (m["macro_f1"] >= ref["macro_f1"] + .05 and m["recall_1"] >= .50
            and m["recall_2"] >= .70 and m["cm_20"] <= min(.10*m["n_2"], ref["cm_20"])
            and m["false_alarm_rate"] <= .05)


def score(rows, name):
    return diagnostic_metrics(rows.rename(columns={name: "y_pred"}))


def ranks(rows):
    ranked = []
    for name in [c for c in rows if c in ARMS or c == "published"]:
        metrics = []
        for _, block in rows.groupby("fold"):
            m = score(block, name)
            if not qualifies(m, score(block, "baseline")):
                break
            metrics.append(m)
        if len(metrics) == len(FOLDS):
            loss = max(max(1-m["macro_f1"], m["missed_severe_rate"], m["false_alarm_rate"])
                       for m in metrics)
            ranked.append((loss, max(m["missed_severe_rate"] for m in metrics),
                           max(m["false_alarm_rate"] for m in metrics),
                           -np.mean([m["macro_f1"] for m in metrics]),
                           len(ARMS[name]) if name in ARMS else 50, name == "weighted", name))
    return [entry[-1] for entry in sorted(ranked)]


def fit_arm(rows, x, target, name):
    if not x.index.equals(DEVELOPMENT_IDS) or not target.index.equals(DEVELOPMENT_IDS):
        raise ValueError("Misaligned development features or target")
    if name == "combined" and tuple(x.columns) != FROZEN_FEATURES:
        raise ValueError("Unexpected frozen feature order")
    if not target.isin([0, 1, 2]).all() or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Invalid training labels or feature values")
    if name == "published" and (x.shape[1] != 148 or not x.columns.is_unique):
        raise ValueError("Invalid fallback feature schema")
    if name in ARMS and list(x.columns) != ARMS[name]:
        raise ValueError("Unexpected comparison feature order")
    expected = pd.concat([pd.Series(f, index=DEVELOPMENT_IDS[start-1:last])
                          for f, (_, start, last) in FOLDS.items()])
    if not rows.fold.equals(expected):
        raise ValueError("Misaligned validation cycles or folds")
    for fold, (end, start, last) in FOLDS.items():
        model = estimator("forest")
        if name == "weighted":
            model.set_params(class_weight="balanced")
        elif name == "published":
            model = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=50),
                                  RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                         random_state=42, n_jobs=1))
        model.fit(x.loc[:end], target.loc[:end])
        validation = x.loc[start:last]
        pred = model.predict(validation)
        np.testing.assert_array_equal(pred, model.predict(validation.iloc[::-1])[::-1])
        rows.loc[rows.fold.eq(fold), name] = pred
    rows[name] = rows[name].astype(int)


def mechanism(x, rows):
    grouped = x[list(HYDRAULIC)].groupby([rows.regime_id, rows.y_true])
    supported = grouped.size().unstack(fill_value=0).min(axis=1).ge(10)
    for name in HYDRAULIC:
        med = grouped.median()[name].unstack().loc[supported]
        print(name, "eligible/decreasing/increasing:", len(med),
              ((med[0] > med[1]) & (med[1] > med[2])).sum(),
              ((med[0] < med[1]) & (med[1] < med[2])).sum())


def experiment(output):
    profile, _ = development_profile(RAW_DIR, RESULTS_DIR / "splits")
    membership = pd.read_csv(RESULTS_DIR / "splits/cycle_ids.csv", index_col="cycle_id")
    meta = pd.DataFrame({"y_true": profile.pump_leakage, "regime_id": membership.loc[profile.index, "regime_id"]})
    if not meta.index.equals(DEVELOPMENT_IDS):
        raise ValueError("Unexpected development cycle IDs")
    original = pd.read_csv(RESULTS_DIR / "model_development/baseline_predictions.csv").query(
        "model == 'forest' and feature_set == 'temporal'").set_index("cycle_id")
    rows = pd.concat([meta.loc[start:last].assign(fold=f) for f, (_, start, last) in FOLDS.items()])
    pd.testing.assert_frame_equal(rows, original[rows.columns])
    rows["baseline"] = original.y_pred
    x = controlled_features()
    for name, columns in ARMS.items():
        fit_arm(rows, x[columns], meta.y_true, name)
    if not ranks(rows):
        fallback, _ = fallback_features()
        fit_arm(rows, fallback, meta.y_true, "published")
    rows.to_csv(output, mode="x")
    mechanism(x, meta)
    return rows


def report(rows):
    for fold, block in rows.groupby("fold"):
        for name in ["baseline", *ARMS, "published"]:
            if name not in rows:
                continue
            m = score(block, name)
            print(fold, name, round(m["macro_f1"], 6),
                  [int(m[f"cm_{i}{j}"]) for i in range(3) for j in range(3)])
            differences = []
            for g in block.regime_id.unique():
                retained = block.loc[block.regime_id.ne(g)]
                delta = pd.Series(score(retained, name)) - pd.Series(score(retained, "baseline"))
                differences.append(delta)
            d = pd.DataFrame(differences)[["macro_f1", "recall_0", "recall_1", "recall_2",
                                       "cm_20", "cm_21", "false_alarm_rate"]]
            print("Omit one regime, paired differences:")
            print(d.agg(["min", "max"]).round(4).to_string())
    print("Qualifying candidates in order:", ranks(rows))


def verify_selected(rows):
    profile, _ = development_profile(RAW_DIR, RESULTS_DIR / "splits")
    pd.testing.assert_series_equal(rows.y_true, profile.pump_leakage.loc[rows.index], check_names=False)
    membership = pd.read_csv(RESULTS_DIR / "splits/cycle_ids.csv", index_col="cycle_id")
    pd.testing.assert_series_equal(rows.regime_id, membership.loc[rows.index, "regime_id"])
    x = controlled_features(verify_formulas=True)
    replay = rows[["fold"]].copy()
    fit_arm(replay, x.loc[:, FROZEN_FEATURES], profile.pump_leakage, "combined")
    pd.testing.assert_series_equal(rows.combined, replay.combined)
    print("Frozen seed-42 forest, reproduced predictions:", len(replay))


PREDICTIONS_SHA256 = "e233f37e61a612429923252bd26295373eace15d342b420c0fbc57eb5018ae0f"


def saved_comparison():
    content = OUTPUT.read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != PREDICTIONS_SHA256:
        raise ValueError("Published feature comparison checksum mismatch")
    rows = pd.read_csv(BytesIO(content), index_col="cycle_id")
    expected = ["y_true", "regime_id", "fold", "baseline", *ARMS]
    if list(rows) != expected or not rows[["y_true", "baseline", *ARMS]].isin([0, 1, 2]).all().all():
        raise ValueError("Invalid prediction schema or leakage class")
    for fold, (_, start, end) in FOLDS.items():
        if not rows.index[rows.fold.eq(fold)].equals(DEVELOPMENT_IDS[start-1:end]):
            raise ValueError("Invalid published validation cycles")
    original = pd.read_csv(RESULTS_DIR / "model_development/baseline_predictions.csv")
    original = original.query("model == 'forest' and feature_set == 'temporal'").set_index("cycle_id")
    columns = ["fold", "regime_id", "y_true", "baseline"]
    pd.testing.assert_frame_equal(rows[columns], original.rename(columns={"y_pred": "baseline"})[columns])
    return rows


def comparison_figure(rows, output):
    from matplotlib.figure import Figure

    names = {
        "baseline": "Исходный лес",
        "engineering": "С гидравлическими признаками",
        "selection": "Без средних значений температуры",
        "combined": "Оба изменения",
        "weighted": "Оба изменения, с весами классов",
    }
    features = {"baseline": BASE, **ARMS}
    fold_styles = {"A": ("o", "#1C5D79", "white"), "B": ("D", "#A24922", "#A24922")}
    blocks = {fold: rows.loc[rows.fold.eq(fold)] for fold in fold_styles}

    fig = Figure(figsize=(10.5, 3.95), facecolor="white")
    grid = fig.add_gridspec(1, 5, width_ratios=(3.05, 1.58, 1.10, 1.58, .99),
                            left=.018, right=.987, top=.685, bottom=.125, wspace=.07)
    labels, f1_plot, f1_values, recall_plot, recall_values = [fig.add_subplot(cell) for cell in grid]
    panels = [
        (f1_plot, f1_values, "macro_f1", "Macro-F1", 1, 4),
        (recall_plot, recall_values, "recall_1", "Выявлено слабых утечек, %", 100, 1),
    ]
    ink = "#142D3B"
    fig.text(.018, .902, "Диагностика утечки насоса", size=18, weight="semibold", color=ink)
    fig.text(.018, .821, "Случайный лес на проверочных блоках A и B. В скобках — число признаков.",
             size=10.6, color="#45565E")
    selected = list(names).index("combined")
    for ax in fig.axes:
        ax.set_ylim(len(names) - .5, -.5)
        ax.set_xlim(0, 1)
        ax.set(yticks=[], xticks=[])
        ax.spines[:].set_visible(False)
        ax.axhspan(selected - .49, selected + .49, color="#EAF1F2", linewidth=0, zorder=0)
    labels.set_title("Вариант модели", loc="left", size=11.2, weight="semibold", color=ink, pad=14)
    for plot, values, _, title, scale, _ in panels:
        fig.text(plot.get_position().x0, .753, title, size=11.3, weight="semibold", color=ink)
        plot.set_xlim(-.055, 1.055)
        ticks = [0, .5, 1]
        plot.set_xticks(ticks, [f"{tick * scale:g}".replace(".", ",") for tick in ticks])
        plot.tick_params(axis="x", length=0, pad=6, colors="#4B585F", labelsize=9.4)
        plot.grid(axis="x", color="#D5DFE1", linewidth=.65)
        for col, (fold, (marker, color, face)) in enumerate(fold_styles.items()):
            x = .20 + .50 * col
            values.plot(x, 1.035, marker=marker, color=color, mfc=face, ms=5.1,
                        transform=values.transAxes, clip_on=False)
            values.text(x + .08, 1.035, fold, transform=values.transAxes, va="center",
                        size=9.5, weight="bold", color=color)

    for row, (variant, name) in enumerate(names.items()):
        weight = "semibold" if row == selected else "normal"
        label = f"{name} ({len(features[variant])})"
        labels.text(.015, row, label + (" — выбран" if row == selected else ""),
                    va="center", size=10.2, weight=weight, color=ink)
        metrics = {fold: score(block, variant) for fold, block in blocks.items()}
        for plot, values, metric, _, scale, precision in panels:
            pair = [metrics[fold][metric] for fold in fold_styles]
            plot.plot(pair, [row, row], color="#8C9BA0", lw=1.5)
            for col, (value, (marker, color, face)) in enumerate(zip(pair, fold_styles.values())):
                # The smaller diamond stays visible inside the open circle for equal scores.
                plot.plot(value, row, marker=marker, ms=8 if col == 0 else 4.7,
                          mew=1.55 if col == 0 else .7, mec=color, mfc=face, zorder=3 + col)
                text = f"{value * scale:.{precision}f}".replace(".", ",")
                values.text(.45 + .51 * col, row, text, ha="right", va="center",
                            size=10.2, weight=weight, color=color)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true", help="Summarize saved predictions (default)")
    mode.add_argument("--verify-selected", action="store_true")
    mode.add_argument("--figure", type=Path, metavar="NEW_PNG")
    mode.add_argument("--output", type=Path, metavar="NEW_CSV", help="Repeat the historical comparison")
    args = parser.parse_args()
    destination = args.output or args.figure
    if destination and (destination.exists() or not destination.parent.is_dir()):
        parser.error(f"Choose a new file in an existing directory: {destination}")
    if args.output:
        report(experiment(args.output))
    else:
        saved = saved_comparison()
        if args.verify_selected:
            verify_selected(saved)
        elif args.figure:
            comparison_figure(saved, args.figure)
        else:
            report(saved)


if __name__ == "__main__":
    main()

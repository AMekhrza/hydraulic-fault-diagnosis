"""Run the frozen sensor experiment or reproduce its tables and figure from predictions."""
import argparse
from io import BytesIO
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from hydraulic_data.analysis import describe_series
from hydraulic_data.features import DEVELOPMENT_IDS, FROZEN_FEATURES, bounded_matrix, controlled_features
from hydraulic_data.metadata import PROFILE_LEVELS, RAW_DIR, REGIME_COLUMNS, RESULTS_DIR, TARGET
from hydraulic_data.sensor_loss import MARGIN, SENSORS, paired_predictions, summarize_pairs
from hydraulic_data.splits import series_ids
from scripts.compare_features import saved_comparison


def development_metadata():
    """Bound both metadata streams before parsing, including the split CSV header."""
    data = bounded_matrix(RAW_DIR / "profile.txt", len(PROFILE_LEVELS))
    profile = pd.DataFrame(data, columns=list(PROFILE_LEVELS), index=DEVELOPMENT_IDS)
    if not profile.isin(PROFILE_LEVELS).all().all():
        raise ValueError("Invalid development profile")
    profile = profile.astype("int64")
    with (RESULTS_DIR / "splits/cycle_ids.csv").open("rb") as stream:
        prefix = BytesIO(b"".join(islice(stream, len(DEVELOPMENT_IDS) + 1)))
    membership = pd.read_csv(prefix, index_col="cycle_id")
    if not membership.index.equals(DEVELOPMENT_IDS) or not membership.subset.eq("development").all():
        raise ValueError("Unexpected development split membership")
    regimes = profile[list(REGIME_COLUMNS)].astype(str).agg("/".join, axis=1).rename("regime_id")
    pd.testing.assert_series_equal(membership.regime_id, regimes)
    pd.testing.assert_series_equal(membership.series_id, series_ids(profile))
    archived = pd.read_csv(RESULTS_DIR / "data_analysis/condition_series.csv", index_col="series_id")
    pd.testing.assert_frame_equal(describe_series(profile), archived)
    return pd.DataFrame({"y_true": profile[TARGET], "regime_id": regimes})


def sensor_figure(uncertainty, output):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    scores = uncertainty.loc[uncertainty.metric.eq("macro_f1")]
    figure = Figure(figsize=(11.5, 7.3))
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    figure.subplots_adjust(left=.068, right=.855, top=.755, bottom=.115, wspace=.51)
    ink = "#142D3B"
    figure.text(.02, .94, "Диагностика утечки при потере сигнала и исключении датчика",
                color=ink, fontsize=17, weight="semibold")
    figure.text(.02, .902, "Разведочные результаты на блоках разработки A и B",
                color="#45565E", fontsize=12)
    styles = [("A", "#1C5D79", "o", -.14), ("B", "#AE471D", "D", .14)]
    handles = [Line2D([], [], color=color, marker=marker, label=f"Блок {fold}", markersize=5)
               for fold, color, marker, _ in styles]
    margin = f"Ориентир для анализа чувствительности −{MARGIN:.2f}".replace(".", ",")
    handles.append(Line2D([], [], ls="--", color="#6D7880", label=margin))
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(.009, .888),
                  fontsize=11, frameon=False, ncol=3)
    y = np.arange(len(SENSORS))
    for ax, scenario, title in zip(axes, ("loss", "removal"),
                                   ("Потеря сигнала без переобучения", "Исключение с переобучением")):
        ax.set_title(title, x=.65, fontsize=13, color=ink, weight="semibold", pad=22)
        ax.set_yticks(y, SENSORS)
        ax.set_ylim(len(y) - .5, -.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−")))
        ax.grid(axis="y", color="#E6EAED", linewidth=.7)
        ax.axvline(0, color="#8998A1", lw=1)
        ax.axvline(-MARGIN, color="#6D7880", ls="--", lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, labelsize=10, pad=5)
        for column, (fold, color, marker, offset) in enumerate(styles):
            block = scores.loc[scores.scenario.eq(scenario) & scores.fold.eq(fold)]
            data = block.set_index("sensor").loc[list(SENSORS)]
            ax.hlines(y + offset, data.ci_low, data.ci_high, color=color, lw=1.6)
            ax.scatter(data.delta, y + offset, marker=marker, s=22, color=color, zorder=3)
            # Aligned numbers distinguish small changes near zero on the shared scale.
            x = 1.115 + .21 * column
            ax.text(x, 1.01, fold, transform=ax.transAxes, ha="center", color=color, weight="bold")
            for position, delta in enumerate(data.delta):
                label = f"{delta:+.3f}" if delta else f"{delta:.3f}"
                ax.text(x, position, label.replace(".", ",").replace("-", "−"),
                        transform=ax.get_yaxis_transform(), ha="center", va="center", color=color, fontsize=10)
    figure.text(.5, .053, "Изменение macro-F1 относительно полной модели (seed 42) и 95%-й интервал по режимам",
                ha="center", color=ink, fontsize=11)
    figure.text(.5, .021, "PS — давление, FS — расход, EPS — электрическая мощность, "
                "TS — температура, VS — виброскорость", ha="center", color="#45565E", fontsize=11)
    figure.savefig(output, dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="Fit the 240 prespecified development forests")
    mode.add_argument("--from-predictions", type=Path, metavar="CSV", help="Use saved predictions only")
    parser.add_argument("--output", type=Path, required=True, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new directory in an existing parent directory")
    reference = saved_comparison()
    # Publish the directory only after validating the complete experiment and rendering its outputs.
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "results"
        tables = root / "sensor_loss"
        tables.mkdir(parents=True)
        (root / "figures").mkdir()
        source = args.from_predictions
        if args.run:
            metadata = development_metadata()
            features = controlled_features(verify_formulas=True).loc[:, FROZEN_FEATURES]
            pairs = paired_predictions(features, metadata, reference)
            source = tables / "predictions.csv"
            pairs.to_csv(source, index=False, lineterminator="\n")
        pairs = pd.read_csv(source)
        metrics, uncertainty = summarize_pairs(pairs, reference)
        metrics.to_csv(tables / "metrics.csv", index=False, lineterminator="\n", na_rep="NA")
        uncertainty.to_csv(tables / "uncertainty.csv", index=False, lineterminator="\n", na_rep="NA")
        sensor_figure(uncertainty, root / "figures/sensor_loss.png")
        root.rename(args.output)
    print(f"Verified {len(reference)} frozen reference rows and {len(pairs)} paired predictions.")
    print(f"Saved {len(metrics)} metric rows and {len(uncertainty)} uncertainty rows in {args.output}.")


if __name__ == "__main__":
    main()

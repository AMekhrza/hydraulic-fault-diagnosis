from pathlib import Path
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd

from .metadata import CHANNELS, CYCLE_SECONDS, N_CYCLES, PROFILE_LEVELS, TARGET, Channel
from .source import ARCHIVE_NAME, verify_source


def read_matrix(
    path: Path, n_rows: int, n_columns: int, selected_rows: pd.Index | None = None
) -> np.ndarray:
    """Read a tab-delimited matrix, optionally exposing only selected cycle IDs."""
    skip_row = None
    if selected_rows is not None:
        if (
            selected_rows.empty
            or not selected_rows.is_unique
            or not selected_rows.is_monotonic_increasing
            or selected_rows.min() < 1
            or selected_rows.max() > n_rows
        ):
            raise ValueError("Selected cycle IDs must be nonempty, unique, sorted and within the file")
        selected_offsets = set(selected_rows - 1)

        def skip_row(offset: int) -> bool:
            return offset not in selected_offsets

    try:
        with catch_warnings():
            simplefilter("error", pd.errors.ParserWarning)
            frame = pd.read_csv(
                path, sep="\t", header=None, dtype=np.float64, index_col=False,
                skip_blank_lines=False, skiprows=skip_row,
            )
    except (ValueError, pd.errors.ParserWarning) as error:
        raise ValueError(f"{path.name}: could not read numeric tab-separated rows ({error})") from error

    matrix = frame.to_numpy(copy=False)
    expected_shape = (n_rows if selected_rows is None else len(selected_rows), n_columns)
    if matrix.shape != expected_shape:
        raise ValueError(f"{path.name}: expected shape {expected_shape}, got {matrix.shape}")
    missing = int(np.isnan(matrix).sum())
    infinite = int(np.isinf(matrix).sum())
    if missing or infinite:
        raise ValueError(f"{path.name}: {missing} missing and {infinite} infinite values")
    return matrix


def load_profile(raw_dir: Path, n_cycles: int = N_CYCLES) -> pd.DataFrame:
    values = read_matrix(raw_dir / "profile.txt", n_cycles, len(PROFILE_LEVELS))
    for index, (name, levels) in enumerate(PROFILE_LEVELS.items()):
        invalid = np.setdiff1d(values[:, index], levels)
        if invalid.size:
            raise ValueError(f"profile.txt: invalid {name} labels {invalid.tolist()}")
    return pd.DataFrame(
        values.astype(np.int64), columns=list(PROFILE_LEVELS),
        index=pd.RangeIndex(1, n_cycles + 1, name="cycle_id"),
    )


def pump_target(profile: pd.DataFrame) -> pd.Series:
    return profile[TARGET]


def load_channel(
    raw_dir: Path, channel: Channel, selected_rows: pd.Index | None = None,
    n_cycles: int = N_CYCLES,
) -> np.ndarray:
    return read_matrix(raw_dir / f"{channel.name}.txt", n_cycles, channel.samples_per_cycle, selected_rows)


def validate_dataset(raw_dir: Path) -> dict:
    source = verify_source(raw_dir)
    profile = load_profile(raw_dir)
    channels = {}
    for channel in CHANNELS:
        rows, samples = load_channel(raw_dir, channel).shape
        channels[channel.name] = {
            "cycles": rows, "samples_per_cycle": samples, "sampling_hz": channel.frequency_hz,
            "missing": 0, "infinite": 0, "unit": channel.unit, "kind": channel.kind,
        }
    return {
        "source_url": source["url"], "archive_sha256": source["sha256"][ARCHIVE_NAME],
        "profile_sha256": source["sha256"]["profile.txt"], "cycles": len(profile),
        "cycle_duration_seconds": CYCLE_SECONDS, "channels": channels,
        "samples_per_cycle": sum(channel.samples_per_cycle for channel in CHANNELS),
        "profile_shape": list(profile.shape), "profile_missing": 0, "profile_infinite": 0,
    }

from io import BytesIO
from itertools import islice
from pathlib import Path
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd

from .metadata import CHANNELS, CYCLE_SECONDS, DEVELOPMENT_END, N_CYCLES, PROFILE_LEVELS, TARGET, Channel
from .source import ARCHIVE_NAME, verify_source


def validate_cycle_ids(ids: pd.Index, last: int) -> None:
    if (ids.empty or not pd.api.types.is_integer_dtype(ids.dtype) or ids.hasnans
            or not ids.is_unique or not ids.is_monotonic_increasing
            or ids[0] < 1 or ids[-1] > last):
        raise ValueError(f"Selected cycle IDs must be nonempty, integral, unique, sorted and within 1..{last}")


def read_matrix(
    path: Path, n_rows: int, n_columns: int, selected_rows: pd.Index | None = None
) -> np.ndarray:
    """Read a tab-delimited matrix, optionally exposing only selected cycle IDs."""
    source = path
    if selected_rows is not None:
        validate_cycle_ids(selected_rows, n_rows)
        selected_ids = set(selected_rows)
        source = BytesIO()
        with path.open("rb") as stream:
            prefix = islice(stream, int(selected_rows[-1]))
            source.writelines(line for i, line in enumerate(prefix, 1) if i in selected_ids)
        source.seek(0)

    try:
        with catch_warnings():
            simplefilter("error", pd.errors.ParserWarning)
            frame = pd.read_csv(
                source, sep="\t", header=None, dtype=np.float64, index_col=False,
                skip_blank_lines=False,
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
    row_limit = n_cycles if selected_rows is None else min(n_cycles, DEVELOPMENT_END)
    return read_matrix(raw_dir / f"{channel.name}.txt", row_limit, channel.samples_per_cycle, selected_rows)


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

from hydraulic_data.metadata import RAW_DIR, RESULTS_DIR
from hydraulic_data.splits import write_split


def main() -> None:
    split_dir = RESULTS_DIR / "splits"
    try:
        definition = write_split(RAW_DIR, split_dir)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not define evaluation split: {error}") from error
    print(f"Selected {definition['method']}: {definition['selected_coverage']}")
    print(f"Saved evaluation split to {split_dir}")


if __name__ == "__main__":
    main()

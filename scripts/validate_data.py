import json

from hydraulic_data.dataset import validate_dataset
from hydraulic_data.metadata import RAW_DIR, RESULTS_DIR


def main() -> None:
    try:
        report = validate_dataset(RAW_DIR)
        directory = RESULTS_DIR / "data_analysis"
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / "data_validation.json"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Dataset validation failed: {error}") from error
    print(f"Validated {report['cycles']} cycles and {len(report['channels'])} channels: {output}")


if __name__ == "__main__":
    main()

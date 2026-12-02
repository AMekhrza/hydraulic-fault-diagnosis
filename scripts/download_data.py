from zipfile import BadZipFile

from hydraulic_data.metadata import RAW_DIR
from hydraulic_data.source import download_dataset


def main() -> None:
    try:
        downloaded = download_dataset(RAW_DIR)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        raise SystemExit(f"Dataset acquisition failed: {error}") from error
    status = "Downloaded and extracted" if downloaded else "Verified existing copy"
    print(f"{status}: {RAW_DIR}")


if __name__ == "__main__":
    main()

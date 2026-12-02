import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .metadata import DATA_FILES, SOURCE_URL

ARCHIVE_NAME = "uci_447.zip"
MANIFEST_NAME = "source.json"
DOCUMENTATION = ("description.txt", "documentation.txt")
SOURCE_FILES = (*DATA_FILES, *DOCUMENTATION)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source(raw_dir: Path) -> dict:
    manifest = json.loads((raw_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    hashes = manifest["sha256"]
    if manifest["url"] != SOURCE_URL or set(hashes) != {ARCHIVE_NAME, *SOURCE_FILES}:
        raise ValueError("Source manifest does not match the UCI file inventory")
    for name, expected in hashes.items():
        if sha256(raw_dir / name) != expected:
            raise ValueError(f"SHA-256 mismatch: {raw_dir / name}")
    return manifest


def extract_source(archive: ZipFile, directory: Path) -> None:
    members = {}
    for member in archive.infolist():
        name = PurePosixPath(member.filename.replace("\\", "/")).name
        if not member.is_dir() and name in SOURCE_FILES:
            if name in members:
                raise ValueError(f"Duplicate source file in archive: {name}")
            members[name] = member
    missing = set(SOURCE_FILES) - members.keys()
    if missing:
        raise ValueError(f"Missing source files in UCI archive: {', '.join(sorted(missing))}")
    for name, member in members.items():
        with archive.open(member) as source, (directory / name).open("wb") as target:
            shutil.copyfileobj(source, target)


def download_dataset(raw_dir: Path) -> bool:
    """Download once and return whether a new local copy was created."""
    if raw_dir.exists():
        verify_source(raw_dir)
        return False

    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=raw_dir.parent) as temporary:
        stage = Path(temporary) / "raw"
        stage.mkdir()
        archive_path = stage / ARCHIVE_NAME
        request = Request(SOURCE_URL, headers={"User-Agent": "Project_PP hydraulic research"})
        with urlopen(request, timeout=60) as response, archive_path.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        with ZipFile(archive_path) as archive:
            extract_source(archive, stage)

        manifest = {
            "url": SOURCE_URL,
            "sha256": {name: sha256(stage / name) for name in (ARCHIVE_NAME, *SOURCE_FILES)},
        }
        (stage / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(raw_dir)
        except OSError:
            if not raw_dir.exists():
                raise
            verify_source(raw_dir)
            return False
    return True

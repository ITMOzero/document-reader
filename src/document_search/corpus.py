"""Fetch the Russian Pro Git sources for chapters 1–3."""

from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

REVISION = "79a75ed52f39247873bf2d8ffd7ed08706487755"
BASE_URL = f"https://raw.githubusercontent.com/progit/progit2-ru/{REVISION}"
MANIFEST = Path(__file__).with_name("progit.sha256")
RAW_DIR = Path("data/raw/progit")


def _fetch(name: str) -> bytes:
    try:
        with urlopen(f"{BASE_URL}/{name}", timeout=30) as response:
            return response.read()
    except (OSError, HTTPException) as error:
        raise OSError(f"Could not download {name}: {error}") from error


def download_corpus(output_dir: Path, *, offline: bool = False) -> int:
    """Verify cached files and fetch missing ones. Return the number of verified files."""
    entries = MANIFEST.read_text(encoding="ascii").splitlines()
    for entry in entries:
        expected, name = entry.split(maxsplit=1)
        path = output_dir / name
        if path.exists():
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {path}. Move it aside and retry.")
            continue

        if offline:
            raise FileNotFoundError(f"Missing {path}. Run download without --offline.")

        data = _fetch(name)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for downloaded file {name}.")

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(data)

    return len(entries)

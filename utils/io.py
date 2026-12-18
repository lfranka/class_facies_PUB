"""File helpers: checksums, JSON files and run folders that are never overwritten."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

HASH_CHUNK_BYTES = 1024 * 1024  # read 1 MiB at a time so large files fit in memory
TIMESTAMP_FORMAT = "%Y-%m-%d_%H%M%S"


def compute_file_hash(path: Path, algorithm: str = "sha256") -> str:
    """Compute the checksum of a file.

    Parameters
    ----------
    path : Path
        File to hash.
    algorithm : str
        Any algorithm name accepted by ``hashlib.new``, e.g. "md5" or "sha256".

    Returns
    -------
    str
        Hexadecimal digest.
    """
    hasher = hashlib.new(algorithm)
    with open(path, "rb") as file:
        chunk = file.read(HASH_CHUNK_BYTES)
        while chunk:
            hasher.update(chunk)
            chunk = file.read(HASH_CHUNK_BYTES)
    return hasher.hexdigest()


def save_json(data: dict, path: Path) -> None:
    """Save a dictionary as JSON, refusing to overwrite an existing file.

    Parameters
    ----------
    data : dict
        JSON-serializable dictionary.
    path : Path
        Destination file.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; results are never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        json.dump(data, file, indent=2)


def load_json(path: Path) -> dict:
    """Load a JSON file.

    Parameters
    ----------
    path : Path
        JSON file.

    Returns
    -------
    dict
        File contents.
    """
    with open(path) as file:
        return json.load(file)


def save_json_or_verify(data: dict, path: Path) -> None:
    """Save a JSON file, or check that an existing one has the same contents.

    Derived data files (split, normalization, checksums) are rebuilt every time
    the data notebook runs; this keeps "Restart & Run All" working without ever
    overwriting a file whose contents changed.

    Parameters
    ----------
    data : dict
        JSON-serializable dictionary.
    path : Path
        Destination file.
    """
    path = Path(path)
    if not path.exists():
        save_json(data, path)
        print(f"Saved {path}")
        return
    # the JSON round trip turns tuples into lists, as in the saved file
    new_contents = json.loads(json.dumps(data))
    if load_json(path) != new_contents:
        raise ValueError(
            f"{path} exists with different contents. It was not overwritten; "
            "delete it by hand only if the change is intended."
        )
    print(f"Verified {path} (unchanged)")


def make_run_dir(base_dir: Path, run_label: str) -> Path:
    """Create a new, timestamped folder for the outputs of one notebook run.

    Parameters
    ----------
    base_dir : Path
        Experiment folder, e.g. ``results/02_unet``.
    run_label : str
        Short label appended to the timestamp, e.g. "seed0".

    Returns
    -------
    Path
        The new folder ``<base_dir>/<YYYY-MM-DD_HHMMSS>_<run_label>``.
    """
    timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    run_dir = Path(base_dir) / f"{timestamp}_{run_label}"
    # exist_ok=False: a second run never writes into an earlier run's folder
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir

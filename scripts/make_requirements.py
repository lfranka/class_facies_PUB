"""Write requirements.txt from the pip section of environment.yml.

Keeps a single source of versions. Run from the project root:
    python scripts/make_requirements.py
"""

from pathlib import Path

ENVIRONMENT_PATH = Path("environment.yml")
REQUIREMENTS_PATH = Path("requirements.txt")

HEADER = """\
# Generated from environment.yml by scripts/make_requirements.py; do not edit by hand.
# Python 3.11. CPU install:
#   pip install -r requirements.txt
# NVIDIA GPU: replace "cpu" by the CUDA variant (cu118, cu126 or cu128) in the
# index URL and in the torch version below, or use install_env.sh --cuda <variant>.
"""


def read_pip_entries(environment_path: Path) -> list[str]:
    """Return the entries listed under "- pip:" in a conda environment file.

    Parameters
    ----------
    environment_path : Path
        The environment.yml file.

    Returns
    -------
    list[str]
        One pip requirement (or pip option) per item, comments removed.
    """
    entries = []
    inside_pip_section = False
    for line in environment_path.read_text().splitlines():
        stripped = line.strip()
        if stripped == "- pip:":
            inside_pip_section = True
            continue
        if not inside_pip_section or not stripped.startswith("- "):
            continue
        entry = stripped[2:].split("#")[0].strip()
        if entry:
            entries.append(entry)
    return entries


def main() -> None:
    """Write requirements.txt."""
    entries = read_pip_entries(ENVIRONMENT_PATH)
    REQUIREMENTS_PATH.write_text(HEADER + "\n".join(entries) + "\n")
    print(f"Wrote {REQUIREMENTS_PATH} ({len(entries)} lines)")


main()

"""Small helpers to build Jupyter notebooks cell by cell with nbformat."""

import sys
from pathlib import Path
from textwrap import dedent

import nbformat

KERNEL_NAME = "facies-xai"
KERNEL_DISPLAY_NAME = "Python (facies-xai: facies-xai)"


def markdown_cell(text: str) -> nbformat.NotebookNode:
    """Create a markdown cell from an indented triple-quoted string.

    Parameters
    ----------
    text : str
        Markdown source.

    Returns
    -------
    nbformat.NotebookNode
        The cell.
    """
    return nbformat.v4.new_markdown_cell(dedent(text).strip())


def code_cell(code: str) -> nbformat.NotebookNode:
    """Create a code cell from an indented triple-quoted string.

    Parameters
    ----------
    code : str
        Python source.

    Returns
    -------
    nbformat.NotebookNode
        The cell.
    """
    return nbformat.v4.new_code_cell(dedent(code).strip())


def write_notebook(cells: list, path: Path) -> None:
    """Write the cells to a notebook file that uses the project kernel.

    An existing notebook (which may hold outputs of a run) is only replaced
    when the script is called with ``--overwrite``.

    Parameters
    ----------
    cells : list
        Cells in order.
    path : Path
        Destination .ipynb file.
    """
    path = Path(path)
    if path.exists() and "--overwrite" not in sys.argv:
        raise FileExistsError(f"{path} exists; run again with --overwrite to replace it.")
    notebook = nbformat.v4.new_notebook()
    notebook.cells = cells
    notebook.metadata["kernelspec"] = {
        "name": KERNEL_NAME,
        "display_name": KERNEL_DISPLAY_NAME,
        "language": "python",
    }
    notebook.metadata["language_info"] = {"name": "python"}
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Wrote {path} ({len(cells)} cells)")

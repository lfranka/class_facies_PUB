"""Execute a copy of 12_treino_poucos_rotulos.ipynb for one network.

Only the MODEL_NAME (and, with --quick, QUICK_RUN) constants of the copy are changed; the
notebook in the project root is never modified. The executed copy is saved in
`results/12_few_labels/executed_notebooks/` with a time stamp, so nothing is overwritten.

Run from the project root, in the facies-xai environment:
    python scripts/run_12_few_labels.py unet [--quick]
    python scripts/run_12_few_labels.py segformer [--quick]
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "12_treino_poucos_rotulos.ipynb"
OUTPUT_DIR = PROJECT_ROOT / "results" / "12_few_labels" / "executed_notebooks"
KERNEL_NAME = "facies-xai"
MODEL_LINE = 'MODEL_NAME = "segformer"  #'
QUICK_LINE = "QUICK_RUN = False"
MODEL_NAMES = ["unet", "segformer"]


def make_copy(model_name: str, quick: bool) -> nbformat.NotebookNode:
    """Read notebook 12 and set its MODEL_NAME and QUICK_RUN constants.

    Parameters
    ----------
    model_name : str
        "unet" or "segformer".
    quick : bool
        Run the quick check instead of the full experiment.

    Returns
    -------
    nbformat.NotebookNode
        Notebook copy with outputs cleared and the constants changed.
    """
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    n_changed = 0
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            if MODEL_LINE in cell.source and QUICK_LINE in cell.source:
                cell.source = cell.source.replace(MODEL_LINE, f'MODEL_NAME = "{model_name}"  #')
                if quick:
                    cell.source = cell.source.replace(QUICK_LINE, "QUICK_RUN = True")
                n_changed += 1
    if n_changed != 1:
        raise RuntimeError(f"Expected one constants cell in {NOTEBOOK_PATH}, found {n_changed}.")
    return notebook


def main() -> None:
    """Execute the copy for the network given on the command line."""
    model_name = sys.argv[1]
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{model_name}'; use one of {MODEL_NAMES}.")
    quick = "--quick" in sys.argv
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "quick_" if quick else ""
    output_path = OUTPUT_DIR / f"12_{tag}{model_name}_{time.strftime('%Y-%m-%d_%H%M%S')}.ipynb"

    notebook = make_copy(model_name, quick)
    client = NotebookClient(notebook, timeout=None, kernel_name=KERNEL_NAME,
                            resources={"metadata": {"path": str(PROJECT_ROOT)}})
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | start {model_name} (quick={quick})", flush=True)
    status = "done"
    try:
        client.execute()
    except CellExecutionError as error:
        print(error)
        status = "failed"
        output_path = output_path.with_name(output_path.stem + "_FAILED.ipynb")
    nbformat.write(notebook, output_path)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {model_name}: {status} | {output_path}", flush=True)


if __name__ == "__main__":
    main()

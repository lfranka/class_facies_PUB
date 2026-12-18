"""Execute a generated notebook with the project root as working directory.

Usage, from the project root:
    python scripts/execute_notebook.py 13_contrafactual_esticamento.ipynb            # full run, in place
    python scripts/execute_notebook.py 13_contrafactual_esticamento.ipynb --quick <copy.ipynb>
    python scripts/execute_notebook.py 13_contrafactual_esticamento.ipynb --output <copy.ipynb>  # full run, copy

The full run writes the outputs into the notebook itself (it was just generated, so no earlier
outputs are lost). With --quick, the constant ``QUICK_RUN = False`` is set to True and the
executed copy is written to the given path; the notebook in the project root is not touched.
With --output, the full run is written to the given path instead of the notebook itself (for
an early run on partial inputs, so the final run can still go in place).
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KERNEL_NAME = "facies-xai"
QUICK_LINE = "QUICK_RUN = False"


def main() -> None:
    """Execute the notebook named on the command line."""
    notebook_path = PROJECT_ROOT / sys.argv[1]
    quick = "--quick" in sys.argv
    notebook = nbformat.read(notebook_path, as_version=4)
    if quick:
        output_path = Path(sys.argv[sys.argv.index("--quick") + 1])
        n_changed = 0
        for cell in notebook.cells:
            if cell.cell_type == "code" and QUICK_LINE in cell.source:
                cell.source = cell.source.replace(QUICK_LINE, "QUICK_RUN = True")
                n_changed += 1
        if n_changed != 1:
            raise RuntimeError(f"Expected one '{QUICK_LINE}' line in {notebook_path}, found {n_changed}.")
    elif "--output" in sys.argv:
        output_path = Path(sys.argv[sys.argv.index("--output") + 1])
    else:
        output_path = notebook_path

    client = NotebookClient(notebook, timeout=None, kernel_name=KERNEL_NAME,
                            resources={"metadata": {"path": str(PROJECT_ROOT)}})
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | start {notebook_path.name} (quick={quick})", flush=True)
    status = "done"
    try:
        client.execute()
    except CellExecutionError as error:
        print(error)
        status = "failed"
    nbformat.write(notebook, output_path)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {notebook_path.name}: {status} | {output_path}", flush=True)
    if status == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()

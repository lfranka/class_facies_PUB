"""Run the trainings of notebook 08 (benchmark protocol and its control).

For each job the generated notebook 08_treino_protocolo_benchmark.ipynb is read, only its
MODEL_NAME, TRAIN_INLINES, SEED and ROTATION_DEGREES constants are changed, and the copy is executed with the
project root as working directory. Executed copies go to
results/08_benchmark_protocol/executed_notebooks/; a job whose checkpoint exists is
skipped, and a failed job does not stop the following ones.

Run from the project root, in the facies-xai environment:
    python scripts/run_benchmark_protocol.py
"""

import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "08_treino_protocolo_benchmark.ipynb"
OUTPUT_DIR = PROJECT_ROOT / "results" / "08_benchmark_protocol" / "executed_notebooks"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
KERNEL_NAME = "facies-xai"

MODEL_LINE = 'MODEL_NAME = "unet"  #'
RANGE_LINE = 'TRAIN_INLINES = "all"  #'
SEED_LINE = "\nSEED = 0\n"
ROTATION_LINE = "ROTATION_DEGREES = 0  #"
REFERENCE_ROTATION_DEGREES = 10  # random rotation of the reference benchmark (Alaudah et al., 2019)

# (model, training inlines, seed, rotation degrees): seed 0 of the benchmark protocol and of
# the control, then seeds 1-4 of the benchmark protocol, one seed of both networks at a time,
# then seed 0 of the benchmark protocol with the reference rotation (added 2026-12-04)
JOBS = [
    ("unet", "all", 0, 0),
    ("segformer", "all", 0, 0),
    ("unet", "block", 0, 0),
    ("segformer", "block", 0, 0),
]
for extra_seed in [1, 2, 3, 4]:
    JOBS.append(("unet", "all", extra_seed, 0))
    JOBS.append(("segformer", "all", extra_seed, 0))
JOBS.append(("segformer", "all", 0, REFERENCE_ROTATION_DEGREES))
JOBS.append(("unet", "all", 0, REFERENCE_ROTATION_DEGREES))


def make_job_copy(model_name: str, train_inlines: str, seed: int, rotation_degrees: int) -> nbformat.NotebookNode:
    """Read notebook 08 and set its MODEL_NAME, TRAIN_INLINES, SEED and ROTATION_DEGREES constants.

    Parameters
    ----------
    model_name : str
        "unet" or "segformer".
    train_inlines : str
        "all" or "block".
    seed : int
        Random seed of the run.
    rotation_degrees : int
        Largest rotation angle of the augmentation (0 = no rotation).

    Returns
    -------
    nbformat.NotebookNode
        Notebook copy with outputs cleared and the four constants changed.
    """
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    n_changed = 0
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            if (MODEL_LINE in cell.source and RANGE_LINE in cell.source and SEED_LINE in cell.source
                    and ROTATION_LINE in cell.source):
                cell.source = cell.source.replace(MODEL_LINE, f'MODEL_NAME = "{model_name}"  #')
                cell.source = cell.source.replace(RANGE_LINE, f'TRAIN_INLINES = "{train_inlines}"  #')
                cell.source = cell.source.replace(SEED_LINE, f"\nSEED = {seed}\n")
                cell.source = cell.source.replace(ROTATION_LINE, f"ROTATION_DEGREES = {rotation_degrees}  #")
                n_changed += 1
    if n_changed != 1:
        raise RuntimeError(f"Expected one constants cell in {NOTEBOOK_PATH}, found {n_changed}.")
    return notebook


def run_job(model_name: str, train_inlines: str, seed: int, rotation_degrees: int) -> str:
    """Execute one copy of notebook 08 and save the executed copy.

    Parameters
    ----------
    model_name : str
        "unet" or "segformer".
    train_inlines : str
        "all" or "block".
    seed : int
        Random seed of the run.
    rotation_degrees : int
        Largest rotation angle of the augmentation (0 = no rotation).

    Returns
    -------
    str
        "skipped", "done" or "failed".
    """
    rotation_tag = ""
    if rotation_degrees > 0:
        rotation_tag = "_rotation"
    run_name = f"{model_name}_{train_inlines}_last{rotation_tag}_seed{seed}"
    if (CHECKPOINT_DIR / f"{run_name}.pt").exists():
        return "skipped"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"08_{run_name}.ipynb"
    if output_path.exists():
        # never overwrite an executed notebook
        return "skipped"

    notebook = make_job_copy(model_name, train_inlines, seed, rotation_degrees)
    client = NotebookClient(notebook, timeout=None, kernel_name=KERNEL_NAME,
                            resources={"metadata": {"path": str(PROJECT_ROOT)}})
    status = "done"
    try:
        client.execute()
    except CellExecutionError as error:
        print(error)
        status = "failed"
        # time stamp: a retried job never overwrites the notebook of an earlier failure
        failed_name = f"08_{run_name}_FAILED_{time.strftime('%Y-%m-%d_%H%M%S')}.ipynb"
        output_path = OUTPUT_DIR / failed_name
    nbformat.write(notebook, output_path)
    print(f"  executed notebook: {output_path.relative_to(PROJECT_ROOT)}")
    return status


def main() -> None:
    """Run every job in JOBS, one after the other."""
    for model_name, train_inlines, seed, rotation_degrees in JOBS:
        job_label = f"{model_name} {train_inlines} seed {seed} rotation {rotation_degrees}"
        start = time.time()
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {job_label} ...", flush=True)
        status = run_job(model_name, train_inlines, seed, rotation_degrees)
        minutes = (time.time() - start) / 60
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {job_label}: {status} in {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()

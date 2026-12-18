"""Train the remaining seeds by executing copies of the training notebooks.

For each job, the generated notebook (02 or 06) is read, only its SEED,
SPLIT_MODE and ROTATION_DEGREES constants are changed, and the copy is executed
with the project root as working directory. The executed copy is saved in
`<results dir>/executed_notebooks/`; the notebooks in the project root (seed 0)
are never modified. A job whose checkpoint already exists is skipped, and a
failed job does not stop the following ones.

Run from the project root, in the facies-xai environment:
    python scripts/run_training_seeds.py
"""

import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
KERNEL_NAME = "facies-xai"

SEED_LINE = "SEED = 0  # protocol seeds"
SPLIT_LINE = 'SPLIT_MODE = "block"  #'
ROTATION_LINE = "ROTATION_DEGREES = 0  #"
REFERENCE_ROTATION_DEGREES = 10  # random rotation of the reference benchmark (Alaudah et al., 2019)

# (notebook, results dir, model name, seed, split mode, rotation degrees); SegFormer first
# because it is faster. Seed 0 of the main protocol is notebooks 02 and 06 themselves.
JOBS = [
    ("06_treino_segformer.ipynb", "results/06_segformer", "segformer", 1, "block", 0),
    ("06_treino_segformer.ipynb", "results/06_segformer", "segformer", 2, "block", 0),
    ("06_treino_segformer.ipynb", "results/06_segformer", "segformer", 3, "block", 0),
    ("06_treino_segformer.ipynb", "results/06_segformer", "segformer", 4, "block", 0),
    ("02_treino_unet.ipynb", "results/02_unet", "unet", 1, "block", 0),
    ("02_treino_unet.ipynb", "results/02_unet", "unet", 2, "block", 0),
    ("02_treino_unet.ipynb", "results/02_unet", "unet", 3, "block", 0),
    ("02_treino_unet.ipynb", "results/02_unet", "unet", 4, "block", 0),
    ("02_treino_unet.ipynb", "results/02_unet", "unet", 0, "random", 0),
]
# rotation variant (added 2026-12-04): five seeds per network, one seed of both networks at a time
for rotation_seed in [0, 1, 2, 3, 4]:
    JOBS.append(("06_treino_segformer.ipynb", "results/06_segformer", "segformer", rotation_seed, "block",
                 REFERENCE_ROTATION_DEGREES))
    JOBS.append(("02_treino_unet.ipynb", "results/02_unet", "unet", rotation_seed, "block",
                 REFERENCE_ROTATION_DEGREES))


def variant_name(split_mode: str, rotation_degrees: int) -> str:
    """Return the part of the file names that identifies the training variant.

    Parameters
    ----------
    split_mode : str
        "block" or "random".
    rotation_degrees : int
        Largest rotation angle of the augmentation (0 = no rotation).

    Returns
    -------
    str
        "" for the main protocol, otherwise "_random" and/or "_rotation".
    """
    name = ""
    if split_mode == "random":
        name += "_random"
    if rotation_degrees > 0:
        name += "_rotation"
    return name


def checkpoint_path(model_name: str, seed: int, split_mode: str, rotation_degrees: int) -> Path:
    """Return the checkpoint path the training notebook writes for one job.

    Parameters
    ----------
    model_name : str
        "unet" or "segformer".
    seed : int
        Protocol seed.
    split_mode : str
        "block" or "random".
    rotation_degrees : int
        Largest rotation angle of the augmentation (0 = no rotation).

    Returns
    -------
    Path
        Path of the checkpoint file.
    """
    return CHECKPOINT_DIR / f"{model_name}{variant_name(split_mode, rotation_degrees)}_seed{seed}.pt"


def make_seed_copy(notebook_path: Path, seed: int, split_mode: str, rotation_degrees: int) -> nbformat.NotebookNode:
    """Read a training notebook and set its SEED, SPLIT_MODE and ROTATION_DEGREES constants.

    Parameters
    ----------
    notebook_path : Path
        Generated training notebook (seed 0, block split, no rotation).
    seed : int
        Seed written into the copy.
    split_mode : str
        Split mode written into the copy.
    rotation_degrees : int
        Largest rotation angle written into the copy.

    Returns
    -------
    nbformat.NotebookNode
        Notebook copy with outputs cleared and the three constants changed.
    """
    notebook = nbformat.read(notebook_path, as_version=4)
    n_changed = 0
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            if SEED_LINE in cell.source and SPLIT_LINE in cell.source and ROTATION_LINE in cell.source:
                cell.source = cell.source.replace(SEED_LINE, f"SEED = {seed}  # protocol seeds")
                cell.source = cell.source.replace(SPLIT_LINE, f'SPLIT_MODE = "{split_mode}"  #')
                cell.source = cell.source.replace(ROTATION_LINE, f"ROTATION_DEGREES = {rotation_degrees}  #")
                n_changed += 1
    if n_changed != 1:
        raise RuntimeError(f"Expected one constants cell in {notebook_path}, found {n_changed}.")
    return notebook


def run_job(notebook_name: str, results_dir: str, model_name: str, seed: int, split_mode: str,
            rotation_degrees: int) -> str:
    """Execute one seed copy of a training notebook and save the executed copy.

    Parameters
    ----------
    notebook_name : str
        File name of the generated training notebook.
    results_dir : str
        Results folder of the model, relative to the project root.
    model_name : str
        "unet" or "segformer".
    seed : int
        Protocol seed.
    split_mode : str
        "block" or "random".
    rotation_degrees : int
        Largest rotation angle of the augmentation (0 = no rotation).

    Returns
    -------
    str
        "skipped", "done" or "failed".
    """
    if checkpoint_path(model_name, seed, split_mode, rotation_degrees).exists():
        return "skipped"
    output_dir = PROJECT_ROOT / results_dir / "executed_notebooks"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(notebook_name).stem
    rotation_tag = ""
    if rotation_degrees > 0:
        rotation_tag = "_rotation"
    run_name = f"{stem}_{split_mode}{rotation_tag}_seed{seed}"
    output_path = output_dir / f"{run_name}.ipynb"
    if output_path.exists():
        # never overwrite an executed notebook; keep the old one and skip
        return "skipped"

    notebook = make_seed_copy(PROJECT_ROOT / notebook_name, seed, split_mode, rotation_degrees)
    client = NotebookClient(notebook, timeout=None, kernel_name=KERNEL_NAME,
                            resources={"metadata": {"path": str(PROJECT_ROOT)}})
    status = "done"
    try:
        client.execute()
    except CellExecutionError as error:
        print(error)
        status = "failed"
        # time stamp: a retried job never overwrites the notebook of an earlier failure
        output_path = output_dir / f"{run_name}_FAILED_{time.strftime('%Y-%m-%d_%H%M%S')}.ipynb"
    nbformat.write(notebook, output_path)
    print(f"  executed notebook: {output_path.relative_to(PROJECT_ROOT)}")
    return status


def main() -> None:
    """Run every job in JOBS, one after the other."""
    for job in JOBS:
        notebook_name, results_dir, model_name, seed, split_mode, rotation_degrees = job
        job_label = f"{model_name} seed {seed} ({split_mode}, rotation {rotation_degrees})"
        start = time.time()
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {job_label} ...", flush=True)
        status = run_job(notebook_name, results_dir, model_name, seed, split_mode, rotation_degrees)
        minutes = (time.time() - start) / 60
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {job_label}: {status} in {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()

"""Score the reference model of Alaudah et al. (2019) with this project's metrics.

The official test script prints only the result over both test sets and both
directions. This script predicts every inline and crossline of test 1 and test 2
with the trained reference model (same preprocessing as the official loader: the
training mean 0.000941 is subtracted, no scaling) and reports the block metrics
per test set and per direction, as notebook 07 does for our models.

Run from the project root in the facies-ref environment, after
scripts/run_reference_benchmark.sh, giving its run folder:
    ~/miniconda3/envs/facies-ref/bin/python scripts/evaluate_reference_model.py \
        results/reference_alaudah/<run folder> ../facies_classification_benchmark
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from utils.data import CROSSLINE, INLINE  # noqa: E402
from utils.evaluation import predict_network_volume  # noqa: E402
from utils.io import save_json  # noqa: E402
from utils.metrics import confusion_matrix, summarize_metrics  # noqa: E402
from utils.plot import FACIES_NAMES  # noqa: E402

RAW_VOLUME_DIR = PROJECT_ROOT / "data" / "raw" / "f3_benchmark" / "data" / "test_once"
TEST_SETS = ["test1", "test2"]
DIRECTIONS = [INLINE, CROSSLINE]
N_CLASSES = 6
# Preprocessing of the official section_loader: subtract the training mean only
REFERENCE_NORMALIZATION = {"mean": 0.000941, "std": 1.0}
MODEL_LABEL = "Alaudah et al. (2019), section + aug + skip"


def load_reference_model(model_path: Path, benchmark_dir: Path, device: torch.device) -> torch.nn.Module:
    """Load the pickled reference model saved by the official training script.

    Parameters
    ----------
    model_path : Path
        The ``section_deconvnet_skip_model.pkl`` file.
    benchmark_dir : Path
        Clone of the official repository; its ``core`` package is needed to unpickle.
    device : torch.device
        Device for the model.

    Returns
    -------
    torch.nn.Module
        Model in evaluation mode.
    """
    sys.path.insert(0, str(benchmark_dir))
    # the file is a whole pickled model trained by us; weights_only=False is required for it
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()
    return model


def evaluate(model: torch.nn.Module, device: torch.device, predictions_dir: Path) -> list[dict]:
    """Predict both test sets in both directions and collect confusion matrices.

    Parameters
    ----------
    model : torch.nn.Module
        Reference model.
    device : torch.device
        Device of the model.
    predictions_dir : Path
        Folder for the predicted label volumes (uint8 .npy).

    Returns
    -------
    list[dict]
        One record per (set, direction) with "set", "direction", "confusion" and "seconds".
    """
    records = []
    for set_name in TEST_SETS:
        seismic = np.load(RAW_VOLUME_DIR / f"{set_name}_seismic.npy", mmap_mode="r")
        labels = np.load(RAW_VOLUME_DIR / f"{set_name}_labels.npy")
        for direction in DIRECTIONS:
            predicted, seconds = predict_network_volume(model, seismic, REFERENCE_NORMALIZATION, direction, device)
            np.save(predictions_dir / f"reference_{set_name}_{direction}.npy", predicted)
            matrix = confusion_matrix(predicted, labels, N_CLASSES)
            records.append({"set": set_name, "direction": direction, "confusion": matrix, "seconds": seconds})
            print(f"{set_name} {direction:9s} mIoU {summarize_metrics(matrix, FACIES_NAMES)['mIoU']:.4f} "
                  f"({seconds:.0f} s)")
    return records


def metrics_table(records: list[dict]) -> pd.DataFrame:
    """Block metrics per (set, direction), plus both sets and both directions together.

    Parameters
    ----------
    records : list[dict]
        Output of ``evaluate``.

    Returns
    -------
    pd.DataFrame
        One row per evaluation, all metrics of ``summarize_metrics``.
    """
    rows = []
    combined = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for record in records:
        row = {"model": MODEL_LABEL, "set": record["set"], "direction": record["direction"]}
        row.update(summarize_metrics(record["confusion"], FACIES_NAMES))
        rows.append(row)
        combined = combined + record["confusion"]
    # same pooling as the official section_test.py (each pixel counted once per direction)
    row = {"model": MODEL_LABEL, "set": "test1+test2", "direction": "both"}
    row.update(summarize_metrics(combined, FACIES_NAMES))
    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Evaluate the reference model of one run folder and save the tables next to its logs."""
    run_dir = Path(sys.argv[1])
    benchmark_dir = Path(sys.argv[2]).resolve()
    output_csv = run_dir / "our_metrics.csv"
    if output_csv.exists():
        raise FileExistsError(f"{output_csv} exists; results are never overwritten.")
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(exist_ok=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path((run_dir / "model_path.txt").read_text().strip())
    model = load_reference_model(model_path, benchmark_dir, device)
    records = evaluate(model, device, predictions_dir)

    table = metrics_table(records)
    table.to_csv(output_csv, index=False)
    confusion_records = []
    for record in records:
        confusion_records.append({"set": record["set"], "direction": record["direction"],
                                  "confusion": record["confusion"].tolist(), "seconds": record["seconds"]})
    save_json({"model": MODEL_LABEL, "model_path": str(model_path), "records": confusion_records},
              run_dir / "our_confusion_matrices.json")
    main_columns = ["set", "direction", "PA", "MCA", "FWIU", "mIoU", "F1 macro"]
    print(table[main_columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

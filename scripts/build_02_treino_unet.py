"""Build 02_treino_unet.ipynb: train the reference U-Net with one seed.

The cells come from the shared template in training_notebook.py.
Run from the project root:
    python scripts/build_02_treino_unet.py [--overwrite]
"""

from pathlib import Path

from nb_builder import write_notebook
from training_notebook import training_notebook_cells

NOTEBOOK_PATH = Path("02_treino_unet.ipynb")

SPEC = {
    "NUMBER": "02",
    "TITLE": "Reference U-Net: training with one seed",
    "MODEL_INTRO": (
        "Trains the standard U-Net (Ronneberger et al., 2015; base 64, 31 M parameters, trained\n"
        "from scratch) on whole inline and crossline sections, selects the epoch with the best\n"
        "validation mIoU and reports validation metrics per direction."
    ),
    "QUICK_TEXT": "U-Net base 16",
    "MODEL_IMPORT": "from models.unet import UNet",
    "MODEL_NAME": "unet",
    "RESULTS_DIR": "results/02_unet",
    "MODEL_SIZE_LINES": (
        "MODEL_SIZE = 64  # base channels of the standard U-Net (decision D2)\n"
        "QUICK_MODEL_SIZE = 16  # base channels in the CPU quick check"
    ),
    "LEARNING_RATE_LINES": (
        "LEARNING_RATE = 1e-3\n"
        "WARMUP_EPOCHS = 0"
    ),
    "BUILD_MODEL": "UNet(in_channels=1, n_classes=N_CLASSES, base_channels=model_size)",
    "MODEL_LABEL": 'f"U-Net base {model_size}"',
}

write_notebook(training_notebook_cells(SPEC), NOTEBOOK_PATH)

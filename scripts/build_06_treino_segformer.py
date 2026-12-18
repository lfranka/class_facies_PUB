"""Build 06_treino_segformer.ipynb: train SegFormer-B1 from scratch with one seed.

The cells come from the shared template in training_notebook.py, so everything
except the model and its learning rate is identical to 02_treino_unet.ipynb.
Run from the project root:
    python scripts/build_06_treino_segformer.py [--overwrite]
"""

from pathlib import Path

from nb_builder import write_notebook
from training_notebook import training_notebook_cells

NOTEBOOK_PATH = Path("06_treino_segformer.ipynb")

SPEC = {
    "NUMBER": "06",
    "TITLE": "SegFormer-B1: training with one seed",
    "MODEL_INTRO": (
        "Trains SegFormer-B1 (Xie et al., 2021; 13.7 M parameters) from scratch, without ImageNet\n"
        "pre-training, on whole inline and crossline sections. Its encoder uses efficient\n"
        "self-attention (keys at reduced resolution) and Mix-FFN layers, with no explicit\n"
        "positional encoding; the decoder predicts at 1/4 resolution and the logits are upsampled.\n"
        "\n"
        "**Learning rate (provisional).** Transformers trained from scratch usually need a lower\n"
        "learning rate and a short warm-up; 3e-4 with 2 warm-up epochs is a starting point until\n"
        "the learning rate of both networks is chosen on the validation block."
    ),
    "QUICK_TEXT": "SegFormer-B0",
    "MODEL_IMPORT": "from models.segformer import SegFormer",
    "MODEL_NAME": "segformer",
    "RESULTS_DIR": "results/06_segformer",
    "MODEL_SIZE_LINES": (
        'MODEL_SIZE = "b1"  # encoder size, closest SegFormer to the U-Net in parameters\n'
        'QUICK_MODEL_SIZE = "b0"  # smallest encoder, for the CPU quick check'
    ),
    "LEARNING_RATE_LINES": (
        "LEARNING_RATE = 3e-4  # provisional, see the introduction\n"
        "WARMUP_EPOCHS = 2  # provisional"
    ),
    "BUILD_MODEL": "SegFormer(in_channels=1, n_classes=N_CLASSES, variant=model_size)",
    "MODEL_LABEL": 'f"SegFormer-{model_size.upper()}"',
}

write_notebook(training_notebook_cells(SPEC), NOTEBOOK_PATH)

"""Build 08_treino_protocolo_benchmark.ipynb: training without validation, final epoch kept.

Trains the U-Net or the SegFormer-B1 like notebooks 02 and 06 (same model settings,
augmentation, loss and schedule), but without a validation block and keeping the weights
of the last epoch, as the reference benchmark does (Alaudah et al., 2019). Two training
ranges: all inlines 300-700 (benchmark protocol) or the usual block 350-700 (control).

Run from the project root:
    python scripts/build_08_treino_protocolo_benchmark.py [--overwrite]
The four (model, range) runs are executed by scripts/run_benchmark_protocol.py.
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("08_treino_protocolo_benchmark.ipynb")

cells = []

cells.append(markdown_cell("""
    # 08 - Training under the benchmark protocol: no validation, last epoch

    Notebooks 02 and 06 hold out inlines 300-349 (validation and gap) and keep the epoch with
    the best validation mIoU. The reference benchmark (Alaudah et al., 2019) trains on all
    inlines 300-700 until convergence. This notebook trains our networks the same way, to
    compare the protocols without changing the models:

    - `TRAIN_INLINES = "all"`: inlines 300-700 (indices 0-400), the benchmark protocol.
    - `TRAIN_INLINES = "block"`: inlines 350-700, the usual training block (control). It
      separates the effect of the extra inlines from the effect of not selecting the epoch.

    Convergence: 40 epochs with the cosine schedule of notebooks 02 and 06 (the learning rate
    ends close to zero); the final weights are kept. Model settings, augmentation (flip and
    noise), loss and normalization are those of notebooks 02 and 06. No validation and no test
    data are used here; the test evaluation is done once, in notebook 07.

    `ROTATION_DEGREES = 10` adds the random rotation of the reference benchmark, as in the
    rotation variant of notebooks 02 and 06 (checkpoints `<model>_<range>_last_rotation_seed<k>.pt`).
"""))

cells.append(markdown_cell("""
    ## Imports
"""))
cells.append(code_cell("""
    import platform
    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn

    from models.unet import count_parameters
    from utils.data import DIRECTIONS, INLINE, get_section, load_volume
    from utils.dataset import SectionDataset
    from utils.evaluation import build_network
    from utils.io import load_json, make_run_dir, save_json
    from utils.plot import apply_style, plot_training_loss, save_figure
    from utils.train import (fit_fixed_epochs, get_device, load_checkpoint, make_scheduler, overfit_check,
                             save_checkpoint, set_seed)

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
    `MODEL_NAME` and `TRAIN_INLINES` select the run; model settings are copied from
    notebooks 02 and 06.
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    TRAIN_SEISMIC_PATH = RAW_VOLUME_DIR / "train" / "train_seismic.npy"
    TRAIN_LABELS_PATH = RAW_VOLUME_DIR / "train" / "train_labels.npy"
    SPLIT_PATH = Path("data/processed/split.json")
    NORMALIZATION_PATH = Path("data/processed/normalization.json")
    CHECKPOINT_DIR = Path("checkpoints")
    RESULTS_BASE_DIR = Path("results/08_benchmark_protocol")

    MODEL_NAME = "unet"  # "unet" or "segformer"
    TRAIN_INLINES = "all"  # "all" (inlines 300-700) or "block" (inlines 350-700, control)
    SEED = 0
    N_CLASSES = 6

    # Settings of notebooks 02 (U-Net) and 06 (SegFormer-B1)
    MODEL_SETTINGS = {
        "unet": {"size": 64, "quick_size": 16, "learning_rate": 1e-3, "warmup_epochs": 0},
        "segformer": {"size": "b1", "quick_size": "b0", "learning_rate": 3e-4, "warmup_epochs": 2},
    }
    N_EPOCHS = 40
    BATCH_SIZE = 8
    WEIGHT_DECAY = 1e-4
    FLIP_PROBABILITY = 0.5
    NOISE_STD = 0.1  # in units of the training standard deviation
    ROTATION_DEGREES = 0  # largest random rotation; 0 = off, 10 = reference benchmark variant
    IGNORE_LABEL = 255  # label of pixels rotated in from outside the section (not in the loss)

    # Overfit check, as in notebooks 02 and 06
    CHECK_INLINE_INDICES = [0, 100]
    CHECK_WIDTH = 128
    CHECK_N_STEPS = 120
    CHECK_MAX_LOSS_RATIO = 0.2

    # Quick check, used automatically when there is no CUDA GPU
    QUICK_RUN = not torch.cuda.is_available()
    QUICK_N_EPOCHS = 2
    QUICK_BATCH_SIZE = 2
    QUICK_SECTIONS_PER_DIRECTION = 4
"""))

cells.append(markdown_cell("""
    ## Seeds
"""))
cells.append(code_cell("""
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
"""))

cells.append(markdown_cell("""
    ## Run mode, output folder and environment
"""))
cells.append(code_cell("""
    settings = MODEL_SETTINGS[MODEL_NAME]
    # the rotation variant gets its own run folders and checkpoint names
    if ROTATION_DEGREES > 0:
        variant_tag = "_rotation"
    else:
        variant_tag = ""
    if QUICK_RUN:
        model_size = settings["quick_size"]
        n_epochs = QUICK_N_EPOCHS
        batch_size = QUICK_BATCH_SIZE
        max_per_direction = QUICK_SECTIONS_PER_DIRECTION
        run_label = f"quick_{MODEL_NAME}_{TRAIN_INLINES}_last{variant_tag}_seed{SEED}"
        print("QUICK CHECK: no CUDA GPU found. This run only validates the pipeline.")
    else:
        model_size = settings["size"]
        n_epochs = N_EPOCHS
        batch_size = BATCH_SIZE
        max_per_direction = None
        run_label = f"{MODEL_NAME}_{TRAIN_INLINES}_last{variant_tag}_seed{SEED}"
        print("FULL RUN")

    if MODEL_NAME == "unet":
        model_label = "U-Net"
    else:
        model_label = f"SegFormer-{model_size.upper()}"

    device = get_device()
    run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
    figures_dir = run_dir / "figures"
    environment = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "machine": platform.node(),
    }
    print("Model:", model_label, "| training inlines:", TRAIN_INLINES, "| rotation (degrees):", ROTATION_DEGREES)
    print("Outputs of this run:", run_dir)
"""))

cells.append(markdown_cell("""
    ## Data
    Same z-score as notebooks 02 and 06 (statistics of inlines 350-700), so both training
    ranges see identical amplitudes.
"""))
cells.append(code_cell("""
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    normalization = load_json(NORMALIZATION_PATH)
    seismic = load_volume(TRAIN_SEISMIC_PATH, np.float32)  # (inline, crossline, depth)
    seismic -= normalization["mean"]
    seismic /= normalization["std"]
    labels = load_volume(TRAIN_LABELS_PATH)

    if TRAIN_INLINES == "all":
        train_range = [0, seismic.shape[0]]
    elif TRAIN_INLINES == "block":
        train_range = split["train"]
    else:
        raise ValueError(f"Unknown TRAIN_INLINES '{TRAIN_INLINES}'; use 'all' or 'block'.")
    train_volume = seismic[train_range[0]:train_range[1]]
    train_volume_labels = labels[train_range[0]:train_range[1]]
    print("Training index range:", train_range, "| training volume:", train_volume.shape)
"""))

cells.append(markdown_cell("""
    ## Training dataset
    Whole inline and crossline sections with augmentation, as in notebooks 02 and 06.
"""))
cells.append(code_cell("""
    train_dataset = SectionDataset(train_volume, train_volume_labels, augment=True,
                                   flip_probability=FLIP_PROBABILITY, noise_std=NOISE_STD, seed=SEED,
                                   max_per_direction=max_per_direction, rotation_degrees=ROTATION_DEGREES,
                                   ignore_label=IGNORE_LABEL)
    n_train_inlines = 0
    for item in train_dataset.items:
        if item[0] == INLINE:
            n_train_inlines += 1
    print(f"Training sections: {len(train_dataset)} "
          f"({n_train_inlines} inlines, {len(train_dataset) - n_train_inlines} crosslines)")
"""))

cells.append(markdown_cell("""
    ## Model
    Built right after re-seeding, as in notebooks 02 and 06, so the initial weights match theirs.
"""))
cells.append(code_cell("""
    set_seed(SEED)
    model = build_network(MODEL_NAME, model_size, N_CLASSES).to(device)
    print(f"{model_label}: {count_parameters(model):,} trainable parameters")
    model.eval()
    with torch.no_grad():
        for direction in DIRECTIONS:
            section_tensor = torch.from_numpy(get_section(train_volume, direction, 0)).unsqueeze(0).unsqueeze(0)
            logits = model(section_tensor.to(device))  # (1, n_classes, depth, width)
            if logits.shape[-2:] != section_tensor.shape[-2:]:
                raise RuntimeError("The output size differs from the input size.")
"""))

cells.append(markdown_cell("""
    ## Loss, optimizer and schedule
    Pixels labelled `IGNORE_LABEL` (only present with the rotation variant) are left out of the loss.
"""))
cells.append(code_cell("""
    loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=WEIGHT_DECAY)
    scheduler = make_scheduler(optimizer, n_epochs, settings["warmup_epochs"])
"""))

cells.append(markdown_cell("""
    ## Overfit check
    Same check as notebooks 02 and 06: a fresh network must memorize two small crops.
"""))
cells.append(code_cell("""
    check_sections = []
    check_labels = []
    for inline_index in CHECK_INLINE_INDICES:
        check_sections.append(get_section(train_volume, INLINE, inline_index)[:, :CHECK_WIDTH])
        check_labels.append(get_section(train_volume_labels, INLINE, inline_index)[:, :CHECK_WIDTH])
    check_sections_tensor = torch.from_numpy(np.stack(check_sections)).unsqueeze(1)  # (2, 1, depth, width)
    check_labels_tensor = torch.from_numpy(np.stack(check_labels).astype(np.int64))  # (2, depth, width)
    check_model = build_network(MODEL_NAME, model_size, N_CLASSES).to(device)
    check_optimizer = torch.optim.AdamW(check_model.parameters(), lr=settings["learning_rate"])
    check_losses = overfit_check(check_model, check_sections_tensor, check_labels_tensor,
                                 check_optimizer, loss_function, CHECK_N_STEPS, device)
    print(f"Overfit check: loss {check_losses[0]:.3f} -> {check_losses[-1]:.3f} in {CHECK_N_STEPS} steps")
    if check_losses[-1] > CHECK_MAX_LOSS_RATIO * check_losses[0]:
        raise RuntimeError("The network could not memorize two crops; check the pipeline before training.")
    del check_model, check_optimizer
"""))

cells.append(markdown_cell("""
    ## Training
    Fixed number of epochs, no validation; the final weights are kept. An existing checkpoint
    is loaded instead (checkpoints are never overwritten).
"""))
cells.append(code_cell("""
    checkpoint_name = f"{MODEL_NAME}_{TRAIN_INLINES}_last{variant_tag}_seed{SEED}.pt"
    if QUICK_RUN:
        checkpoint_path = run_dir / f"quick_{checkpoint_name}"
    else:
        checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    if checkpoint_path.exists():
        print(f"{checkpoint_path} exists: loading it instead of training.")
        checkpoint = load_checkpoint(checkpoint_path, device)
        model.load_state_dict(checkpoint["model_state"])
        history = checkpoint["history"]
        training_minutes = checkpoint["config"]["training_minutes"]
        trained_in_this_run = False
    else:
        start_time = time.perf_counter()
        history, final_state = fit_fixed_epochs(model, train_dataset, loss_function, optimizer, scheduler,
                                                n_epochs, batch_size, SEED, device)
        training_minutes = (time.perf_counter() - start_time) / 60
        trained_in_this_run = True
    print(f"Training time: {training_minutes:.1f} min | final training loss {history[-1]['train_loss']:.4f}")
"""))

cells.append(markdown_cell("""
    ## Save checkpoint, configuration and history
    `best_epoch` is the last epoch, since no epoch is selected.
"""))
cells.append(code_cell("""
    config = {
        "model": MODEL_NAME,
        "model_size": model_size,
        "parameters": count_parameters(model),
        "seed": SEED,
        "split_mode": f"{TRAIN_INLINES}_last",
        "train_index_range": train_range,
        "epoch_selection": "last epoch (no validation)",
        "quick_run": QUICK_RUN,
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "learning_rate": settings["learning_rate"],
        "warmup_epochs": settings["warmup_epochs"],
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "schedule": "linear warm-up then cosine annealing, per epoch",
        "loss": "cross-entropy, no class weights",
        "augmentation": {"horizontal_flip_probability": FLIP_PROBABILITY, "noise_std": NOISE_STD,
                         "rotation_degrees": ROTATION_DEGREES, "ignore_label": IGNORE_LABEL},
        "max_sections_per_direction": max_per_direction,
        "normalization": normalization,
        "best_epoch": n_epochs,
        "training_minutes": training_minutes,
        "checkpoint": str(checkpoint_path),
        "environment": environment,
    }
    if trained_in_this_run:
        save_checkpoint(checkpoint_path, final_state, config, history, n_epochs)
        print("Saved", checkpoint_path)
    save_json(config, run_dir / "config.json")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
"""))

cells.append(markdown_cell("""
    ## Check: same trajectory as notebooks 02 and 06 (control run only)
    With `TRAIN_INLINES = "block"` the batches, augmentation and initial weights are those of
    the seed-0 run of notebook 02 or 06, so the training losses should repeat its history,
    up to non-deterministic GPU kernels. For the SegFormer the agreement is only approximate:
    its dropout and stochastic depth draw from the PyTorch generator, which the validation
    loaders of 02/06 also advance.
"""))
cells.append(code_cell("""
    reference_history = None
    reference_path = CHECKPOINT_DIR / f"{MODEL_NAME}{variant_tag}_seed{SEED}.pt"
    if TRAIN_INLINES == "block" and not QUICK_RUN and reference_path.exists():
        reference_history = load_checkpoint(reference_path, torch.device("cpu"))["history"]
        n_compared = min(len(history), len(reference_history))
        largest_difference = 0.0
        for epoch_index in range(n_compared):
            difference = abs(history[epoch_index]["train_loss"] - reference_history[epoch_index]["train_loss"])
            largest_difference = max(largest_difference, difference)
        print(f"Largest training-loss difference over {n_compared} epochs: {largest_difference:.2e}")
    else:
        print("Not a control run: nothing to compare.")
"""))

cells.append(markdown_cell("""
    ## Figure: training loss
    Training loss per epoch (log scale); the control run is drawn with the history of the
    matching run of notebook 02 or 06.
"""))
cells.append(code_cell("""
    curves = {f"{model_label}, {TRAIN_INLINES} inlines, this run": history}
    if reference_history is not None:
        curves[f"{model_label}, notebook 02/06 run"] = reference_history
    fig = plot_training_loss(curves)
    save_figure(fig, figures_dir / "training_loss.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
"""))
cells.append(code_cell("""
    print(f"Run folder     : {run_dir}")
    print(f"Model          : {model_label} ({count_parameters(model):,} parameters)")
    print(f"Training range : {TRAIN_INLINES} (indices {train_range})")
    print(f"Checkpoint     : {checkpoint_path}")
    print(f"Training time  : {training_minutes:.1f} min on {device}")
    print(f"Final loss     : {history[-1]['train_loss']:.4f}")
"""))

write_notebook(cells, NOTEBOOK_PATH)

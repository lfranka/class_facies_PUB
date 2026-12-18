"""Shared template of the training notebooks (U-Net and SegFormer).

Both notebooks come from the same cells, so data, splits, augmentation, loss,
schedule and evaluation are identical (needed for the comparison of H2); only
the model, its size and its learning rate change. Model-specific text is
inserted where the cells contain markers such as @MODEL_NAME@.
"""

from textwrap import dedent

from nb_builder import code_cell, markdown_cell

MARKERS = [
    "@NUMBER@", "@TITLE@", "@MODEL_INTRO@", "@QUICK_TEXT@", "@MODEL_IMPORT@", "@MODEL_NAME@",
    "@RESULTS_DIR@", "@MODEL_SIZE_LINES@", "@LEARNING_RATE_LINES@", "@BUILD_MODEL@", "@MODEL_LABEL@",
]


def fill(text: str, spec: dict) -> str:
    """Replace every marker in a cell template by its value from ``spec``.

    Parameters
    ----------
    text : str
        Cell source with markers.
    spec : dict
        Marker (without @) -> replacement text.

    Returns
    -------
    str
        Cell source ready for the notebook.
    """
    for marker in MARKERS:
        key = marker.strip("@")
        if marker in text:
            text = text.replace(marker, spec[key])
    return text


def training_notebook_cells(spec: dict) -> list:
    """Cells of a training notebook for the model described in ``spec``.

    Parameters
    ----------
    spec : dict
        Values for the markers: NUMBER, TITLE, MODEL_INTRO, QUICK_TEXT, MODEL_IMPORT,
        MODEL_NAME, RESULTS_DIR, MODEL_SIZE_LINES, LEARNING_RATE_LINES, BUILD_MODEL,
        MODEL_LABEL.

    Returns
    -------
    list
        Notebook cells in order.
    """
    templates = []

    templates.append(("markdown", """
        # @NUMBER@ - @TITLE@

        @MODEL_INTRO@

        Both training notebooks (U-Net and SegFormer) are generated from the same template
        (`scripts/training_notebook.py`): same data, splits, augmentation (horizontal flip and
        Gaussian noise, which keep the absolute depth), cross-entropy without class weights,
        AdamW with a cosine schedule, epoch selection by validation mIoU and evaluation.
        Only the model, its size and its learning rate differ. Test 1 and test 2 are not used here.

        **Split mode.** `SPLIT_MODE = "block"` (default) validates on the spatial block
        (inlines 300-339, no pixel shared with training). `SPLIT_MODE = "random"` draws 10% of
        the inlines and crosslines of the whole training volume at random for validation: a
        leaky split, run once to measure how optimistic it is (course item 4).

        **Rotation variant.** `ROTATION_DEGREES = 0` (default) keeps the augmentation above.
        `ROTATION_DEGREES = 10` adds the random rotation of the reference benchmark
        (Alaudah et al., 2019; angle uniform in -10 to 10 degrees, applied before the flip and the
        noise). Near the section edges it moves samples up or down by tens of samples, so it
        weakens the absolute-depth cue; pixels rotated in from outside the section are left out
        of the loss. Its checkpoints are named `<model>_rotation_seed<k>.pt`.

        **Run mode.** On a machine with a CUDA GPU the notebook runs the full experiment.
        Without a GPU it runs a *quick check* instead (@QUICK_TEXT@, 4 sections per direction,
        2 epochs) that exercises the whole pipeline in minutes. Quick-check outputs go to their
        own folder and never to `checkpoints/`.

        Needs `01_dados.ipynb` to have been run (raw data, `split.json`, `normalization.json`).
    """))

    templates.append(("markdown", """
        ## Imports
    """))
    templates.append(("code", """
        import platform
        import time
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import torch
        from torch import nn

        @MODEL_IMPORT@
        from models.unet import count_parameters
        from utils.augment import augment_section
        from utils.data import CROSSLINE, DIRECTIONS, INLINE, get_section, load_volume, make_random_section_split
        from utils.dataset import SectionDataset
        from utils.io import load_json, make_run_dir, save_json
        from utils.metrics import summarize_metrics
        from utils.plot import (FACIES_NAMES, apply_style, plot_augmentation_example,
                                plot_confusion_matrices, plot_prediction_panels,
                                plot_training_curves, save_figure, section_extent)
        from utils.train import (evaluate_directions, fit, get_device, load_checkpoint, make_loader,
                                 make_scheduler, overfit_check, predict_section, save_checkpoint, set_seed)

        apply_style()
    """))

    templates.append(("markdown", """
        ## Constants and paths
    """))
    templates.append(("code", """
        RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
        TRAIN_SEISMIC_PATH = RAW_VOLUME_DIR / "train" / "train_seismic.npy"
        TRAIN_LABELS_PATH = RAW_VOLUME_DIR / "train" / "train_labels.npy"
        SPLIT_PATH = Path("data/processed/split.json")
        NORMALIZATION_PATH = Path("data/processed/normalization.json")
        CHECKPOINT_DIR = Path("checkpoints")
        RESULTS_BASE_DIR = Path("@RESULTS_DIR@")

        MODEL_NAME = "@MODEL_NAME@"
        SEED = 0  # protocol seeds: 0, 1, 2, 3, 4
        SPLIT_MODE = "block"  # "block" (spatial validation) or "random" (leaky, run once)
        RANDOM_VAL_FRACTION = 0.10  # validation sections per direction in the random split
        N_CLASSES = 6
        # Survey numbers of the first inline and crossline of the training volume
        FIRST_INLINE = 300
        FIRST_CROSSLINE = 300

        # Model and optimization (full run, lab GPU)
        @MODEL_SIZE_LINES@
        @LEARNING_RATE_LINES@
        N_EPOCHS = 40
        BATCH_SIZE = 8  # use 4 if the GPU has less than 16 GB
        WEIGHT_DECAY = 1e-4
        FLIP_PROBABILITY = 0.5
        NOISE_STD = 0.1  # in units of the training standard deviation
        ROTATION_DEGREES = 0  # largest random rotation; 0 = off, 10 = reference benchmark variant
        IGNORE_LABEL = 255  # label of pixels rotated in from outside the section (not in the loss)

        # Overfit check: a fresh network must memorize a tiny batch
        CHECK_INLINE_INDICES = [0, 100]
        CHECK_WIDTH = 128  # traces kept from each section (full depth)
        CHECK_N_STEPS = 120
        CHECK_MAX_LOSS_RATIO = 0.2  # final loss must fall below 20% of the first

        # Quick check, used automatically when there is no CUDA GPU
        QUICK_RUN = not torch.cuda.is_available()
        QUICK_N_EPOCHS = 2
        QUICK_BATCH_SIZE = 2
        QUICK_SECTIONS_PER_DIRECTION = 4

        # Validation crossline shown in the prediction figure (survey number)
        EXAMPLE_VAL_CROSSLINE = 650
        AMPLITUDE_CLIP_PERCENTILE = 99
    """))

    templates.append(("markdown", """
        ## Seeds
        Fixes Python, NumPy and PyTorch seeds and asks cuDNN for deterministic kernels.
        `rng` draws the random split, when it is used.
    """))
    templates.append(("code", """
        set_seed(SEED)
        rng = np.random.default_rng(SEED)
    """))

    templates.append(("markdown", """
        ## Run mode, output folder and environment
        Chooses the full or quick settings, creates a new timestamped results folder and records
        the software and hardware used.
    """))
    templates.append(("code", """
        # the rotation variant gets its own run folders and checkpoint names
        if ROTATION_DEGREES > 0:
            variant_tag = "_rotation"
        else:
            variant_tag = ""

        if QUICK_RUN:
            model_size = QUICK_MODEL_SIZE
            n_epochs = QUICK_N_EPOCHS
            batch_size = QUICK_BATCH_SIZE
            max_per_direction = QUICK_SECTIONS_PER_DIRECTION
            run_label = f"quick_{SPLIT_MODE}{variant_tag}_seed{SEED}"
            print("QUICK CHECK: no CUDA GPU found. This run only validates the pipeline.")
        else:
            model_size = MODEL_SIZE
            n_epochs = N_EPOCHS
            batch_size = BATCH_SIZE
            max_per_direction = None
            run_label = f"{SPLIT_MODE}{variant_tag}_seed{SEED}"
            print("FULL RUN")
        print("Split mode:", SPLIT_MODE, "| rotation (degrees):", ROTATION_DEGREES)

        device = get_device()
        run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
        figures_dir = run_dir / "figures"

        environment = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cpu_threads": torch.get_num_threads(),
            "machine": platform.node(),
        }
        print("Outputs of this run:", run_dir)
        for key in environment:
            print(f"{key:12s}: {environment[key]}")
    """))

    templates.append(("markdown", """
        ## Data
        Loads the training volume as float32 and applies the z-score computed on the training
        block in `01_dados.ipynb`. Block mode cuts the training and validation blocks (no shared
        pixels); random mode keeps the whole volume and picks random validation sections.
    """))
    templates.append(("code", """
        split = load_json(SPLIT_PATH)["index_ranges_half_open"]
        normalization = load_json(NORMALIZATION_PATH)

        seismic = load_volume(TRAIN_SEISMIC_PATH, np.float32)  # (inline, crossline, depth)
        seismic -= normalization["mean"]
        seismic /= normalization["std"]
        labels = load_volume(TRAIN_LABELS_PATH)

        if SPLIT_MODE == "block":
            train_start, train_stop = split["train"]
            val_start, val_stop = split["val"]
            train_volume = seismic[train_start:train_stop]
            train_volume_labels = labels[train_start:train_stop]
            val_volume = seismic[val_start:val_stop]
            val_volume_labels = labels[val_start:val_stop]
            val_first_inline = FIRST_INLINE + val_start  # survey number of the first validation inline
            train_sections = None  # every section of the block
            val_sections = None
        elif SPLIT_MODE == "random":
            random_split = make_random_section_split(seismic.shape[0], seismic.shape[1], RANDOM_VAL_FRACTION, rng)
            train_volume = seismic
            train_volume_labels = labels
            val_volume = seismic
            val_volume_labels = labels
            val_first_inline = FIRST_INLINE
            train_sections = random_split["train"]
            val_sections = random_split["val"]
        else:
            raise ValueError(f"Unknown SPLIT_MODE '{SPLIT_MODE}'; use 'block' or 'random'.")
        print("Training volume:", train_volume.shape, "| validation volume:", val_volume.shape)
        print(f"Normalized training volume: mean {train_volume.mean():.3f}, std {train_volume.std():.3f}")
    """))

    templates.append(("markdown", """
        ## Datasets and loaders
        Training uses whole inline and crossline sections with augmentation. Validation keeps
        one loader per direction so metrics can be reported separately.
    """))
    templates.append(("code", """
        train_dataset = SectionDataset(train_volume, train_volume_labels, augment=True,
                                       flip_probability=FLIP_PROBABILITY, noise_std=NOISE_STD, seed=SEED,
                                       max_per_direction=max_per_direction, section_indices=train_sections,
                                       rotation_degrees=ROTATION_DEGREES, ignore_label=IGNORE_LABEL)
        val_loaders = {}
        for direction in DIRECTIONS:
            val_dataset = SectionDataset(val_volume, val_volume_labels, directions=(direction,),
                                         max_per_direction=max_per_direction, section_indices=val_sections)
            val_loaders[direction] = make_loader(val_dataset, batch_size, device)

        n_train_inlines = 0
        for item in train_dataset.items:
            if item[0] == INLINE:
                n_train_inlines += 1
        print(f"Training sections: {len(train_dataset)} "
              f"({n_train_inlines} inlines, {len(train_dataset) - n_train_inlines} crosslines)")
        for direction in DIRECTIONS:
            sections, label_sections = next(iter(val_loaders[direction]))
            print(f"Validation {direction}s: {len(val_loaders[direction].dataset)} sections, "
                  f"batch shape {tuple(sections.shape)}")
    """))

    templates.append(("markdown", """
        ## Augmentation check
        One training inline before and after augmentation (flip forced on), on the same scale.
        Without the rotation variant, depth is unchanged: only a left-right mirror and additive
        noise. With it, the section is also rotated by a random angle.
    """))
    templates.append(("code", """
        example_index = train_volume.shape[0] // 2
        original = get_section(train_volume, INLINE, example_index)  # (depth, crossline)
        original_labels = get_section(train_volume_labels, INLINE, example_index)
        augmented, augmented_labels = augment_section(original, original_labels, np.random.default_rng(SEED),
                                                      flip_probability=1.0, noise_std=NOISE_STD,
                                                      rotation_degrees=ROTATION_DEGREES, ignore_label=IGNORE_LABEL)
        clip = float(np.percentile(np.abs(original), AMPLITUDE_CLIP_PERCENTILE))
        extent = section_extent(FIRST_CROSSLINE, original.shape[1], original.shape[0])
        augmented_title = "Augmented (flip and noise)"
        if ROTATION_DEGREES > 0:
            augmented_title = f"Augmented (rotation up to {ROTATION_DEGREES} degrees, flip and noise)"
        fig = plot_augmentation_example(original, augmented, extent, clip, "Crossline", augmented_title)
        save_figure(fig, figures_dir / "augmentation_example.pdf")
        plt.show()
    """))

    templates.append(("markdown", """
        ## Model
        Builds the network right after re-seeding, so the initial weights depend only on `SEED`,
        and checks that the output keeps the input size for an inline and a crossline.
    """))
    templates.append(("code", """
        set_seed(SEED)
        model = @BUILD_MODEL@.to(device)
        model_label = @MODEL_LABEL@
        print(f"{model_label}: {count_parameters(model):,} trainable parameters")

        model.eval()
        with torch.no_grad():
            for direction in DIRECTIONS:
                section = get_section(train_volume, direction, 0)
                section_tensor = torch.from_numpy(section).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, depth, width)
                logits = model(section_tensor)
                print(f"{direction:9s}: input {tuple(section_tensor.shape)} -> logits {tuple(logits.shape)}")
                if logits.shape[-2:] != section_tensor.shape[-2:]:
                    raise RuntimeError("The output size differs from the input size.")
    """))

    templates.append(("markdown", """
        ## Loss, optimizer and schedule
        Cosine decay of the learning rate per epoch, after `WARMUP_EPOCHS` of linear warm-up.
        Pixels labelled `IGNORE_LABEL` (only present with the rotation variant) are left out of
        the loss.
    """))
    templates.append(("code", """
        loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = make_scheduler(optimizer, n_epochs, WARMUP_EPOCHS)
    """))

    templates.append(("markdown", """
        ## Overfit check
        A separate, fresh network trains on two small crops (full depth, 128 traces). If it cannot
        memorize them, labels, shapes or the loss are wrong, and the notebook stops before training.
    """))
    templates.append(("code", """
        check_sections = []
        check_labels = []
        for inline_index in CHECK_INLINE_INDICES:
            check_sections.append(get_section(train_volume, INLINE, inline_index)[:, :CHECK_WIDTH])
            check_labels.append(get_section(train_volume_labels, INLINE, inline_index)[:, :CHECK_WIDTH])
        check_sections_tensor = torch.from_numpy(np.stack(check_sections)).unsqueeze(1)  # (2, 1, depth, width)
        check_labels_tensor = torch.from_numpy(np.stack(check_labels).astype(np.int64))  # (2, depth, width)

        check_model = @BUILD_MODEL@.to(device)
        check_optimizer = torch.optim.AdamW(check_model.parameters(), lr=LEARNING_RATE)
        check_losses = overfit_check(check_model, check_sections_tensor, check_labels_tensor,
                                     check_optimizer, loss_function, CHECK_N_STEPS, device)
        print(f"Overfit check: loss {check_losses[0]:.3f} -> {check_losses[-1]:.3f} in {CHECK_N_STEPS} steps")
        if check_losses[-1] > CHECK_MAX_LOSS_RATIO * check_losses[0]:
            raise RuntimeError("The network could not memorize two crops; check the pipeline before training.")
        del check_model, check_optimizer
    """))

    templates.append(("markdown", """
        ## Training
        Trains for a fixed number of epochs and keeps the weights with the best validation mIoU
        (both directions). If the checkpoint of this seed already exists, it is loaded instead:
        checkpoints are never overwritten, and "Restart & Run All" only re-evaluates.
    """))
    templates.append(("code", """
        if SPLIT_MODE == "block":
            checkpoint_name = f"{MODEL_NAME}{variant_tag}_seed{SEED}.pt"
        else:
            checkpoint_name = f"{MODEL_NAME}_random{variant_tag}_seed{SEED}.pt"
        if QUICK_RUN:
            checkpoint_path = run_dir / f"quick_{checkpoint_name}"
        else:
            checkpoint_path = CHECKPOINT_DIR / checkpoint_name

        if checkpoint_path.exists():
            print(f"{checkpoint_path} exists: loading it instead of training.")
            checkpoint = load_checkpoint(checkpoint_path, device)
            model.load_state_dict(checkpoint["model_state"])
            history = checkpoint["history"]
            best_epoch = checkpoint["best_epoch"]
            training_minutes = checkpoint["config"]["training_minutes"]
            trained_in_this_run = False
        else:
            start_time = time.perf_counter()
            history, best_state, best_epoch = fit(model, train_dataset, val_loaders, loss_function,
                                                  optimizer, scheduler, n_epochs, batch_size,
                                                  SEED, device, N_CLASSES)
            training_minutes = (time.perf_counter() - start_time) / 60
            model.load_state_dict(best_state)
            trained_in_this_run = True
        print(f"Best epoch: {best_epoch} | training time: {training_minutes:.1f} min")
    """))

    templates.append(("markdown", """
        ## Save checkpoint, configuration and history
        The checkpoint holds the best weights with their configuration; `config.json` and
        `history.csv` go to the run folder.
    """))
    templates.append(("code", """
        config = {
            "model": MODEL_NAME,
            "model_size": model_size,
            "parameters": count_parameters(model),
            "seed": SEED,
            "split_mode": SPLIT_MODE,
            "quick_run": QUICK_RUN,
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "learning_rate": LEARNING_RATE,
            "warmup_epochs": WARMUP_EPOCHS,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "AdamW",
            "schedule": "linear warm-up then cosine annealing, per epoch",
            "loss": "cross-entropy, no class weights",
            "augmentation": {"horizontal_flip_probability": FLIP_PROBABILITY, "noise_std": NOISE_STD,
                             "rotation_degrees": ROTATION_DEGREES, "ignore_label": IGNORE_LABEL},
            "max_sections_per_direction": max_per_direction,
            "split_index_ranges": split,
            "random_split_sections": val_sections,
            "normalization": normalization,
            "best_epoch": best_epoch,
            "training_minutes": training_minutes,
            "checkpoint": str(checkpoint_path),
            "environment": environment,
        }
        if trained_in_this_run:
            save_checkpoint(checkpoint_path, best_state, config, history, best_epoch)
            print("Saved", checkpoint_path)
        save_json(config, run_dir / "config.json")
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    """))

    templates.append(("markdown", """
        ## Figure: training curves
        Loss per pixel (training and validation) and validation mIoU per direction; the dotted
        line marks the saved epoch.
    """))
    templates.append(("code", """
        fig = plot_training_curves(history, best_epoch, list(DIRECTIONS))
        save_figure(fig, figures_dir / "training_curves.pdf")
        plt.show()
    """))

    templates.append(("markdown", """
        ## Validation metrics
        Metrics of Alaudah et al. (2019) for the saved weights, plus macro F1: pixel accuracy (PA),
        class accuracy (CA), mean class accuracy (MCA), frequency-weighted IoU (FWIU) and mIoU,
        for inlines, crosslines and both together.
    """))
    templates.append(("code", """
        final_results = evaluate_directions(model, val_loaders, loss_function, device, N_CLASSES)
        metrics = {}
        confusion_matrices = {}
        for name in final_results:
            metrics[name] = summarize_metrics(final_results[name]["confusion"], FACIES_NAMES)
            confusion_matrices[name] = final_results[name]["confusion"].tolist()
        save_json({"metrics": metrics, "confusion_matrices": confusion_matrices}, run_dir / "val_metrics.json")

        metrics_table = pd.DataFrame(metrics)
        metrics_table.to_csv(run_dir / "val_metrics.csv")
        metrics_table.loc[["PA", "MCA", "FWIU", "mIoU", "F1 macro"]].round(4)
    """))

    templates.append(("markdown", """
        ## Figure: confusion matrices
        Row-normalized (each row is a true facies), one shared color scale for both directions.
    """))
    templates.append(("code", """
        fig = plot_confusion_matrices({
            "Validation inlines": final_results[INLINE]["confusion"],
            "Validation crosslines": final_results[CROSSLINE]["confusion"],
        })
        save_figure(fig, figures_dir / "confusion_matrices.pdf")
        plt.show()
    """))

    templates.append(("markdown", """
        ## Figure: predictions on validation sections
        The middle validation inline and the validation crossline closest to crossline 650:
        amplitude, true facies, prediction and wrong pixels.
    """))
    templates.append(("code", """
        val_inline_indices = []
        for direction, index in val_loaders[INLINE].dataset.items:
            val_inline_indices.append(index)
        example_inline_index = val_inline_indices[len(val_inline_indices) // 2]

        target_crossline_index = EXAMPLE_VAL_CROSSLINE - FIRST_CROSSLINE
        example_crossline_index = None
        for direction, index in val_loaders[CROSSLINE].dataset.items:
            if example_crossline_index is None or abs(index - target_crossline_index) < abs(example_crossline_index - target_crossline_index):
                example_crossline_index = index

        examples = [
            {"direction": INLINE, "index": example_inline_index, "first_trace": FIRST_CROSSLINE,
             "name": f"Inline {val_first_inline + example_inline_index}", "xlabel": "Crossline"},
            {"direction": CROSSLINE, "index": example_crossline_index, "first_trace": val_first_inline,
             "name": f"Crossline {FIRST_CROSSLINE + example_crossline_index}", "xlabel": "Inline"},
        ]
        rows = []
        for example in examples:
            section = get_section(val_volume, example["direction"], example["index"])
            rows.append({
                "seismic": section,
                "labels": get_section(val_volume_labels, example["direction"], example["index"]),
                "prediction": predict_section(model, section, device),
                "extent": section_extent(example["first_trace"], section.shape[1], section.shape[0]),
                "name": example["name"],
                "xlabel": example["xlabel"],
            })
        clip = float(np.percentile(np.abs(rows[0]["seismic"]), AMPLITUDE_CLIP_PERCENTILE))
        fig = plot_prediction_panels(rows, clip)
        save_figure(fig, figures_dir / "val_predictions.pdf")
        plt.show()
    """))

    templates.append(("markdown", """
        ## Run summary
    """))
    templates.append(("code", """
        print(f"Run folder      : {run_dir}")
        print(f"Mode            : {'quick check (CPU)' if QUICK_RUN else 'full run'}, split {SPLIT_MODE}, "
              f"rotation {ROTATION_DEGREES} degrees")
        print(f"Model           : {model_label}, {count_parameters(model):,} parameters")
        print(f"Checkpoint      : {checkpoint_path} ({'trained now' if trained_in_this_run else 'loaded'})")
        print(f"Best epoch      : {best_epoch} of {n_epochs}")
        print(f"Training time   : {training_minutes:.1f} min on {environment['device']} ({environment['gpu']})")
        for name in metrics:
            print(f"Val mIoU {name:9s}: {metrics[name]['mIoU']:.4f} | F1 macro {metrics[name]['F1 macro']:.4f}")
    """))

    cells = []
    for cell_type, template in templates:
        # dedent before filling: inserted multi-line snippets have no indentation of their own
        source = fill(dedent(template), spec)
        if cell_type == "markdown":
            cells.append(markdown_cell(source))
        else:
            cells.append(code_cell(source))
    return cells

"""Build 12_treino_poucos_rotulos.ipynb: train U-Net or SegFormer with few labeled inlines.

Label-budget experiment (block B question, H1): does a network trained with fewer labeled
inlines lean more on absolute depth? Same data, validation, augmentation, loss, optimizer and
schedule as notebooks 02 and 06; only the training sections change (inlines only, a fraction of
the block, repeated so that every epoch has the same number of updates as the main protocol).
Run from the project root:
    python scripts/build_12_treino_poucos_rotulos.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("12_treino_poucos_rotulos.ipynb")

cells = []

cells.append(markdown_cell("""
    # 12 - Few labeled inlines: training

    Trains one network (`MODEL_NAME`, U-Net or SegFormer-B1) with 1%, 10% and 100% of the
    training inlines (4, 35 and 351 of inlines 350-700) and three seeds per fraction.
    Question: with fewer labels, does the network lean more on absolute depth? The test
    evaluation and the vertical-shift counterfactual of these models are in notebook 15.

    Everything else is the main protocol of notebooks 02 and 06: z-score of the training block,
    validation on the spatial block (inlines 300-339, gap 340-349), horizontal flip and noise
    (no rotation), cross-entropy without class weights, AdamW with the same learning rate and
    warm-up, cosine schedule over 40 epochs, best epoch by validation mIoU.

    Differences, and why:
    - **Inlines only.** A crossline crosses every inline of the block, so training on
      crosslines would use labels of all inlines. All fractions here, including 100%, use
      inlines only; the 100% run separates the effect of the label budget from that of
      dropping the crosslines.
    - **Spaced inlines.** The labeled inlines are evenly spaced over the block (a geologist
      would not label three neighbours). Each seed shifts the grid inside the spacing, so the
      three seeds use different inlines and the spread includes the choice of inlines.
    - **Same number of updates.** The labeled inlines are repeated so that every epoch has the
      same number of batches as the main protocol (132 batches of 8 sections). Without this,
      the 1% run would get about 30 times fewer updates than the main run, and the comparison
      would mix label budget with training length.

    Checkpoints: `checkpoints/<model>_inlines<percent>_seed<k>.pt` (e.g. `unet_inlines010_seed0.pt`).
    An existing checkpoint is skipped, never overwritten. Test 1 and test 2 are not used here.
"""))

cells.append(markdown_cell("""
    ## Imports
"""))
cells.append(code_cell("""
    import math
    import platform
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from torch import nn

    from models.segformer import SegFormer
    from models.unet import UNet, count_parameters
    from utils.data import DIRECTIONS, INLINE, load_volume, spaced_subset
    from utils.dataset import SectionDataset
    from utils.io import load_json, make_run_dir, save_json
    from utils.train import fit, get_device, make_loader, make_scheduler, save_checkpoint, set_seed
"""))

cells.append(markdown_cell("""
    ## Constants and paths
    `MODEL_NAME` is changed by `scripts/run_12_few_labels.py` to run both networks.
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    TRAIN_SEISMIC_PATH = RAW_VOLUME_DIR / "train" / "train_seismic.npy"
    TRAIN_LABELS_PATH = RAW_VOLUME_DIR / "train" / "train_labels.npy"
    SPLIT_PATH = Path("data/processed/split.json")
    NORMALIZATION_PATH = Path("data/processed/normalization.json")
    CHECKPOINT_DIR = Path("checkpoints")
    RESULTS_BASE_DIR = Path("results/12_few_labels")

    MODEL_NAME = "segformer"  # "unet" or "segformer"
    # in order of priority: if time runs out, the first fractions are done
    LABEL_FRACTIONS = [0.10, 0.01, 1.00]
    SEEDS = [0, 1, 2]
    N_CLASSES = 6
    FIRST_INLINE = 300  # survey number of the first inline of the training volume

    # Same settings as notebooks 02 (U-Net) and 06 (SegFormer)
    MODEL_SETTINGS = {
        "unet": {"model_size": 64, "learning_rate": 1e-3, "warmup_epochs": 0},
        "segformer": {"model_size": "b1", "learning_rate": 3e-4, "warmup_epochs": 2},
    }
    N_EPOCHS = 40
    BATCH_SIZE = 8
    WEIGHT_DECAY = 1e-4
    FLIP_PROBABILITY = 0.5
    NOISE_STD = 0.1  # in units of the training standard deviation

    # Quick check of the pipeline (small model, 2 epochs, few sections); outputs stay in the run folder
    QUICK_RUN = False
    QUICK_FRACTIONS = [0.01]
    QUICK_SEEDS = [0]
    QUICK_N_EPOCHS = 2
    QUICK_SECTIONS_PER_EPOCH = 16
    QUICK_VAL_SECTIONS = 4
    QUICK_MODEL_SIZE = {"unet": 16, "segformer": "b0"}
"""))

cells.append(markdown_cell("""
    ## Seeds
    Each training job re-seeds Python, NumPy and PyTorch with its own seed before building the
    network; this cell only fixes the state for the cells before the loop.
"""))
cells.append(code_cell("""
    set_seed(0)
"""))

cells.append(markdown_cell("""
    ## Run mode, output folder and environment
"""))
cells.append(code_cell("""
    settings = MODEL_SETTINGS[MODEL_NAME]
    if QUICK_RUN:
        fractions = QUICK_FRACTIONS
        seeds = QUICK_SEEDS
        n_epochs = QUICK_N_EPOCHS
        model_size = QUICK_MODEL_SIZE[MODEL_NAME]
        run_label = f"quick_{MODEL_NAME}"
        print("QUICK CHECK: this run only validates the pipeline.")
    else:
        fractions = LABEL_FRACTIONS
        seeds = SEEDS
        n_epochs = N_EPOCHS
        model_size = settings["model_size"]
        run_label = MODEL_NAME

    device = get_device()
    run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
    progress_path = run_dir / "progress.txt"
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "machine": platform.node(),
    }
    print("Outputs of this run:", run_dir)
    for key in environment:
        print(f"{key:10s}: {environment[key]}")
"""))

cells.append(markdown_cell("""
    ## Data
    Training volume as float32 with the z-score of the training block, cut into the training
    block (inlines 350-700) and the validation block (inlines 300-339).
"""))
cells.append(code_cell("""
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    normalization = load_json(NORMALIZATION_PATH)

    seismic = load_volume(TRAIN_SEISMIC_PATH, np.float32)  # (inline, crossline, depth)
    seismic -= normalization["mean"]
    seismic /= normalization["std"]
    labels = load_volume(TRAIN_LABELS_PATH)

    train_start, train_stop = split["train"]
    val_start, val_stop = split["val"]
    train_volume = seismic[train_start:train_stop]
    train_volume_labels = labels[train_start:train_stop]
    val_volume = seismic[val_start:val_stop]
    val_volume_labels = labels[val_start:val_stop]
    n_train_inlines = train_volume.shape[0]
    n_train_crosslines = train_volume.shape[1]
    print("Training block:", train_volume.shape, "| validation block:", val_volume.shape)
"""))

cells.append(markdown_cell("""
    ## Validation loaders
    The same validation sections as notebooks 02 and 06 (both directions of the validation block).
"""))
cells.append(code_cell("""
    val_loaders = {}
    for direction in DIRECTIONS:
        if QUICK_RUN:
            val_dataset = SectionDataset(val_volume, val_volume_labels, directions=(direction,),
                                         max_per_direction=QUICK_VAL_SECTIONS)
        else:
            val_dataset = SectionDataset(val_volume, val_volume_labels, directions=(direction,))
        val_loaders[direction] = make_loader(val_dataset, BATCH_SIZE, device)
        print(f"Validation {direction}s: {len(val_dataset)} sections")
"""))

cells.append(markdown_cell("""
    ## Labeled inlines and repeats per epoch
    The main protocol trains on every inline and crossline of the block: 44 + 88 = 132 batches
    of 8 sections per epoch. Here the labeled inlines are repeated to fill the same number of
    sections per epoch (with fresh flip and noise at every repeat).
"""))
cells.append(code_cell("""
    main_batches_per_epoch = math.ceil(n_train_inlines / BATCH_SIZE) + math.ceil(n_train_crosslines / BATCH_SIZE)
    if QUICK_RUN:
        sections_per_epoch = QUICK_SECTIONS_PER_EPOCH
    else:
        sections_per_epoch = main_batches_per_epoch * BATCH_SIZE
    print(f"Main protocol: {main_batches_per_epoch} batches per epoch -> {sections_per_epoch} sections per epoch here")

    jobs = []
    for fraction in fractions:
        n_labeled = max(1, round(fraction * n_train_inlines))
        n_repeats = max(1, round(sections_per_epoch / n_labeled))
        for seed in seeds:
            # different offset per seed: same spacing, different inlines
            offset_fraction = (seed + 0.5) / len(SEEDS)
            indices = spaced_subset(n_train_inlines, n_labeled, offset_fraction)
            inline_numbers = []
            for index in indices:
                inline_numbers.append(FIRST_INLINE + train_start + index)
            jobs.append({"fraction": fraction, "seed": seed, "n_labeled": n_labeled, "n_repeats": n_repeats,
                         "indices": indices, "inline_numbers": inline_numbers})
            print(f"{fraction:5.0%} seed {seed}: {n_labeled:3d} inlines x {n_repeats:3d} repeats "
                  f"= {n_labeled * n_repeats} sections per epoch | first inlines {inline_numbers[:5]}")
    save_json({"sections_per_epoch": sections_per_epoch, "jobs": jobs}, run_dir / "labeled_inlines.json")
"""))

cells.append(markdown_cell("""
    ## Network builder
"""))
cells.append(code_cell("""
    def build_model() -> nn.Module:
        \"\"\"Untrained network of this run, built right after re-seeding.\"\"\"
        if MODEL_NAME == "unet":
            return UNet(in_channels=1, n_classes=N_CLASSES, base_channels=model_size)
        return SegFormer(in_channels=1, n_classes=N_CLASSES, variant=model_size)


    def checkpoint_path_for(fraction: float, seed: int) -> Path:
        \"\"\"Checkpoint path of one job, e.g. checkpoints/unet_inlines010_seed0.pt.\"\"\"
        name = f"{MODEL_NAME}_inlines{round(fraction * 100):03d}_seed{seed}.pt"
        if QUICK_RUN:
            return run_dir / f"quick_{name}"
        return CHECKPOINT_DIR / name
"""))

cells.append(markdown_cell("""
    ## Training
    One job per (fraction, seed). The checkpoint is saved as soon as a job ends, and a line
    goes to `progress.txt`, so a stopped run keeps what it finished.
"""))
cells.append(code_cell("""
    summary_rows = []
    for job in jobs:
        checkpoint_path = checkpoint_path_for(job["fraction"], job["seed"])
        job_label = f"{MODEL_NAME} {job['fraction']:.0%} seed {job['seed']}"
        if checkpoint_path.exists():
            print(f"{checkpoint_path} exists: skipped.")
            continue
        set_seed(job["seed"])
        repeated_indices = []
        for repeat in range(job["n_repeats"]):
            repeated_indices.extend(job["indices"])
        train_dataset = SectionDataset(train_volume, train_volume_labels, directions=(INLINE,), augment=True,
                                       flip_probability=FLIP_PROBABILITY, noise_std=NOISE_STD, seed=job["seed"],
                                       section_indices={INLINE: repeated_indices})
        model = build_model().to(device)
        loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=WEIGHT_DECAY)
        scheduler = make_scheduler(optimizer, n_epochs, settings["warmup_epochs"])

        start_time = time.perf_counter()
        history, best_state, best_epoch = fit(model, train_dataset, val_loaders, loss_function, optimizer,
                                              scheduler, n_epochs, BATCH_SIZE, job["seed"], device, N_CLASSES)
        training_minutes = (time.perf_counter() - start_time) / 60
        best_val_miou = history[best_epoch - 1]["val_miou"]

        config = {
            "model": MODEL_NAME,
            "model_size": model_size,
            "parameters": count_parameters(model),
            "seed": job["seed"],
            "split_mode": "block",
            "training_directions": [INLINE],
            "label_fraction": job["fraction"],
            "n_labeled_inlines": job["n_labeled"],
            "labeled_inline_numbers": job["inline_numbers"],
            "n_repeats_per_epoch": job["n_repeats"],
            "quick_run": QUICK_RUN,
            "n_epochs": n_epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": settings["learning_rate"],
            "warmup_epochs": settings["warmup_epochs"],
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "AdamW",
            "schedule": "linear warm-up then cosine annealing, per epoch",
            "loss": "cross-entropy, no class weights",
            "augmentation": {"horizontal_flip_probability": FLIP_PROBABILITY, "noise_std": NOISE_STD,
                             "rotation_degrees": 0},
            "split_index_ranges": split,
            "normalization": normalization,
            "best_epoch": best_epoch,
            "training_minutes": training_minutes,
            "checkpoint": str(checkpoint_path),
            "environment": environment,
        }
        save_checkpoint(checkpoint_path, best_state, config, history, best_epoch)
        history_name = f"history_{round(job['fraction'] * 100):03d}_seed{job['seed']}.csv"
        pd.DataFrame(history).to_csv(run_dir / history_name, index=False)
        summary_rows.append({"fraction": job["fraction"], "seed": job["seed"], "n_labeled": job["n_labeled"],
                             "best_epoch": best_epoch, "val_mIoU": best_val_miou, "minutes": training_minutes})
        message = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {job_label} | best epoch {best_epoch} | "
                   f"val mIoU {best_val_miou:.4f} | {training_minutes:.1f} min | {checkpoint_path}")
        with open(progress_path, "a") as file:
            file.write(message + "\\n")
        print(message, flush=True)
        del model, optimizer, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()
"""))

cells.append(markdown_cell("""
    ## Summary
    Best validation mIoU per job (validation block only; the tests are in notebook 15).
"""))
cells.append(code_cell("""
    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_csv(run_dir / "summary.csv", index=False)
    save_json({"model": MODEL_NAME, "quick_run": QUICK_RUN, "jobs": summary_rows, "environment": environment},
              run_dir / "summary.json")
    summary_table
"""))

write_notebook(cells, NOTEBOOK_PATH)
print("Wrote", NOTEBOOK_PATH)

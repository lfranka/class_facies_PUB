"""Build 07_avaliacao_testes.ipynb: one-time evaluation on test 1 and test 2.

Run from the project root:
    python scripts/build_07_avaliacao_testes.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("07_avaliacao_testes.ipynb")

cells = []

cells.append(markdown_cell("""
    # 07 - Evaluation on test 1 and test 2

    Scores every trained model on the validation block and on the two official test
    volumes, on exactly the same pixels:

    - **Networks, main protocol** (U-Net and SegFormer-B1, trained on inlines 350–700, weights
      of the best validation epoch), seeds `NETWORK_SEEDS`. Every inline and every crossline of
      each volume is predicted as a whole section; metrics are reported per direction.
    - **Networks, other training protocols**: the U-Net trained on random sections (notebook
      02, `SPLIT_MODE = "random"`, seed 0); the last-epoch models of notebook 08, trained on
      inlines 350–700 (control, seed 0) or on all inlines 300–700 (protocol of the benchmark,
      seeds 0–4); and the rotation variant (random rotation of ±10° added to the augmentation,
      as in the reference code), in the main protocol (seeds 0–4) and in the protocol of the
      benchmark (seed 0).
    - **Classical baselines** of `05_baselines_classicos.ipynb` (depth only, logistic
      regression, Random Forest with and without depth, Random Forest with a random split):
      saved models are loaded; missing ones are refitted from the same pixel sample and seed,
      and the validation scores are checked against notebook 05.
    - **Reference model** of Alaudah et al. (2019), retrained with the official code, if
      `scripts/evaluate_reference_model.py` has scored it (its confusion matrices are read).

    Models trained on sections of the validation block (random sections, all inlines, and the
    random-split Random Forest) get no validation score. Model configurations were frozen on
    2026-12-01, before this notebook first ran; the rotation variant was added on 2026-12-04,
    following the course feedback, and trained before any of its test scores existed. Test 2
    is never used to choose models or hyperparameters. Missing checkpoints are skipped. Needs notebooks 01, 03 and the
    checkpoints of 02, 06 and 08.
"""))

cells.append(markdown_cell("""
    ## Imports
"""))
cells.append(code_cell("""
    import random
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from utils.attributes import attribute_paths, load_attribute_volumes
    from utils.data import CROSSLINE, INLINE, get_section
    from utils.evaluation import (load_network, predict_depth_only_volume, predict_network_volume,
                                  predict_pixel_model_volume)
    from utils.io import load_json, make_run_dir, save_json
    from utils.metrics import confusion_matrix, summarize_metrics
    from utils.plot import (FACIES_NAMES, LABEL_FONT_SIZE, apply_style, plot_baseline_scores, plot_class_score_heatmaps,
                            plot_model_predictions, plot_seed_scores, save_figure, section_extent)
    from utils.tabular import (depth_lookup_table, fit_or_load_model, gather_features, make_random_forest,
                               predict_in_chunks, sample_pixel_positions, sort_positions)
    from utils.train import get_device, set_seed

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
    The baseline settings are copied from notebook 05, so a refitted model is the same model.
    The reference scores of Alaudah et al. (2019) are those of their Table 2 (test 1 and
    test 2 together, inlines and crosslines).
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    TRAIN_SEISMIC_PATH = RAW_VOLUME_DIR / "train" / "train_seismic.npy"
    TRAIN_LABELS_PATH = RAW_VOLUME_DIR / "train" / "train_labels.npy"
    TEST_PATHS = {
        "test1": (RAW_VOLUME_DIR / "test_once" / "test1_seismic.npy", RAW_VOLUME_DIR / "test_once" / "test1_labels.npy"),
        "test2": (RAW_VOLUME_DIR / "test_once" / "test2_seismic.npy", RAW_VOLUME_DIR / "test_once" / "test2_labels.npy"),
    }
    SPLIT_PATH = Path("data/processed/split.json")
    NORMALIZATION_PATH = Path("data/processed/normalization.json")
    ATTRIBUTE_DIR = Path("data/processed/attributes")
    CHECKPOINT_DIR = Path("checkpoints")
    RESULTS_BASE_DIR = Path("results/07_test")
    REFERENCE_RESULTS_DIR = Path("results/reference_alaudah")

    N_CLASSES = 6
    NETWORK_NAMES = ["unet", "segformer"]
    NETWORK_SEEDS = [0, 1, 2, 3, 4]  # protocol seeds of the main protocol
    DIRECTIONS = [INLINE, CROSSLINE]
    NETWORK_LABELS = {"unet": "U-Net", "segformer": "SegFormer-B1"}
    DIRECTION_LABELS = {INLINE: "inlines", CROSSLINE: "crosslines"}

    # Training protocols. The main one ("block_best") keeps plain model labels.
    MAIN_VARIANT = "block_best"
    VARIANT_LABELS = {
        "block_best": "train 350–700, best val. epoch",
        "random_best": "random sections",
        "block_last": "train 350–700, last epoch",
        "all_last": "train 300–700, last epoch",
        "rotation_best": "train 350–700 + rotation, best val. epoch",
        "all_last_rotation": "train 300–700 + rotation, last epoch",
    }
    # Checkpoint names: <network><tag>_seed<k>.pt
    VARIANT_CHECKPOINT_TAGS = {
        "block_best": "",
        "random_best": "_random",
        "block_last": "_block_last",
        "all_last": "_all_last",
        "rotation_best": "_rotation",
        "all_last_rotation": "_all_last_rotation",
    }
    # Other training protocols: (network, variant, seeds)
    EXTRA_RUN_SEED = 0  # seed of the single-seed comparisons
    OTHER_PROTOCOL_RUNS = [
        ("unet", "random_best", [0]),
        ("unet", "block_last", [0]),
        ("segformer", "block_last", [0]),
        ("unet", "all_last", [0, 1, 2, 3, 4]),
        ("segformer", "all_last", [0, 1, 2, 3, 4]),
        ("unet", "rotation_best", [0, 1, 2, 3, 4]),
        ("segformer", "rotation_best", [0, 1, 2, 3, 4]),
        ("unet", "all_last_rotation", [0]),
        ("segformer", "all_last_rotation", [0]),
    ]
    # Models trained on sections or pixels of the validation block: no validation score
    VAL_IN_TRAINING = ["random_best", "all_last", "all_last_rotation", "rf_random_split"]
    # Variants whose checkpoint stores validation scores on the validation block
    VALIDATION_CHECK_VARIANTS = ["block_best", "rotation_best"]

    # Classical baselines: same settings and seed as notebook 05
    BASELINE_SEED = 0
    N_TRAIN_PIXELS = 500_000
    N_RANDOM_EVAL_PIXELS = 500_000
    RF_N_TREES = 100
    RF_MAX_DEPTH = 20
    RF_MIN_SAMPLES_LEAF = 10
    RF_MAX_SAMPLES = 0.4
    LOGISTIC_MAX_ITER = 1000
    N_JOBS = -1
    CHUNK_INLINES = 20  # inlines per prediction chunk of the pixel classifiers
    MODEL_FILES = {
        "logistic": CHECKPOINT_DIR / f"logistic_attributes_seed{BASELINE_SEED}.joblib",
        "rf": CHECKPOINT_DIR / f"rf_attributes_seed{BASELINE_SEED}.joblib",
        "rf_depth": CHECKPOINT_DIR / f"rf_attributes_depth_seed{BASELINE_SEED}.joblib",
        "rf_random_split": CHECKPOINT_DIR / f"rf_attributes_random_split_seed{BASELINE_SEED}.joblib",
    }
    BASELINE_LABELS = {
        "depth_only": "Depth only",
        "logistic": "Logistic regression",
        "rf": "RF (attributes)",
        "rf_depth": "RF (attributes + depth)",
        "rf_random_split": "RF (attributes), random split",
    }
    # Validation mIoU printed by notebook 05 (run of 2026-11-09), for the refit check
    EXPECTED_VAL_MIOU = {"depth_only": 0.2268, "logistic": 0.2238, "rf": 0.2820, "rf_depth": 0.4155}
    REFIT_TOLERANCE = 0.002
    # mIoU of the random-split Random Forest on its own random pixels (notebook 05)
    RF_RANDOM_SPLIT_ESTIMATE = 0.3324

    # Reference model: official code of the benchmark, scored by scripts/evaluate_reference_model.py
    REFERENCE_LABEL = "Alaudah et al. (2019), official code"
    PAPER_LABEL = "Alaudah et al. (2019), paper (Table 2)"
    PAPER_SCORES = {"PA": 0.905, "MCA": 0.817, "FWIU": 0.832, "CA Scruff": 0.67, "CA Zechstein": 0.60}
    BENCHMARK_COLUMNS = ["PA", "MCA", "FWIU", "mIoU", "CA Scruff", "CA Zechstein"]

    SET_LABELS = {"val": "Validation", "test1": "Test 1", "test2": "Test 2"}
    TEST_SETS = ["test1", "test2"]
    BOTH_TESTS_LABEL = "Test 1 + Test 2"
    # Survey numbers (inline, crossline) of the first trace of each evaluated volume
    FIRST_NUMBERS = {"val": (300, 300), "test1": (100, 300), "test2": (100, 1001)}
    # Sections shown in the prediction figures: (set, direction, survey number)
    EXAMPLE_SECTIONS = [("test1", INLINE, 200), ("test2", CROSSLINE, 1100)]
    FIGURE_SEED = 0  # seed shown in the single-seed figures
    AMPLITUDE_CLIP_PERCENTILE = 99
"""))

cells.append(markdown_cell("""
    ## Seeds
    `rng` repeats the draws of notebook 05 in the same order (training sample, then the
    random-split sample), so refitted baselines see the same pixels.
"""))
cells.append(code_cell("""
    set_seed(BASELINE_SEED)
    random.seed(BASELINE_SEED)
    rng = np.random.default_rng(BASELINE_SEED)
"""))

cells.append(markdown_cell("""
    ## Output folder and device
"""))
cells.append(code_cell("""
    run_dir = make_run_dir(RESULTS_BASE_DIR, "test_eval")
    figures_dir = run_dir / "figures"
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print("Outputs of this run:", run_dir)
    print("Device:", device)
"""))

cells.append(markdown_cell("""
    ## Data
    The validation block is a slice of the training volume (memory-mapped, nothing is
    copied); test volumes are read as they are. Each set keeps its seismic, labels and
    attribute volumes, shape (inline, crossline, depth).
"""))
cells.append(code_cell("""
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    normalization = load_json(NORMALIZATION_PATH)
    train_seismic = np.load(TRAIN_SEISMIC_PATH, mmap_mode="r")
    train_labels = np.load(TRAIN_LABELS_PATH)
    train_attributes = load_attribute_volumes(attribute_paths(ATTRIBUTE_DIR, "train"))
    val_start, val_stop = split["val"]

    val_attributes = {}
    for name in train_attributes:
        val_attributes[name] = train_attributes[name][val_start:val_stop]
    eval_sets = {"val": {"seismic": train_seismic[val_start:val_stop],
                         "labels": train_labels[val_start:val_stop],
                         "attributes": val_attributes}}
    for set_name in TEST_PATHS:
        seismic_path, labels_path = TEST_PATHS[set_name]
        eval_sets[set_name] = {"seismic": np.load(seismic_path, mmap_mode="r"),
                               "labels": np.load(labels_path),
                               "attributes": load_attribute_volumes(attribute_paths(ATTRIBUTE_DIR, set_name))}
    for set_name in eval_sets:
        print(f"{SET_LABELS[set_name]:10s} shape {eval_sets[set_name]['seismic'].shape}")
"""))

cells.append(markdown_cell("""
    ## Networks to evaluate
    One entry per checkpoint: (network, training protocol, seed, checkpoint name). The main
    protocol comes first, all seeds; then the other protocols.
"""))
cells.append(code_cell("""
    network_runs = []
    for model_name in NETWORK_NAMES:
        for seed in NETWORK_SEEDS:
            network_runs.append((model_name, MAIN_VARIANT, seed, f"{model_name}_seed{seed}"))
    for model_name, variant, seeds in OTHER_PROTOCOL_RUNS:
        for seed in seeds:
            checkpoint_name = f"{model_name}{VARIANT_CHECKPOINT_TAGS[variant]}_seed{seed}"
            network_runs.append((model_name, variant, seed, checkpoint_name))
    for model_name, variant, seed, checkpoint_name in network_runs:
        status = "found" if (CHECKPOINT_DIR / f"{checkpoint_name}.pt").exists() else "MISSING (skipped)"
        print(f"{checkpoint_name:28s} {VARIANT_LABELS[variant]:32s} {status}")
"""))

cells.append(markdown_cell("""
    ## Networks: predict every section of every set
    One record per (checkpoint, direction, set) with its confusion matrix and prediction
    time. Each network uses the normalization stored in its checkpoint (all were computed on
    inlines 350–700). Predicted label volumes are saved as uint8 `.npy` for the later
    analyses (lateral continuity, ensemble).
"""))
cells.append(code_cell("""
    records = []
    network_info = {}
    for model_name, variant, seed, checkpoint_name in network_runs:
        checkpoint_path = CHECKPOINT_DIR / f"{checkpoint_name}.pt"
        if not checkpoint_path.exists():
            continue
        model, checkpoint = load_network(checkpoint_path, N_CLASSES, device)
        checkpoint_normalization = checkpoint["config"]["normalization"]
        if checkpoint_normalization["mean"] != normalization["mean"] or checkpoint_normalization["std"] != normalization["std"]:
            print("Note: normalization of", checkpoint_name, "differs from", NORMALIZATION_PATH)
        network_info[checkpoint_name] = {"network": model_name, "variant": variant, "seed": seed,
                                         "best_epoch": checkpoint["best_epoch"], "history": checkpoint["history"],
                                         "parameters": checkpoint["config"]["parameters"],
                                         "training_minutes": checkpoint["config"]["training_minutes"]}
        run_label = NETWORK_LABELS[model_name]
        if variant != MAIN_VARIANT:
            run_label = f"{run_label}, {VARIANT_LABELS[variant]}"
        for set_name in eval_sets:
            for direction in DIRECTIONS:
                predicted, seconds = predict_network_volume(model, eval_sets[set_name]["seismic"],
                                                            checkpoint_normalization, direction, device)
                np.save(predictions_dir / f"{checkpoint_name}_{set_name}_{direction}.npy", predicted)
                matrix = confusion_matrix(predicted, eval_sets[set_name]["labels"], N_CLASSES)
                records.append({"model": f"{run_label} ({DIRECTION_LABELS[direction]})", "run": checkpoint_name,
                                "run_label": run_label, "family": model_name, "variant": variant, "seed": seed,
                                "direction": direction, "set": set_name, "confusion": matrix, "seconds": seconds})
                print(f"{checkpoint_name:26s} | {set_name:5s} | {direction:9s} | "
                      f"mIoU {summarize_metrics(matrix, FACIES_NAMES)['mIoU']:.4f} | {seconds:.1f} s")
        del model
        torch.cuda.empty_cache()
"""))

cells.append(markdown_cell("""
    ## Check: validation scores match the training run
    For the main protocol and the rotation variant, the validation mIoU recomputed here,
    section by section, must match the value stored in the checkpoint history at the selected
    epoch (small differences come only from non-deterministic GPU kernels). The other protocols
    have no stored score on the validation block.
"""))
cells.append(code_cell("""
    for record in records:
        if record["set"] != "val" or record["variant"] not in VALIDATION_CHECK_VARIANTS:
            continue
        info = network_info[record["run"]]
        stored = info["history"][info["best_epoch"] - 1][f"val_miou_{record['direction']}"]
        recomputed = summarize_metrics(record["confusion"], FACIES_NAMES)["mIoU"]
        print(f"{record['model']:28s} seed {record['seed']} | stored {stored:.4f} | "
              f"recomputed {recomputed:.4f} | difference {recomputed - stored:+.4f}")
"""))

cells.append(markdown_cell("""
    ## Classical baselines: training samples and models
    Same calls and order as notebook 05.
"""))
cells.append(code_cell("""
    train_positions = sort_positions(sample_pixel_positions(train_seismic.shape, split["train"], N_TRAIN_PIXELS, rng))
    train_features = gather_features(train_seismic, train_attributes, train_positions, include_depth=True)
    train_targets = train_labels[train_positions]
    n_attributes = train_features.shape[1] - 1  # the last column is depth

    whole_volume = [0, train_seismic.shape[0]]
    random_positions = sample_pixel_positions(train_seismic.shape, whole_volume,
                                              N_TRAIN_PIXELS + N_RANDOM_EVAL_PIXELS, rng)
    random_train = sort_positions((random_positions[0][:N_TRAIN_PIXELS], random_positions[1][:N_TRAIN_PIXELS],
                                   random_positions[2][:N_TRAIN_PIXELS]))
    random_train_features = gather_features(train_seismic, train_attributes, random_train, include_depth=False)

    train_start, train_stop = split["train"]
    depth_table = depth_lookup_table(train_labels[train_start:train_stop], N_CLASSES)

    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=LOGISTIC_MAX_ITER))
    logistic, _ = fit_or_load_model(logistic, train_features[:, :n_attributes], train_targets, MODEL_FILES["logistic"])
    rf = make_random_forest(RF_N_TREES, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, RF_MAX_SAMPLES, BASELINE_SEED, N_JOBS)
    rf, _ = fit_or_load_model(rf, train_features[:, :n_attributes], train_targets, MODEL_FILES["rf"])
    rf_depth = make_random_forest(RF_N_TREES, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, RF_MAX_SAMPLES, BASELINE_SEED, N_JOBS)
    rf_depth, _ = fit_or_load_model(rf_depth, train_features, train_targets, MODEL_FILES["rf_depth"])
    rf_random = make_random_forest(RF_N_TREES, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, RF_MAX_SAMPLES, BASELINE_SEED, N_JOBS)
    rf_random, _ = fit_or_load_model(rf_random, random_train_features, train_labels[random_train],
                                     MODEL_FILES["rf_random_split"])
    # (model, uses depth) for each pixel classifier
    pixel_models = {"logistic": (logistic, False), "rf": (rf, False), "rf_depth": (rf_depth, True),
                    "rf_random_split": (rf_random, False)}
"""))

cells.append(markdown_cell("""
    ## Classical baselines: predict every pixel of every set
"""))
cells.append(code_cell("""
    for set_name in eval_sets:
        current = eval_sets[set_name]
        predicted = predict_depth_only_volume(depth_table, current["seismic"].shape)
        np.save(predictions_dir / f"depth_only_{set_name}.npy", predicted)
        records.append({"model": BASELINE_LABELS["depth_only"], "run": "depth_only",
                        "run_label": BASELINE_LABELS["depth_only"], "family": "depth_only", "variant": "depth_only",
                        "seed": BASELINE_SEED, "direction": "pixel", "set": set_name,
                        "confusion": confusion_matrix(predicted, current["labels"], N_CLASSES), "seconds": 0.0})
        for model_key in pixel_models:
            model, uses_depth = pixel_models[model_key]
            predicted = predict_pixel_model_volume(model, current["seismic"], current["attributes"],
                                                   uses_depth, CHUNK_INLINES)
            np.save(predictions_dir / f"{model_key}_{set_name}.npy", predicted)
            matrix = confusion_matrix(predicted, current["labels"], N_CLASSES)
            records.append({"model": BASELINE_LABELS[model_key], "run": model_key, "run_label": BASELINE_LABELS[model_key],
                            "family": model_key, "variant": model_key, "seed": BASELINE_SEED, "direction": "pixel",
                            "set": set_name, "confusion": matrix, "seconds": None})
            print(f"{model_key:16s} | {set_name:5s} | mIoU {summarize_metrics(matrix, FACIES_NAMES)['mIoU']:.4f}")
"""))

cells.append(markdown_cell("""
    ## Check: refitted baselines reproduce notebook 05
    Validation mIoU of each baseline against the value printed by notebook 05. (The
    random-split model is checked only through its fit; its notebook-05 score was measured
    on random pixels, not on the validation block.)
"""))
cells.append(code_cell("""
    for record in records:
        if record["set"] == "val" and record["family"] in EXPECTED_VAL_MIOU:
            recomputed = summarize_metrics(record["confusion"], FACIES_NAMES)["mIoU"]
            expected = EXPECTED_VAL_MIOU[record["family"]]
            status = "OK" if abs(recomputed - expected) <= REFIT_TOLERANCE else "DIFFERENT"
            print(f"{record['model']:32s} expected {expected:.4f} | recomputed {recomputed:.4f} | {status}")
"""))

cells.append(markdown_cell("""
    ## Reference model of Alaudah et al. (2019)
    Confusion matrices written by `scripts/evaluate_reference_model.py` (newest run folder).
    The reference model has no validation score here: it was trained on random sections of
    the whole training volume.
"""))
cells.append(code_cell("""
    reference_files = sorted(REFERENCE_RESULTS_DIR.glob("*/our_confusion_matrices.json"))
    if len(reference_files) == 0:
        print("No scored reference model in", REFERENCE_RESULTS_DIR)
    else:
        reference_path = reference_files[-1]
        print("Reference model scores:", reference_path)
        for reference_record in load_json(reference_path)["records"]:
            records.append({"model": f"{REFERENCE_LABEL} ({DIRECTION_LABELS[reference_record['direction']]})",
                            "run": "reference", "run_label": REFERENCE_LABEL, "family": "reference",
                            "variant": "reference", "seed": None, "direction": reference_record["direction"],
                            "set": reference_record["set"], "confusion": np.array(reference_record["confusion"]),
                            "seconds": reference_record["seconds"]})
"""))

cells.append(markdown_cell("""
    ## Metrics table
    One row per (model, seed, set) with all block metrics; saved as CSV, with the confusion
    matrices in JSON. `val_in_training` marks the validation rows of models trained on the
    validation block; those scores are kept in the CSV but left out of every summary.
"""))
cells.append(code_cell("""
    rows = []
    confusion_records = []
    for record in records:
        row = {"model": record["model"], "run": record["run"], "variant": record["variant"], "seed": record["seed"],
               "direction": record["direction"], "set": SET_LABELS[record["set"]],
               "val_in_training": record["set"] == "val" and record["variant"] in VAL_IN_TRAINING,
               "prediction_seconds": record["seconds"]}
        row.update(summarize_metrics(record["confusion"], FACIES_NAMES))
        rows.append(row)
        confusion_records.append({"model": record["model"], "run": record["run"], "seed": record["seed"],
                                  "set": record["set"], "confusion": record["confusion"].tolist()})
    metrics_table = pd.DataFrame(rows)
    metrics_table.to_csv(run_dir / "test_metrics.csv", index=False)
    save_json({"records": confusion_records, "network_seeds": NETWORK_SEEDS}, run_dir / "confusion_matrices.json")
    clean_table = metrics_table[~metrics_table["val_in_training"]]
    print(len(metrics_table), "rows;", int(metrics_table["val_in_training"].sum()), "validation rows left out of summaries")
"""))

cells.append(markdown_cell("""
    ## Mean and spread over seeds
    For each model and set: mean and standard deviation over the seeds (a single run has no
    standard deviation). Saved as CSV; the table shows mIoU.
"""))
cells.append(code_cell("""
    main_columns = ["PA", "MCA", "FWIU", "mIoU", "F1 macro"]
    iou_columns = []
    for name in FACIES_NAMES:
        iou_columns.append(f"IoU {name}")
    summary_columns = main_columns + iou_columns
    grouped = clean_table.groupby(["model", "set"], sort=False)
    seed_means = grouped[summary_columns].mean()
    seed_stds = grouped[summary_columns].std()
    n_runs = grouped.size().rename("n_runs")
    seed_summary = seed_means.join(seed_stds, rsuffix=" std").join(n_runs).reset_index()
    seed_summary.to_csv(run_dir / "test_metrics_seed_summary.csv", index=False)

    set_order = [SET_LABELS["val"], SET_LABELS["test1"], SET_LABELS["test2"]]
    miou_mean = seed_summary.pivot_table(index="model", columns="set", values="mIoU", sort=False)[set_order]
    miou_std = seed_summary.pivot_table(index="model", columns="set", values="mIoU std", sort=False, dropna=False)
    miou_mean.round(3)
"""))

cells.append(markdown_cell("""
    ## Standard deviation of mIoU over seeds (main protocol)
"""))
cells.append(code_cell("""
    miou_std.dropna(how="all").round(3)
"""))

cells.append(markdown_cell("""
    ## Figure: mIoU on validation, test 1 and test 2 (seed 0)
    Networks of the main protocol first, then the baselines; models trained on the validation
    block are left out.
"""))
cells.append(code_cell("""
    figure_models = []
    for model_name in NETWORK_NAMES:
        for direction in DIRECTIONS:
            figure_models.append(f"{NETWORK_LABELS[model_name]} ({DIRECTION_LABELS[direction]})")
    for model_key in ["rf_depth", "rf", "logistic", "depth_only"]:
        figure_models.append(BASELINE_LABELS[model_key])

    scores = {}
    for model_label in figure_models:
        selected = metrics_table[(metrics_table["model"] == model_label)
                                 & ((metrics_table["seed"] == FIGURE_SEED) | (metrics_table["seed"] == BASELINE_SEED))]
        if len(selected) == 0:
            continue
        scores[model_label] = {}
        for set_name in SET_LABELS:
            scores[model_label][SET_LABELS[set_name]] = float(selected[selected["set"] == SET_LABELS[set_name]]["mIoU"].iloc[0])
    fig = plot_baseline_scores(scores, list(SET_LABELS.values()), xlabel="mIoU")
    save_figure(fig, figures_dir / f"miou_validation_test1_test2_seed{FIGURE_SEED}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: mIoU of every seed (main protocol)
    One dot per seed, a tick at the mean; the score axis is zoomed.
"""))
cells.append(code_cell("""
    seed_scores = {}
    for model_name in NETWORK_NAMES:
        for direction in DIRECTIONS:
            model_label = f"{NETWORK_LABELS[model_name]} ({DIRECTION_LABELS[direction]})"
            seed_scores[model_label] = {}
            for set_name in set_order:
                selected = clean_table[(clean_table["model"] == model_label) & (clean_table["set"] == set_name)]
                seed_scores[model_label][set_name] = selected["mIoU"].tolist()
    fig = plot_seed_scores(seed_scores, set_order, xlabel="mIoU")
    save_figure(fig, figures_dir / "miou_validation_test1_test2_all_seeds.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: IoU per facies on test 1 and test 2 (mean over seeds)
"""))
cells.append(code_cell("""
    heatmap_tables = {}
    for set_name in TEST_SETS:
        table_rows = []
        for model_label in scores:
            selected = seed_summary[(seed_summary["model"] == model_label) & (seed_summary["set"] == SET_LABELS[set_name])]
            table_rows.append(selected[iou_columns].iloc[0].to_numpy())
        heatmap_tables[SET_LABELS[set_name]] = np.array(table_rows)
    fig = plot_class_score_heatmaps(heatmap_tables, list(scores.keys()), "IoU")
    save_figure(fig, figures_dir / "iou_per_facies_test1_test2_mean_of_seeds.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figures: predictions on one section of each test volume (seed 0)
    Networks are shown with the prediction made along the direction of the displayed section.
"""))
cells.append(code_cell("""
    for set_name, direction, survey_number in EXAMPLE_SECTIONS:
        first_inline, first_crossline = FIRST_NUMBERS[set_name]
        if direction == INLINE:
            index = survey_number - first_inline
            first_trace, xlabel = first_crossline, "Crossline"
        else:
            index = survey_number - first_crossline
            first_trace, xlabel = first_inline, "Inline"
        seismic_section = get_section(eval_sets[set_name]["seismic"], direction, index)
        label_section = get_section(eval_sets[set_name]["labels"], direction, index)
        panels = {}
        for model_key in ["depth_only", "rf_depth"]:
            volume = np.load(predictions_dir / f"{model_key}_{set_name}.npy", mmap_mode="r")
            panels[BASELINE_LABELS[model_key]] = get_section(volume, direction, index)
        for model_name in NETWORK_NAMES:
            path = predictions_dir / f"{model_name}_seed{FIGURE_SEED}_{set_name}_{direction}.npy"
            if path.exists():
                volume = np.load(path, mmap_mode="r")
                panels[NETWORK_LABELS[model_name]] = get_section(volume, direction, index)
        extent = section_extent(first_trace, seismic_section.shape[1], seismic_section.shape[0])
        clip = float(np.percentile(np.abs(seismic_section), AMPLITUDE_CLIP_PERCENTILE))
        fig = plot_model_predictions(seismic_section, label_section, panels, extent, clip, xlabel)
        fig.suptitle(f"{SET_LABELS[set_name]}, {direction} {survey_number}", fontsize=LABEL_FONT_SIZE)
        save_figure(fig, figures_dir / f"predictions_{set_name}_{direction}_{survey_number}_seed{FIGURE_SEED}.pdf")
        plt.show()
"""))

cells.append(markdown_cell("""
    ## Optimism of a random split
    Score that each random-split model reports on its own held-out data (random sections for
    the U-Net, random pixels for the Random Forest) against the score of the same method on
    the validation block and on the test volumes. U-Net scores average the two directions;
    the spatial U-Net is seed 0, like the random-split one.
"""))
cells.append(code_cell("""
    # run name -> (label, score on its own held-out data)
    optimism_runs = {}
    unet_block_run = f"unet_seed{EXTRA_RUN_SEED}"
    for run_name in ["unet_random_seed0", unet_block_run]:
        if run_name in network_info:
            info = network_info[run_name]
            label = NETWORK_LABELS["unet"] + ", " + VARIANT_LABELS[info["variant"]]
            optimism_runs[run_name] = (label, info["history"][info["best_epoch"] - 1]["val_miou"])
    optimism_runs["rf_random_split"] = (BASELINE_LABELS["rf_random_split"], RF_RANDOM_SPLIT_ESTIMATE)
    optimism_runs["rf"] = (BASELINE_LABELS["rf"], EXPECTED_VAL_MIOU["rf"])

    optimism_rows = []
    for run_name in optimism_runs:
        label, estimate = optimism_runs[run_name]
        row = {"model": label, "own held-out estimate": estimate}
        for set_name in ["val", "test1", "test2"]:
            selected = clean_table[(clean_table["run"] == run_name) & (clean_table["set"] == SET_LABELS[set_name])]
            # mean over directions; no score on the validation block for models trained on it
            if len(selected) > 0:
                row[SET_LABELS[set_name]] = float(selected["mIoU"].mean())
            else:
                row[SET_LABELS[set_name]] = np.nan
        optimism_rows.append(row)
    optimism_table = pd.DataFrame(optimism_rows)
    optimism_table.to_csv(run_dir / "random_split_optimism.csv", index=False)
    optimism_table.round(3)
"""))

cells.append(markdown_cell("""
    ## Benchmark format: test 1 and test 2 together
    Alaudah et al. (2019) pool both test sets and, for section models, both directions (each
    pixel counted once per direction). Confusion matrices are summed in the same way, per test
    set and for both sets together; pixel classifiers count each pixel once. Main-protocol
    networks are shown as mean over seeds.
"""))
cells.append(code_cell("""
    pooled = {}
    for record in records:
        if record["set"] not in TEST_SETS:
            continue
        if record["run"] not in pooled:
            pooled[record["run"]] = {"run_label": record["run_label"], "variant": record["variant"], "seed": record["seed"],
                                     "test1": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64),
                                     "test2": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)}
        pooled[record["run"]][record["set"]] = pooled[record["run"]][record["set"]] + record["confusion"]

    benchmark_rows = []
    for run_name in pooled:
        entry = pooled[run_name]
        scopes = {SET_LABELS["test1"]: entry["test1"], SET_LABELS["test2"]: entry["test2"],
                  BOTH_TESTS_LABEL: entry["test1"] + entry["test2"]}
        for scope in scopes:
            row = {"model": entry["run_label"], "run": run_name, "variant": entry["variant"], "seed": entry["seed"],
                   "scope": scope}
            row.update(summarize_metrics(scopes[scope], FACIES_NAMES))
            benchmark_rows.append(row)
    benchmark_table = pd.DataFrame(benchmark_rows)
    benchmark_table.to_csv(run_dir / "benchmark_format_metrics.csv", index=False)

    both_tests = benchmark_table[benchmark_table["scope"] == BOTH_TESTS_LABEL]
    benchmark_summary = both_tests.groupby("model", sort=False)[BENCHMARK_COLUMNS].mean()
    benchmark_summary["n_runs"] = both_tests.groupby("model", sort=False).size()
    benchmark_summary.loc[PAPER_LABEL] = pd.Series(PAPER_SCORES)
    benchmark_summary.round(3)
"""))

cells.append(markdown_cell("""
    ## Figure: training protocols, mIoU on test 1 and test 2 (seed 0)
    Both directions pooled per test set. Same seed for every network, so the bars differ only
    by the training inlines and the epoch kept; the reference model is added when scored.
"""))
cells.append(code_cell("""
    # figure label -> run name
    protocol_runs = {}
    for model_name in NETWORK_NAMES:
        for variant in [MAIN_VARIANT, "block_last", "all_last", "rotation_best", "all_last_rotation"]:
            run_name = f"{model_name}{VARIANT_CHECKPOINT_TAGS[variant]}_seed{FIGURE_SEED}"
            if run_name in pooled:
                protocol_runs[f"{NETWORK_LABELS[model_name]}, {VARIANT_LABELS[variant]}"] = run_name
    if "reference" in pooled:
        protocol_runs[REFERENCE_LABEL] = "reference"

    protocol_scores = {}
    for model_label in protocol_runs:
        protocol_scores[model_label] = {}
        for set_name in TEST_SETS:
            selected = benchmark_table[(benchmark_table["run"] == protocol_runs[model_label])
                                       & (benchmark_table["scope"] == SET_LABELS[set_name])]
            protocol_scores[model_label][SET_LABELS[set_name]] = float(selected["mIoU"].iloc[0])
    fig = plot_baseline_scores(protocol_scores, [SET_LABELS["test1"], SET_LABELS["test2"]], xlabel="mIoU")
    save_figure(fig, figures_dir / f"training_protocols_miou_test1_test2_seed{FIGURE_SEED}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Training protocols: mean and spread over seeds, both directions pooled
    mIoU per test set with inlines and crosslines pooled (as in the benchmark format), mean and
    standard deviation over the seeds of each protocol. Saved as CSV.
"""))
cells.append(code_cell("""
    per_test = benchmark_table[benchmark_table["scope"] != BOTH_TESTS_LABEL]
    protocol_grouped = per_test.groupby(["model", "scope"], sort=False)["mIoU"]
    protocol_summary = pd.DataFrame({"mIoU mean": protocol_grouped.mean(), "mIoU std": protocol_grouped.std(),
                                     "n_runs": protocol_grouped.size()}).reset_index()
    protocol_summary.to_csv(run_dir / "protocol_seed_summary.csv", index=False)
    protocol_summary.pivot_table(index="model", columns="scope", values=["mIoU mean", "mIoU std"], sort=False).round(3)
"""))

cells.append(markdown_cell("""
    ## Summary
    Mean mIoU per set (and spread over seeds), cost of each network, drop from validation to
    test 2, and the benchmark-format table.
"""))
cells.append(code_cell("""
    summary = {"network_seeds": NETWORK_SEEDS, "mIoU_mean": {}, "mIoU_std": {}, "networks": {},
               "benchmark_format": {}}
    for model_label in miou_mean.index:
        summary["mIoU_mean"][model_label] = {}
        summary["mIoU_std"][model_label] = {}
        for column in set_order:
            summary["mIoU_mean"][model_label][column] = float(miou_mean.loc[model_label, column])
            if model_label in miou_std.index and column in miou_std.columns:
                summary["mIoU_std"][model_label][column] = float(miou_std.loc[model_label, column])
        values = miou_mean.loc[model_label]
        print(f"{model_label:52s} val {values.iloc[0]:.3f} | test 1 {values.iloc[1]:.3f} | test 2 {values.iloc[2]:.3f} "
              f"| test 2 - val {values.iloc[2] - values.iloc[0]:+.3f}")
    for key in network_info:
        info = network_info[key]
        summary["networks"][key] = {"variant": info["variant"], "seed": info["seed"], "parameters": info["parameters"],
                                    "training_minutes": info["training_minutes"], "best_epoch": info["best_epoch"]}
        print(f"{key:28s} {info['parameters']:,} parameters | {info['training_minutes']:.1f} min of training "
              f"| epoch kept {info['best_epoch']}")
    for model_label in benchmark_summary.index:
        summary["benchmark_format"][model_label] = {}
        for column in BENCHMARK_COLUMNS:
            summary["benchmark_format"][model_label][column] = float(benchmark_summary.loc[model_label, column])
    save_json(summary, run_dir / "test_summary.json")
"""))

write_notebook(cells, NOTEBOOK_PATH)

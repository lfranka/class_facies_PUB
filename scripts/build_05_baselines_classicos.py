"""Build 05_baselines_classicos.ipynb: depth-only, logistic regression and Random Forest.

Run from the project root:
    python scripts/build_05_baselines_classicos.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("05_baselines_classicos.ipynb")

cells = []

cells.append(markdown_cell("""
    # 05 - Classical baselines: depth only, logistic regression and Random Forest

    Course item 2 (classical baseline) and part of item 4 (honest validation):

    - **Depth only**: most frequent facies at each depth sample of the training block, the
      best possible classifier that sees nothing but depth (H1 reference).
    - **Logistic regression** on the pixel attributes (minimum linear reference).
    - **Random Forest** on the attributes, and on the attributes plus depth (H1: how much
      does the depth coordinate add?).
    - **Random split**: the attribute Random Forest trained and evaluated on randomly drawn
      pixels of the whole training volume, to measure how optimistic a random split is
      compared with the spatial validation block.

    Models are trained on a random sample of pixels and evaluated on every pixel of the
    validation block. Test 1 and test 2 are evaluated later, once, in the test notebook.
    Needs `01_dados.ipynb` and `03_atributos.ipynb`.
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
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from utils.attributes import attribute_paths, load_attribute_volumes
    from utils.data import INLINE, get_section
    from utils.io import load_json, make_run_dir, save_json
    from utils.metrics import confusion_matrix, summarize_metrics
    from utils.plot import (FACIES_NAMES, apply_style, plot_baseline_scores, plot_model_predictions,
                            plot_permutation_importance, save_figure, section_extent)
    from utils.tabular import (block_features, depth_lookup_table, feature_names, fit_or_load_model,
                               gather_features, make_random_forest, predict_in_chunks,
                               sample_pixel_positions, section_features, sort_positions)

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
    Random Forest settings keep each saved model at a few hundred MB: trees see 40% of the
    sample each and leaves hold at least 10 pixels. No class weights, as for the networks.
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    TRAIN_SEISMIC_PATH = RAW_VOLUME_DIR / "train" / "train_seismic.npy"
    TRAIN_LABELS_PATH = RAW_VOLUME_DIR / "train" / "train_labels.npy"
    SPLIT_PATH = Path("data/processed/split.json")
    ATTRIBUTE_DIR = Path("data/processed/attributes")
    CHECKPOINT_DIR = Path("checkpoints")
    RESULTS_BASE_DIR = Path("results/05_baselines")

    N_CLASSES = 6
    N_TRAIN_PIXELS = 500_000  # random pixels of the training block
    N_RANDOM_EVAL_PIXELS = 500_000  # held-out random pixels for the random split

    RF_N_TREES = 100
    RF_MAX_DEPTH = 20
    RF_MIN_SAMPLES_LEAF = 10
    RF_MAX_SAMPLES = 0.4  # fraction of the sample drawn for each tree
    LOGISTIC_MAX_ITER = 1000
    N_JOBS = -1  # all CPU cores

    PERMUTATION_PIXELS = 50_000  # validation pixels used for permutation importance
    PERMUTATION_REPEATS = 5
    PERMUTATION_SCORING = "f1_macro"

    FIRST_INLINE = 300
    FIRST_CROSSLINE = 300
    AMPLITUDE_CLIP_PERCENTILE = 99

    SEED = 0
    MODEL_FILES = {
        "logistic": CHECKPOINT_DIR / f"logistic_attributes_seed{SEED}.joblib",
        "rf": CHECKPOINT_DIR / f"rf_attributes_seed{SEED}.joblib",
        "rf_depth": CHECKPOINT_DIR / f"rf_attributes_depth_seed{SEED}.joblib",
        "rf_random_split": CHECKPOINT_DIR / f"rf_attributes_random_split_seed{SEED}.joblib",
    }
    # Model names as used in figures and in the report
    MODEL_LABELS = {
        "depth_only": "Depth only",
        "logistic": "Logistic regression",
        "rf": "RF (attributes)",
        "rf_depth": "RF (attributes + depth)",
        "rf_random_split": "RF (attributes), random split",
    }
"""))

cells.append(markdown_cell("""
    ## Seeds
"""))
cells.append(code_cell("""
    random.seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
"""))

cells.append(markdown_cell("""
    ## Output folder
"""))
cells.append(code_cell("""
    run_dir = make_run_dir(RESULTS_BASE_DIR, f"seed{SEED}")
    figures_dir = run_dir / "figures"
    print("Outputs of this run:", run_dir)
"""))

cells.append(markdown_cell("""
    ## Data
"""))
cells.append(code_cell("""
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    seismic = np.load(TRAIN_SEISMIC_PATH, mmap_mode="r")  # (inline, crossline, depth)
    labels = np.load(TRAIN_LABELS_PATH)  # uint8, about 72 MB
    attribute_volumes = load_attribute_volumes(attribute_paths(ATTRIBUTE_DIR, "train"))
    train_start, train_stop = split["train"]
    val_start, val_stop = split["val"]
    names = feature_names(include_depth=True)
    n_attributes = len(names) - 1  # the last column is depth
    print("Features:", names)
"""))

cells.append(markdown_cell("""
    ## Training sample (spatial split)
    Random pixels of the training block, with all features; models without depth use the
    first columns only.
"""))
cells.append(code_cell("""
    train_positions = sort_positions(sample_pixel_positions(seismic.shape, split["train"], N_TRAIN_PIXELS, rng))
    train_features = gather_features(seismic, attribute_volumes, train_positions, include_depth=True)
    train_labels = labels[train_positions]
    sample_percentages = 100 * np.bincount(train_labels, minlength=N_CLASSES) / len(train_labels)
    print("Training sample:", train_features.shape)
    print("Class percentages in the sample:", np.round(sample_percentages, 2))
"""))

cells.append(markdown_cell("""
    ## Validation set
    Every pixel of the validation block (about 7.2 million).
"""))
cells.append(code_cell("""
    val_features = block_features(seismic, attribute_volumes, split["val"], include_depth=True)
    val_labels = labels[val_start:val_stop].reshape(-1)
    val_depth = val_features[:, -1].astype(int)
    print("Validation pixels:", val_features.shape)
"""))

cells.append(markdown_cell("""
    ## Depth-only baseline
    Lookup table built from all labels of the training block.
"""))
cells.append(code_cell("""
    depth_table = depth_lookup_table(labels[train_start:train_stop], N_CLASSES)
    depth_predictions = depth_table[val_depth]
    confusion = {"depth_only": confusion_matrix(depth_predictions, val_labels, N_CLASSES)}
    timings = {"depth_only": 0.0}
    print("Facies predicted at each depth (first and last samples):", depth_table[:5], depth_table[-5:])
"""))

cells.append(markdown_cell("""
    ## Logistic regression (attributes)
    Standardized attributes; multinomial logistic regression. Saved models are loaded
    instead of refitted (models are never overwritten).
"""))
cells.append(code_cell("""
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=LOGISTIC_MAX_ITER))
    logistic, timings["logistic"] = fit_or_load_model(logistic, train_features[:, :n_attributes], train_labels,
                                                      MODEL_FILES["logistic"])
    logistic_predictions = predict_in_chunks(logistic, val_features[:, :n_attributes])
    confusion["logistic"] = confusion_matrix(logistic_predictions, val_labels, N_CLASSES)
"""))

cells.append(markdown_cell("""
    ## Random Forest (attributes)
"""))
cells.append(code_cell("""
    rf = make_random_forest(RF_N_TREES, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, RF_MAX_SAMPLES, SEED, N_JOBS)
    rf, timings["rf"] = fit_or_load_model(rf, train_features[:, :n_attributes], train_labels, MODEL_FILES["rf"])
    rf_predictions = predict_in_chunks(rf, val_features[:, :n_attributes])
    confusion["rf"] = confusion_matrix(rf_predictions, val_labels, N_CLASSES)
"""))

cells.append(markdown_cell("""
    ## Random Forest (attributes + depth)
"""))
cells.append(code_cell("""
    rf_depth = make_random_forest(RF_N_TREES, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, RF_MAX_SAMPLES, SEED, N_JOBS)
    rf_depth, timings["rf_depth"] = fit_or_load_model(rf_depth, train_features, train_labels, MODEL_FILES["rf_depth"])
    rf_depth_predictions = predict_in_chunks(rf_depth, val_features)
    confusion["rf_depth"] = confusion_matrix(rf_depth_predictions, val_labels, N_CLASSES)
"""))

cells.append(markdown_cell("""
    ## Random split (optimism of random validation)
    Training and evaluation pixels are drawn at random from the whole training volume, so
    almost every evaluation pixel has nearly identical training neighbours. The gap between
    this score and the spatial validation score of the same model is the optimism.
"""))
cells.append(code_cell("""
    whole_volume = [0, seismic.shape[0]]
    random_positions = sample_pixel_positions(seismic.shape, whole_volume,
                                              N_TRAIN_PIXELS + N_RANDOM_EVAL_PIXELS, rng)
    random_train = sort_positions((random_positions[0][:N_TRAIN_PIXELS], random_positions[1][:N_TRAIN_PIXELS],
                                   random_positions[2][:N_TRAIN_PIXELS]))
    random_eval = sort_positions((random_positions[0][N_TRAIN_PIXELS:], random_positions[1][N_TRAIN_PIXELS:],
                                  random_positions[2][N_TRAIN_PIXELS:]))
    random_train_features = gather_features(seismic, attribute_volumes, random_train, include_depth=False)
    random_eval_features = gather_features(seismic, attribute_volumes, random_eval, include_depth=False)

    rf_random = make_random_forest(RF_N_TREES, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, RF_MAX_SAMPLES, SEED, N_JOBS)
    rf_random, timings["rf_random_split"] = fit_or_load_model(rf_random, random_train_features, labels[random_train],
                                                              MODEL_FILES["rf_random_split"])
    random_predictions = predict_in_chunks(rf_random, random_eval_features)
    confusion["rf_random_split"] = confusion_matrix(random_predictions, labels[random_eval], N_CLASSES)
"""))

cells.append(markdown_cell("""
    ## Metrics
    Validation-block metrics for every model (the random-split row is measured on its own
    random evaluation pixels). Per-class values: CA (recall), precision, F1 and IoU.
"""))
cells.append(code_cell("""
    metrics = {}
    for model_key in confusion:
        metrics[MODEL_LABELS[model_key]] = summarize_metrics(confusion[model_key], FACIES_NAMES)
    confusion_lists = {}
    for model_key in confusion:
        confusion_lists[model_key] = confusion[model_key].tolist()
    save_json({"metrics": metrics, "confusion_matrices": confusion_lists, "fit_seconds": timings},
              run_dir / "baseline_metrics.json")

    metrics_table = pd.DataFrame(metrics)
    metrics_table.to_csv(run_dir / "baseline_metrics.csv")
    main_rows = ["PA", "MCA", "FWIU", "mIoU", "F1 macro"]
    metrics_table.loc[main_rows].round(4)
"""))

cells.append(markdown_cell("""
    ## Per-class F1
"""))
cells.append(code_cell("""
    f1_rows = []
    for name in FACIES_NAMES:
        f1_rows.append(f"F1 {name}")
    metrics_table.loc[f1_rows].round(3)
"""))

cells.append(markdown_cell("""
    ## Figure: baseline scores
    mIoU and macro F1 of each model; compare the last two bars to see the optimism of the
    random split.
"""))
cells.append(code_cell("""
    scores = {}
    for model_label in metrics:
        scores[model_label] = {"mIoU": metrics[model_label]["mIoU"], "F1 macro": metrics[model_label]["F1 macro"]}
    fig = plot_baseline_scores(scores, ["mIoU", "F1 macro"])
    save_figure(fig, figures_dir / "baseline_scores.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Permutation importance (Random Forest with depth)
    Drop in macro F1 when one feature is shuffled, on a random subset of validation pixels.
    A large drop for depth means the model leans on the depth cue (H1).
"""))
cells.append(code_cell("""
    importance_indices = rng.choice(len(val_labels), size=PERMUTATION_PIXELS, replace=False)
    # n_jobs=1 here: the forest already uses every core when predicting
    importance = permutation_importance(rf_depth, val_features[importance_indices], val_labels[importance_indices],
                                        scoring=PERMUTATION_SCORING, n_repeats=PERMUTATION_REPEATS,
                                        random_state=SEED, n_jobs=1)
    importance_table = pd.DataFrame({"mean drop": importance.importances_mean,
                                     "std": importance.importances_std}, index=names)
    importance_table.to_csv(run_dir / "permutation_importance_rf_depth.csv")
    fig = plot_permutation_importance(names, importance.importances_mean, importance.importances_std, "macro F1")
    save_figure(fig, figures_dir / "permutation_importance_rf_depth.pdf")
    plt.show()
    importance_table.sort_values("mean drop", ascending=False).round(4)
"""))

cells.append(markdown_cell("""
    ## Figure: predictions on the central validation inline
"""))
cells.append(code_cell("""
    example_index = (val_start + val_stop) // 2
    example_number = FIRST_INLINE + example_index
    section_matrix = section_features(seismic, attribute_volumes, INLINE, example_index, include_depth=True)
    seismic_section = get_section(seismic, INLINE, example_index)  # (depth, crossline)
    section_shape = seismic_section.shape
    section_predictions = {
        MODEL_LABELS["depth_only"]: depth_table[section_matrix[:, -1].astype(int)].reshape(section_shape),
        MODEL_LABELS["logistic"]: predict_in_chunks(logistic, section_matrix[:, :n_attributes]).reshape(section_shape),
        MODEL_LABELS["rf"]: predict_in_chunks(rf, section_matrix[:, :n_attributes]).reshape(section_shape),
        MODEL_LABELS["rf_depth"]: predict_in_chunks(rf_depth, section_matrix).reshape(section_shape),
    }
    extent = section_extent(FIRST_CROSSLINE, section_shape[1], section_shape[0])
    clip = float(np.percentile(np.abs(seismic_section), AMPLITUDE_CLIP_PERCENTILE))
    fig = plot_model_predictions(seismic_section, get_section(labels, INLINE, example_index),
                                 section_predictions, extent, clip, "Crossline")
    save_figure(fig, figures_dir / f"baseline_predictions_inline_{example_number}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
"""))
cells.append(code_cell("""
    summary = {
        "n_train_pixels": N_TRAIN_PIXELS,
        "random_forest": {"n_trees": RF_N_TREES, "max_depth": RF_MAX_DEPTH,
                          "min_samples_leaf": RF_MIN_SAMPLES_LEAF, "max_samples": RF_MAX_SAMPLES},
        "validation_inlines": [FIRST_INLINE + val_start, FIRST_INLINE + val_stop - 1],
        "mIoU": {},
        "F1 macro": {},
        "fit_seconds": timings,
    }
    for model_label in metrics:
        summary["mIoU"][model_label] = metrics[model_label]["mIoU"]
        summary["F1 macro"][model_label] = metrics[model_label]["F1 macro"]
        print(f"{model_label:32s} mIoU {metrics[model_label]['mIoU']:.4f} | F1 macro {metrics[model_label]['F1 macro']:.4f}")
    save_json(summary, run_dir / "baselines_summary.json")
    optimism = metrics[MODEL_LABELS["rf_random_split"]]["mIoU"] - metrics[MODEL_LABELS["rf"]]["mIoU"]
    print(f"Optimism of the random split (RF attributes, mIoU): {optimism:+.4f}")
"""))

write_notebook(cells, NOTEBOOK_PATH)

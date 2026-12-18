"""Build 15_avaliacao_poucos_rotulos.ipynb: tests and depth counterfactual of the few-label models.

Evaluates the checkpoints of notebook 12 (1%, 10% and 100% of the training inlines) and the
main-protocol models of notebooks 02 and 06 with the same code. Run from the project root:
    python scripts/build_15_avaliacao_poucos_rotulos.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("15_avaliacao_poucos_rotulos.ipynb")

cells = []

cells.append(markdown_cell("""
    # 15 - Few labeled inlines: tests and depth counterfactual

    Question: **with fewer labeled inlines, does the network lean more on absolute depth?**

    For every checkpoint of notebook 12 (U-Net and SegFormer-B1 trained on 1%, 10% and 100% of
    the training inlines, three seeds) and, as reference, the main-protocol models of notebooks
    02 and 06 (inlines and crosslines, five seeds):
    - **Test metrics**: every section of test 1 and test 2, inlines and crosslines pooled, as in
      notebook 07. The depth-only baseline (most frequent facies of the training block at each
      depth) is recomputed here as the floor.
    - **Vertical-shift counterfactual**: the procedure of notebook 10 (shifts of +-10, +-20 and
      +-40 samples, every 20th section of each test volume and direction). "Stays at its depth"
      is the fraction of the informative pixels where the prediction keeps the original answer
      at the same absolute depth instead of moving with the data.

    The tests are used once, for the final numbers; nothing is chosen on them.
"""))

cells.append(markdown_cell("""
    ## Imports
"""))
cells.append(code_cell("""
    import json
    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    from utils.continuity import shift_response_counts, shift_vertical, valid_rows
    from utils.data import CROSSLINE, INLINE, class_fraction_by_depth, get_section, load_volume
    from utils.evaluation import load_network, predict_depth_only_volume, predict_network_volume
    from utils.io import load_json, make_run_dir, save_json
    from utils.metrics import confusion_matrix, mean_iou
    from utils.plot import SERIES_COLORS, apply_style, plot_line_panels, save_figure
    from utils.train import get_device, predict_section, set_seed

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    TRAIN_LABELS_PATH = RAW_VOLUME_DIR / "train" / "train_labels.npy"
    TEST_PATHS = {
        "test1": (RAW_VOLUME_DIR / "test_once" / "test1_seismic.npy", RAW_VOLUME_DIR / "test_once" / "test1_labels.npy"),
        "test2": (RAW_VOLUME_DIR / "test_once" / "test2_seismic.npy", RAW_VOLUME_DIR / "test_once" / "test2_labels.npy"),
    }
    SPLIT_PATH = Path("data/processed/split.json")
    NORMALIZATION_PATH = Path("data/processed/normalization.json")
    CHECKPOINT_DIR = Path("checkpoints")
    RESULTS_BASE_DIR = Path("results/15_few_labels_eval")

    N_CLASSES = 6
    DIRECTIONS = [INLINE, CROSSLINE]
    SET_LABELS = {"test1": "Test 1", "test2": "Test 2"}
    NETWORK_LABELS = {"unet": "U-Net", "segformer": "SegFormer-B1"}
    LABEL_PERCENTS = [1, 10, 100]  # checkpoints <network>_inlines<percent:03d>_seed<k>.pt of notebook 12
    FEW_LABEL_SEEDS = [0, 1, 2]
    REFERENCE_SEEDS = [0, 1, 2, 3, 4]  # main protocol, checkpoints <network>_seed<k>.pt
    REFERENCE_NAME = "100% + crosslines"

    SHIFTS = [-40, -20, -10, 10, 20, 40]  # samples, positive = downward, as in notebook 10
    SHOWN_SHIFT = -40  # shift of the figure (the one shown in the talk)
    SECTION_STRIDE = 20
    FILL_VALUE = 0.0  # normalized amplitude of the emptied rows (the training mean)

    DEVICE_NAME = "auto"  # "cpu" or "auto" (GPU when available); inference only
    N_CPU_THREADS = 8

    # Quick check: one seed, the shifts on two sections per direction, the tests on few sections
    QUICK_RUN = False
    QUICK_SECTIONS_PER_DIRECTION = 2

    SERIES_STYLES = {
        "U-Net": {"color": SERIES_COLORS[0], "linestyle": "-"},
        "SegFormer-B1": {"color": SERIES_COLORS[1], "linestyle": "-"},
        f"U-Net, {REFERENCE_NAME}": {"color": SERIES_COLORS[0], "linestyle": ":"},
        f"SegFormer-B1, {REFERENCE_NAME}": {"color": SERIES_COLORS[1], "linestyle": ":"},
        "Depth only": {"color": "0.45", "linestyle": "--"},
    }
"""))

cells.append(markdown_cell("""
    ## Seeds
    Inference only; the seed is fixed for completeness.
"""))
cells.append(code_cell("""
    set_seed(0)
"""))

cells.append(markdown_cell("""
    ## Run mode, output folder and device
    Checkpoints that do not exist yet (training still running) are listed and skipped.
"""))
cells.append(code_cell("""
    run_label = "quick_few_labels_eval" if QUICK_RUN else "few_labels_eval"
    run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
    figures_dir = run_dir / "figures"
    records_dir = run_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    if DEVICE_NAME == "cpu":
        device = torch.device("cpu")
    else:
        device = get_device()
    if device.type == "cpu":
        torch.set_num_threads(N_CPU_THREADS)

    models_to_run = []  # (network, label percent or None for the reference, seed, checkpoint path)
    missing = []
    for network in NETWORK_LABELS:
        for percent in LABEL_PERCENTS:
            for seed in FEW_LABEL_SEEDS:
                path = CHECKPOINT_DIR / f"{network}_inlines{percent:03d}_seed{seed}.pt"
                if path.exists():
                    models_to_run.append((network, percent, seed, path))
                else:
                    missing.append(path.name)
        for seed in REFERENCE_SEEDS:
            models_to_run.append((network, None, seed, CHECKPOINT_DIR / f"{network}_seed{seed}.pt"))
    if QUICK_RUN:
        models_to_run = models_to_run[:1] + models_to_run[-1:]
    print("Outputs of this run:", run_dir, "| device:", device)
    print(f"{len(models_to_run)} models to evaluate")
    print("Missing checkpoints (skipped):", missing)
"""))

cells.append(markdown_cell("""
    ## Test data and depth-only baseline
    The depth-only table is the most frequent facies at each depth sample of the training block
    (inlines 350-700), as in notebook 05.
"""))
cells.append(code_cell("""
    normalization = load_json(NORMALIZATION_PATH)
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    train_labels = load_volume(TRAIN_LABELS_PATH)
    train_start, train_stop = split["train"]
    depth_table = class_fraction_by_depth(train_labels[train_start:train_stop], N_CLASSES).argmax(axis=1)  # (depth,)

    test_sets = {}
    depth_only_miou = {}
    for set_name in TEST_PATHS:
        seismic_path, labels_path = TEST_PATHS[set_name]
        raw_seismic = load_volume(seismic_path, np.float32)  # (inline, crossline, depth)
        labels = load_volume(labels_path)
        if QUICK_RUN:
            raw_seismic = raw_seismic[:40, :40]  # sections must be wider than the padding
            labels = labels[:40, :40]
        normalized = (raw_seismic - normalization["mean"]) / normalization["std"]
        test_sets[set_name] = {"raw": raw_seismic, "seismic": normalized, "labels": labels}
        depth_prediction = predict_depth_only_volume(depth_table, labels.shape)
        # every direction sees the same pixels, so both directions together = the volume twice
        depth_only_miou[set_name] = mean_iou(confusion_matrix(depth_prediction, labels, N_CLASSES))
        print(f"{SET_LABELS[set_name]}: {raw_seismic.shape} | depth-only mIoU {depth_only_miou[set_name]:.3f}")
"""))

cells.append(markdown_cell("""
    ## Evaluate every model
    Test metrics on whole volumes (both directions pooled) and the shift counterfactual on every
    20th section. Each model's record is written as soon as it is done.
"""))
cells.append(code_cell("""
    def counterfactual_section_indices(volume_shape: tuple, direction: str) -> list[int]:
        \"\"\"Indices of the sections used for the counterfactual along one direction.\"\"\"
        n_sections = volume_shape[0] if direction == INLINE else volume_shape[1]
        if QUICK_RUN:
            return np.linspace(0, n_sections - 1, QUICK_SECTIONS_PER_DIRECTION).round().astype(int).tolist()
        return list(range(0, n_sections, SECTION_STRIDE))


    records = []
    for network, percent, seed, checkpoint_path in models_to_run:
        start_time = time.perf_counter()
        model, checkpoint = load_network(checkpoint_path, N_CLASSES, device)
        stored = checkpoint["config"]["normalization"]
        if stored["mean"] != normalization["mean"] or stored["std"] != normalization["std"]:
            raise RuntimeError(f"{checkpoint_path} was trained with another normalization.")
        if percent is None:
            fraction_name = REFERENCE_NAME
        else:
            fraction_name = f"{percent}% of inlines"
        record = {"network": NETWORK_LABELS[network], "percent": percent, "fraction_name": fraction_name,
                  "seed": seed, "checkpoint": str(checkpoint_path), "best_epoch": checkpoint["best_epoch"]}
        for set_name in test_sets:
            confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
            for direction in DIRECTIONS:
                predicted, seconds = predict_network_volume(model, test_sets[set_name]["raw"], normalization,
                                                            direction, device)
                confusion += confusion_matrix(predicted, test_sets[set_name]["labels"], N_CLASSES)
            record[f"{set_name}_mIoU"] = mean_iou(confusion)
            record[f"{set_name}_confusion"] = confusion.tolist()

            seismic = test_sets[set_name]["seismic"]
            labels = test_sets[set_name]["labels"]
            for shift in SHIFTS:
                totals = {"n_differ": 0, "n_follow": 0, "n_stay": 0}
                shift_confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
                for direction in DIRECTIONS:
                    for index in counterfactual_section_indices(seismic.shape, direction):
                        section = get_section(seismic, direction, index)  # (depth, width)
                        label_section = get_section(labels, direction, index)
                        original = predict_section(model, section, device)
                        shifted = predict_section(model, shift_vertical(section, shift, FILL_VALUE), device)
                        rows = valid_rows(section.shape[0], shift)
                        shifted_labels = shift_vertical(label_section, shift, 0)
                        shift_confusion += confusion_matrix(shifted[rows], shifted_labels[rows], N_CLASSES)
                        counts = shift_response_counts(original, shifted, shift)
                        for key in counts:
                            totals[key] += counts[key]
                record[f"{set_name}_shift{shift:+d}_follows"] = totals["n_follow"] / max(totals["n_differ"], 1)
                record[f"{set_name}_shift{shift:+d}_stays"] = totals["n_stay"] / max(totals["n_differ"], 1)
                record[f"{set_name}_shift{shift:+d}_mIoU"] = mean_iou(shift_confusion)
        records.append(record)
        with open(records_dir / f"{checkpoint_path.stem}.json", "w") as file:
            json.dump(record, file)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{record['network']:13s} {fraction_name:18s} seed {seed} | test 1 {record['test1_mIoU']:.3f} | "
              f"test 2 {record['test2_mIoU']:.3f} | stays at -40 (test 1) {record['test1_shift-40_stays']:.2f} | "
              f"{(time.perf_counter() - start_time) / 60:.1f} min", flush=True)
"""))

cells.append(markdown_cell("""
    ## Table: test mIoU and depth anchoring by label budget
    Mean and standard deviation over seeds. "stays, mean" averages the six shifts.
"""))
cells.append(code_cell("""
    table = pd.DataFrame(records)
    for set_name in test_sets:
        stay_columns = []
        follow_columns = []
        for shift in SHIFTS:
            stay_columns.append(f"{set_name}_shift{shift:+d}_stays")
            follow_columns.append(f"{set_name}_shift{shift:+d}_follows")
        table[f"{set_name}_stays_mean"] = table[stay_columns].mean(axis=1)
        table[f"{set_name}_follows_mean"] = table[follow_columns].mean(axis=1)
    confusion_columns = []
    for column in table.columns:
        if column.endswith("_confusion"):
            confusion_columns.append(column)
    table.drop(columns=confusion_columns).to_csv(run_dir / "few_labels_per_seed.csv", index=False)

    shown_columns = ["test1_mIoU", "test2_mIoU", f"test1_shift{SHOWN_SHIFT:+d}_stays", f"test2_shift{SHOWN_SHIFT:+d}_stays",
                     "test1_stays_mean", "test2_stays_mean", "test1_follows_mean", "test2_follows_mean"]
    summary_table = table.groupby(["network", "fraction_name"], sort=False)[shown_columns].agg(["mean", "std"]).round(3)
    summary_table.to_csv(run_dir / "few_labels_mean_over_seeds.csv")
    print("Depth-only mIoU:", {SET_LABELS[name]: round(depth_only_miou[name], 3) for name in depth_only_miou})
    display(summary_table)
"""))

cells.append(markdown_cell("""
    ## Figures: test mIoU and depth anchoring against the label budget
    Solid = trained on 1%, 10% and 100% of the training inlines (inlines only); dotted = main
    protocol (inlines and crosslines); dashed gray = depth-only baseline. Mean over seeds.
"""))
cells.append(code_cell("""
    value_columns = []
    for column in table.columns:
        if table[column].dtype == float and column != "percent":
            value_columns.append(column)
    seed_means = table.groupby(["network", "percent"])[value_columns].mean()  # reference rows (NaN percent) left out


    def budget_series(column: str, floor: float | None) -> dict:
        \"\"\"Series of one measure against the label percent, for plot_line_panels.\"\"\"
        series = {}
        for network in NETWORK_LABELS:
            label = NETWORK_LABELS[network]
            percents = []
            values = []
            for percent in LABEL_PERCENTS:
                if (label, percent) in seed_means.index:
                    percents.append(percent)
                    values.append(seed_means.loc[(label, percent), column])
            if percents:
                series[label] = (percents, values)
            reference_rows = table[(table["network"] == label) & (table["percent"].isna())]
            reference_value = reference_rows[column].mean()
            series[f"{label}, {REFERENCE_NAME}"] = ([LABEL_PERCENTS[0], LABEL_PERCENTS[-1]], [reference_value, reference_value])
        if floor is not None:
            series["Depth only"] = ([LABEL_PERCENTS[0], LABEL_PERCENTS[-1]], [floor, floor])
        return series


    def use_percent_axis(fig: plt.Figure) -> None:
        \"\"\"Logarithmic horizontal axis with the label budgets as ticks.\"\"\"
        for ax in fig.axes:
            ax.set_xscale("log")
            ax.set_xticks(LABEL_PERCENTS)
            ax.set_xticklabels([f"{percent}%" for percent in LABEL_PERCENTS])
            ax.minorticks_off()


    miou_panels = {}
    for set_name in test_sets:
        miou_panels[SET_LABELS[set_name]] = {"ylabel": "mIoU",
                                             "series": budget_series(f"{set_name}_mIoU", depth_only_miou[set_name])}
    fig = plot_line_panels(miou_panels, xlabel="Labeled training inlines (% of 351)", series_styles=SERIES_STYLES)
    use_percent_axis(fig)
    save_figure(fig, figures_dir / "miou_vs_label_budget.pdf")
    plt.show()

    stay_panels = {}
    for set_name in test_sets:
        # short titles: four panels share the double-column width
        stay_panels[f"{SET_LABELS[set_name]}, {SHOWN_SHIFT:+d}"] = {
            "ylabel": "Stays at its depth (fraction)",
            "series": budget_series(f"{set_name}_shift{SHOWN_SHIFT:+d}_stays", None)}
        stay_panels[f"{SET_LABELS[set_name]}, all shifts"] = {
            "ylabel": "Stays at its depth (fraction)", "series": budget_series(f"{set_name}_stays_mean", None)}
    fig = plot_line_panels(stay_panels, xlabel="Labeled training inlines (% of 351)", series_styles=SERIES_STYLES,
                           legend_columns=2)
    use_percent_axis(fig)
    save_figure(fig, figures_dir / "depth_anchoring_vs_label_budget.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
"""))
cells.append(code_cell("""
    summary = {"quick_run": QUICK_RUN, "device": str(device), "missing_checkpoints": missing,
               "depth_only_mIoU": depth_only_miou, "shifts": SHIFTS, "section_stride": SECTION_STRIDE,
               "by_budget": {}}
    for (network_label, fraction_name), row in summary_table.iterrows():
        entry = {}
        for column, statistic in row.index:
            entry[f"{column} {statistic}"] = row[(column, statistic)]
        entry["n_seeds"] = int(((table["network"] == network_label) & (table["fraction_name"] == fraction_name)).sum())
        summary["by_budget"][f"{network_label} | {fraction_name}"] = entry
    save_json(summary, run_dir / "few_labels_summary.json")
    print("Saved", run_dir / "few_labels_summary.json")
"""))

write_notebook(cells, NOTEBOOK_PATH)
print("Wrote", NOTEBOOK_PATH)

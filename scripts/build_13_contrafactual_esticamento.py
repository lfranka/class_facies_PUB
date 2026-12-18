"""Build 13_contrafactual_esticamento.ipynb: vertical-stretch counterfactual (H1).

Second counterfactual of H1, after the vertical shift of notebook 10. Run from the project root:
    python scripts/build_13_contrafactual_esticamento.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("13_contrafactual_esticamento.ipynb")

cells = []

cells.append(markdown_cell("""
    # 13 - Vertical-stretch counterfactual

    Notebook 10 shifted each test section up or down: every reflector moved by the same number
    of samples. Here each section is **stretched** about its top row: output row z takes the
    input at row z / factor, so with factor 1.25 a contact at sample 160 moves to 200 and one at
    40 moves to 50 (as a slower overburden would do). With factor 0.8 the section is squeezed
    and the bottom rows are left without data.

    For each pixel there are two hypotheses, as in notebook 10: the prediction **follows the
    data** (the original prediction stretched with the section) or **stays at its depth** (the
    original prediction at the same absolute position). Only pixels where the two differ are
    counted. The mIoU is computed against the stretched true labels, on the rows that hold data.

    Caveat: stretching also lowers the dominant frequency of the reflectors (a stretch of the
    wavelet), so a network that reads seismic character may also change its answer. The
    shift of notebook 10 does not have this side effect; the two counterfactuals complement
    each other.

    Networks: U-Net and SegFormer-B1, with and without the random rotation, 5 seeds each
    (checkpoints of notebooks 02, 06 and the rotation runs). Sections: every 20th section of
    each test volume and direction, as in notebook 10. Inference only; test 2 is not used to
    choose anything.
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

    from utils.continuity import hypothesis_counts, stretch_valid_rows, stretch_vertical
    from utils.data import CROSSLINE, INLINE, get_section, load_volume
    from utils.evaluation import load_network
    from utils.io import load_json, make_run_dir, save_json
    from utils.metrics import confusion_matrix, mean_iou
    from utils.plot import SERIES_COLORS, apply_style, plot_line_panels, plot_shift_examples, save_figure
    from utils.train import get_device, predict_section, set_seed

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    TEST_PATHS = {
        "test1": (RAW_VOLUME_DIR / "test_once" / "test1_seismic.npy", RAW_VOLUME_DIR / "test_once" / "test1_labels.npy"),
        "test2": (RAW_VOLUME_DIR / "test_once" / "test2_seismic.npy", RAW_VOLUME_DIR / "test_once" / "test2_labels.npy"),
    }
    NORMALIZATION_PATH = Path("data/processed/normalization.json")
    CHECKPOINT_DIR = Path("checkpoints")
    RESULTS_BASE_DIR = Path("results/13_stretch")

    N_CLASSES = 6
    SEEDS = [0, 1, 2, 3, 4]
    DIRECTIONS = [INLINE, CROSSLINE]
    SET_LABELS = {"test1": "Test 1", "test2": "Test 2"}

    # Checkpoints <prefix>_seed<k>.pt
    RUNS = {
        "unet": "U-Net",
        "segformer": "SegFormer-B1",
        "unet_rotation": "U-Net + rotation",
        "segformer_rotation": "SegFormer-B1 + rotation",
    }
    STRETCH_FACTORS = [0.8, 0.9, 1.0, 1.1, 1.25]  # 1.0 = original section
    SECTION_STRIDE = 20  # every 20th section of each volume and direction, as in notebook 10
    FILL_VALUE = 0.0  # normalized amplitude of the rows without data (the training mean)
    IGNORE_LABEL = 255  # label of the rows without data, only used in the example figure

    DEVICE_NAME = "cpu"  # "cpu" or "auto" (GPU when available); inference only
    N_CPU_THREADS = 8

    # Quick check of the whole notebook on a few sections and one seed
    QUICK_RUN = False
    QUICK_SEEDS = [0]
    QUICK_SECTIONS_PER_DIRECTION = 2

    # Survey numbers (inline, crossline) of the first trace of each test volume
    FIRST_NUMBERS = {"test1": (100, 300), "test2": (100, 1001)}
    EXAMPLE_SECTION = ("test1", INLINE, 200)  # (set, direction, survey number), as in notebooks 07, 09 and 10
    EXAMPLE_FACTORS = [0.8, 1.0, 1.25]
    EXAMPLE_SEED = 0
    AMPLITUDE_CLIP_PERCENTILE = 99

    # Same color per architecture; dashed = trained with the random rotation
    SERIES_STYLES = {
        "U-Net": {"color": SERIES_COLORS[0], "linestyle": "-"},
        "SegFormer-B1": {"color": SERIES_COLORS[1], "linestyle": "-"},
        "U-Net + rotation": {"color": SERIES_COLORS[0], "linestyle": "--"},
        "SegFormer-B1 + rotation": {"color": SERIES_COLORS[1], "linestyle": "--"},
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
"""))
cells.append(code_cell("""
    run_label = "quick_stretch" if QUICK_RUN else "stretch"
    run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
    figures_dir = run_dir / "figures"
    counts_dir = run_dir / "counterfactual_counts"
    counts_dir.mkdir(parents=True, exist_ok=True)
    if DEVICE_NAME == "cpu":
        device = torch.device("cpu")
    else:
        device = get_device()
    if device.type == "cpu":
        torch.set_num_threads(N_CPU_THREADS)
    seeds = QUICK_SEEDS if QUICK_RUN else SEEDS
    if QUICK_RUN:
        print(f"QUICK CHECK: seeds {seeds}, {QUICK_SECTIONS_PER_DIRECTION} sections per direction.")
    print("Outputs of this run:", run_dir)
    print("Device:", device, "| CPU threads:", torch.get_num_threads())
"""))

cells.append(markdown_cell("""
    ## Test data
    Raw amplitudes normalized with the z-score of the training block (checked against every
    checkpoint below).
"""))
cells.append(code_cell("""
    normalization = load_json(NORMALIZATION_PATH)
    test_sets = {}
    for set_name in TEST_PATHS:
        seismic_path, labels_path = TEST_PATHS[set_name]
        seismic = load_volume(seismic_path, np.float32)  # (inline, crossline, depth)
        seismic -= normalization["mean"]
        seismic /= normalization["std"]
        test_sets[set_name] = {"seismic": seismic, "labels": load_volume(labels_path)}
        print(f"{SET_LABELS[set_name]}: {seismic.shape}")
"""))

cells.append(markdown_cell("""
    ## Sections used
"""))
cells.append(code_cell("""
    def section_indices(volume_shape: tuple, direction: str) -> list[int]:
        \"\"\"Indices of the sections used along one direction.\"\"\"
        if direction == INLINE:
            n_sections = volume_shape[0]
        else:
            n_sections = volume_shape[1]
        if QUICK_RUN:
            return np.linspace(0, n_sections - 1, QUICK_SECTIONS_PER_DIRECTION).round().astype(int).tolist()
        return list(range(0, n_sections, SECTION_STRIDE))


    for set_name in test_sets:
        for direction in DIRECTIONS:
            n_used = len(section_indices(test_sets[set_name]["labels"].shape, direction))
            print(f"{SET_LABELS[set_name]} {direction:9s}: {n_used} sections")
"""))

cells.append(markdown_cell("""
    ## Example section
    Stretched inputs and labels of the example section, for the example figure.
"""))
cells.append(code_cell("""
    example_set, example_direction, example_number = EXAMPLE_SECTION
    if example_direction == INLINE:
        example_index = example_number - FIRST_NUMBERS[example_set][0]
        example_first_trace = FIRST_NUMBERS[example_set][1]
    else:
        example_index = example_number - FIRST_NUMBERS[example_set][1]
        example_first_trace = FIRST_NUMBERS[example_set][0]
    example_section = get_section(test_sets[example_set]["seismic"], example_direction, example_index)
    example_labels = get_section(test_sets[example_set]["labels"], example_direction, example_index)
    example_inputs = {}
    example_label_sections = {}
    example_titles = {}
    for factor in EXAMPLE_FACTORS:
        example_inputs[factor] = stretch_vertical(example_section, factor, FILL_VALUE, nearest=False)
        example_label_sections[factor] = stretch_vertical(example_labels, factor, IGNORE_LABEL, nearest=True)
        if factor == 1.0:
            example_titles[factor] = "Input, no stretch"
        else:
            example_titles[factor] = f"Input, stretch x{factor:g}"
    example_predictions = {}
"""))

cells.append(markdown_cell("""
    ## Predict the stretched sections
    For each network seed, every selected section is predicted as it is and with each stretch.
    Counted per (set, direction, factor): pixels where the two hypotheses differ, how many
    match each, and the confusion matrix against the stretched true labels on the rows with
    data. Counts are written after each network, so a stopped run keeps what it finished.
"""))
cells.append(code_cell("""
    records = []
    for prefix in RUNS:
        label = RUNS[prefix]
        for seed in seeds:
            start_time = time.perf_counter()
            model, checkpoint = load_network(CHECKPOINT_DIR / f"{prefix}_seed{seed}.pt", N_CLASSES, device)
            stored = checkpoint["config"]["normalization"]
            if stored["mean"] != normalization["mean"] or stored["std"] != normalization["std"]:
                raise RuntimeError(f"{prefix}_seed{seed} was trained with another normalization.")
            model_records = []
            for set_name in test_sets:
                seismic = test_sets[set_name]["seismic"]
                labels = test_sets[set_name]["labels"]
                for direction in DIRECTIONS:
                    totals = {}
                    for factor in STRETCH_FACTORS:
                        totals[factor] = {"n_differ": 0, "n_follow": 0, "n_stay": 0,
                                          "confusion": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)}
                    for index in section_indices(seismic.shape, direction):
                        section = get_section(seismic, direction, index)  # (depth, width)
                        label_section = get_section(labels, direction, index)
                        original = predict_section(model, section, device)
                        for factor in STRETCH_FACTORS:
                            rows = stretch_valid_rows(section.shape[0], factor)
                            stretched_labels = stretch_vertical(label_section, factor, 0, nearest=True)
                            if factor == 1.0:
                                response = original
                            else:
                                response = predict_section(model, stretch_vertical(section, factor, FILL_VALUE, nearest=False), device)
                            totals[factor]["confusion"] += confusion_matrix(response[rows], stretched_labels[rows], N_CLASSES)
                            if factor != 1.0:
                                follows = stretch_vertical(original, factor, 0, nearest=True)
                                counts = hypothesis_counts(response[rows], follows[rows], original[rows])
                                for key in counts:
                                    totals[factor][key] += counts[key]
                    for factor in STRETCH_FACTORS:
                        model_records.append({"run": prefix, "label": label, "seed": seed, "set": set_name,
                                              "direction": direction, "factor": factor,
                                              "n_differ": totals[factor]["n_differ"],
                                              "n_follow": totals[factor]["n_follow"],
                                              "n_stay": totals[factor]["n_stay"],
                                              "confusion": totals[factor]["confusion"].tolist()})
            if seed == EXAMPLE_SEED:
                example_predictions[label] = {}
                for factor in EXAMPLE_FACTORS:
                    example_predictions[label][factor] = predict_section(model, example_inputs[factor], device)
            with open(counts_dir / f"{prefix}_seed{seed}.json", "w") as file:
                json.dump(model_records, file)
            records.extend(model_records)
            del model
            print(f"{label:26s} seed {seed} | {(time.perf_counter() - start_time) / 60:.1f} min", flush=True)
"""))

cells.append(markdown_cell("""
    ## Counterfactual table
    Both directions pooled. "follows" and "stays" are fractions of the pixels where the two
    hypotheses differ (a pixel can match neither). mIoU is against the stretched true labels.
"""))
cells.append(code_cell("""
    pooled = {}
    for record in records:
        key = (record["run"], record["label"], record["seed"], record["set"], record["factor"])
        if key not in pooled:
            pooled[key] = {"n_differ": 0, "n_follow": 0, "n_stay": 0,
                           "confusion": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)}
        for count_name in ["n_differ", "n_follow", "n_stay"]:
            pooled[key][count_name] += record[count_name]
        pooled[key]["confusion"] += np.array(record["confusion"])

    rows = []
    for key in pooled:
        prefix, label, seed, set_name, factor = key
        counts = pooled[key]
        follows = np.nan
        stays = np.nan
        if counts["n_differ"] > 0:
            follows = counts["n_follow"] / counts["n_differ"]
            stays = counts["n_stay"] / counts["n_differ"]
        rows.append({"run": prefix, "label": label, "seed": seed, "set": set_name, "factor": factor,
                     "follows": follows, "stays": stays, "n_differ": counts["n_differ"],
                     "mIoU": mean_iou(counts["confusion"])})
    stretch_table = pd.DataFrame(rows)
    stretch_table.to_csv(run_dir / "stretch_per_seed.csv", index=False)

    stretch_means = (stretch_table.groupby(["label", "set", "factor"], sort=False)[["follows", "stays", "mIoU"]]
                     .agg(["mean", "std"]).round(3))
    stretch_means.to_csv(run_dir / "stretch_mean_over_seeds.csv")
    display(stretch_means)
"""))

cells.append(markdown_cell("""
    ## Figure: does the prediction follow the stretched data?
    Mean over seeds, both directions pooled. Solid = U-Net and SegFormer-B1; dashed = the same
    networks trained with the random rotation.
"""))
cells.append(code_cell("""
    seed_means = stretch_table.groupby(["label", "set", "factor"], sort=False)[["follows", "stays", "mIoU"]].mean()
    stretched_factors = []
    for factor in STRETCH_FACTORS:
        if factor != 1.0:
            stretched_factors.append(factor)


    def series_for(measure: str, set_name: str, factors: list[float]) -> dict:
        \"\"\"Series of one measure against the stretch factor, one per network, for plot_line_panels.\"\"\"
        series = {}
        for prefix in RUNS:
            label = RUNS[prefix]
            values = []
            for factor in factors:
                values.append(seed_means.loc[(label, set_name, factor), measure])
            series[label] = (factors, values)
        return series


    response_panels = {}
    for measure, ylabel in [("follows", "Follows the data (fraction)"), ("stays", "Stays at its depth (fraction)")]:
        for set_name in test_sets:
            response_panels[f"{SET_LABELS[set_name]}, {measure}"] = {
                "ylabel": ylabel, "series": series_for(measure, set_name, stretched_factors)}
    fig = plot_line_panels(response_panels, xlabel="Vertical stretch factor of the input",
                           series_styles=SERIES_STYLES)
    save_figure(fig, figures_dir / "stretch_response_test1_test2.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: mIoU against the stretched true labels
"""))
cells.append(code_cell("""
    miou_panels = {}
    for set_name in test_sets:
        miou_panels[SET_LABELS[set_name]] = {"ylabel": "mIoU", "series": series_for("mIoU", set_name, STRETCH_FACTORS)}
    fig = plot_line_panels(miou_panels, xlabel="Vertical stretch factor of the input", series_styles=SERIES_STYLES)
    save_figure(fig, figures_dir / "miou_vs_stretch_test1_test2.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: example section
    Stretched input and the prediction of seed 0 of each network; black lines = true contacts
    of the stretched section.
"""))
cells.append(code_cell("""
    amplitude_clip = float(np.percentile(np.abs(example_section), AMPLITUDE_CLIP_PERCENTILE))
    xlabel = "Crossline" if example_direction == INLINE else "Inline"
    fig = plot_shift_examples(example_inputs, example_label_sections, example_predictions, example_first_trace,
                              amplitude_clip, IGNORE_LABEL, xlabel, column_titles=example_titles)
    save_figure(fig, figures_dir / f"stretch_examples_{example_set}_{example_direction}_{example_number}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
    Seed means used in the report and the slides.
"""))
cells.append(code_cell("""
    summary = {"section_stride": SECTION_STRIDE, "stretch_factors": STRETCH_FACTORS, "seeds": seeds,
               "quick_run": QUICK_RUN, "device": str(device), "stretch": {}}
    for (label, set_name, factor), row in seed_means.iterrows():
        summary["stretch"][f"{label} | {set_name} | x{factor:g}"] = {
            "follows": row["follows"], "stays": row["stays"], "mIoU": row["mIoU"]}
    save_json(summary, run_dir / "stretch_summary.json")
    print("Saved", run_dir / "stretch_summary.json")
"""))

write_notebook(cells, NOTEBOOK_PATH)
print("Wrote", NOTEBOOK_PATH)

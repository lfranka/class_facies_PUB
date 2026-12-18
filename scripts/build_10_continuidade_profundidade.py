"""Build 10_continuidade_profundidade.ipynb: lateral continuity of the contacts and the depth cue.

Run from the project root:
    python scripts/build_10_continuidade_profundidade.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("10_continuidade_profundidade.ipynb")

cells = []

cells.append(markdown_cell("""
    # 10 - Lateral continuity of the contacts and the depth cue

    Two parts of the question of the work: does the global context of SegFormer give more
    continuous facies contacts, and how much do the networks rely on the absolute depth (H1)?

    **Part A, lateral continuity** (no new predictions; uses the label volumes saved by
    notebook 07). In each trace, the depth of contact c (between facies <= c and > c) is the
    number of samples with label <= c; the F3 facies are stacked in class order, so this is
    exact for the true labels. For each contact:
    - *roughness* = mean |depth step| between neighbouring traces, compared with the
      roughness of the true contacts (ratio 1 = as smooth as the truth, above 1 = rougher);
      measured *within* each predicted section (the lateral context the networks see) and
      *across* neighbouring sections (each section is predicted on its own);
    - *contact depth error* = mean |predicted - true contact depth|, because a contact can be
      smooth only because it is flat at the wrong depth.

    **Part B, vertical-shift counterfactual** (H1). Each test section is shifted up or down
    by 10, 20 and 40 samples (the emptied rows are filled with the mean amplitude, zero after
    normalization) and predicted again. Among the pixels where the two answers differ, we
    count whether the new prediction *follows the data* (the original prediction shifted with
    it) or *stays at its depth* (the original prediction at the same absolute depth). A model
    that only reads the seismic character follows the data; the depth-only baseline would
    stay at its depth by construction. The mIoU against the shifted true labels is also
    reported. Networks: U-Net and SegFormer-B1 of the main protocol, with and without the
    random rotation of notebooks 02/06, five seeds each.

    Test 2 is only evaluated. Inference runs on the CPU by default (about 1.5 h with
    4 threads); every 20th section of each volume and direction is used in part B.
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

    from utils.continuity import (contact_depth_error, contact_depths, contact_roughness, shift_response_counts,
                                  shift_vertical, valid_rows)
    from utils.data import CROSSLINE, INLINE, get_section, load_volume
    from utils.evaluation import load_network
    from utils.io import load_json, make_run_dir, save_json
    from utils.metrics import confusion_matrix, mean_iou
    from utils.plot import (SERIES_COLORS, apply_style, plot_line_panels, plot_seed_scores, plot_shift_examples,
                            save_figure)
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
    RESULTS_BASE_DIR = Path("results/10_continuity_depth")
    TEST_EVALUATION_DIR = Path("results/07_test")  # label volumes predicted by notebook 07

    N_CLASSES = 6
    SEEDS = [0, 1, 2, 3, 4]
    DIRECTIONS = [INLINE, CROSSLINE]
    SET_LABELS = {"test1": "Test 1", "test2": "Test 2"}
    INLINE_AXIS = 0  # lateral axes of the volumes (inline, crossline, depth)
    CROSSLINE_AXIS = 1
    WITHIN = "within section"
    ACROSS = "across sections"

    # Networks of part A: label volumes <prefix>_seed<k>_<set>_<direction>.npy saved by notebook 07
    CONTINUITY_RUNS = {
        "unet": {"label": "U-Net", "prefix": "unet"},
        "segformer": {"label": "SegFormer-B1", "prefix": "segformer"},
        "unet_rotation": {"label": "U-Net + rotation", "prefix": "unet_rotation"},
        "segformer_rotation": {"label": "SegFormer-B1 + rotation", "prefix": "segformer_rotation"},
        "unet_all_last": {"label": "U-Net, train 300–700, last epoch", "prefix": "unet_all_last"},
        "segformer_all_last": {"label": "SegFormer-B1, train 300–700, last epoch", "prefix": "segformer_all_last"},
    }
    # Pixel classifiers of notebook 05 (one volume per set, <name>_<set>.npy); table only
    PIXEL_RUNS = {"depth_only": "Depth only", "rf_depth": "RF (attributes + depth)", "rf": "RF (attributes)"}

    # Networks of part B: checkpoints <prefix>_seed<k>.pt
    COUNTERFACTUAL_RUNS = ["unet", "segformer", "unet_rotation", "segformer_rotation"]
    SHIFTS = [-40, -20, -10, 0, 10, 20, 40]  # samples, positive = downward
    SECTION_STRIDE = 20  # every 20th section of each volume and direction
    FILL_VALUE = 0.0  # normalized amplitude of the emptied rows (the training mean)
    IGNORE_LABEL = 255  # label of the emptied rows, only used in the example figure

    DEVICE_NAME = "cpu"  # "cpu" or "auto" (GPU when available); inference only
    N_CPU_THREADS = 4

    # Quick check of the whole notebook on a few sections and one seed
    QUICK_RUN = False
    QUICK_SEEDS = [0]
    QUICK_SECTIONS_PER_DIRECTION = 2

    # Survey numbers (inline, crossline) of the first trace of each test volume
    FIRST_NUMBERS = {"test1": (100, 300), "test2": (100, 1001)}
    EXAMPLE_SECTION = ("test1", INLINE, 200)  # (set, direction, survey number), as in notebooks 07 and 09
    EXAMPLE_SHIFTS = [-40, 0, 40]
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
    run_label = "quick_continuity_depth" if QUICK_RUN else "continuity_depth"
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
    Raw amplitudes are normalized with the z-score of the training block (checked against
    every checkpoint in part B).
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
        print(f"{SET_LABELS[set_name]}: shape {seismic.shape}")
    n_depth = test_sets["test1"]["labels"].shape[2]
"""))

cells.append(markdown_cell("""
    # Part A - Lateral continuity of the contacts

    ## Predicted label volumes of notebook 07
    The newest notebook-07 run that holds the label volumes of every network seed used here.
"""))
cells.append(code_cell("""
    def has_all_volumes(predictions_dir: Path) -> bool:
        \"\"\"Whether a notebook-07 prediction folder holds every volume used in part A.\"\"\"
        for run_key in CONTINUITY_RUNS:
            for seed in SEEDS:
                for set_name in TEST_PATHS:
                    for direction in DIRECTIONS:
                        name = f"{CONTINUITY_RUNS[run_key]['prefix']}_seed{seed}_{set_name}_{direction}.npy"
                        if not (predictions_dir / name).exists():
                            return False
        return True


    candidates = sorted(TEST_EVALUATION_DIR.glob("*_test_eval/predictions"))
    complete = []
    for predictions_dir in candidates:
        if has_all_volumes(predictions_dir):
            complete.append(predictions_dir)
    if not complete:
        raise FileNotFoundError("No notebook-07 run holds all the label volumes; run notebook 07 first.")
    predictions_dir = complete[-1]
    print("Label volumes from:", predictions_dir)
"""))

cells.append(markdown_cell("""
    ## True contacts
    Contact depths of the true labels, shape (5 contacts, inline, crossline), and their
    roughness along both lateral axes.
"""))
cells.append(code_cell("""
    true_contacts = {}
    for set_name in test_sets:
        true_contacts[set_name] = contact_depths(test_sets[set_name]["labels"], N_CLASSES)
        for axis, axis_name in [(INLINE_AXIS, "inline axis"), (CROSSLINE_AXIS, "crossline axis")]:
            roughness = contact_roughness(true_contacts[set_name], true_contacts[set_name], axis, n_depth)
            print(f"{SET_LABELS[set_name]}, true roughness along the {axis_name}: "
                  f"{np.array2string(roughness, precision=2)} samples per trace")
"""))

cells.append(markdown_cell("""
    ## Roughness and contact depth error of every network seed and pixel classifier
    Inline sections run along the crossline axis and crossline sections along the inline
    axis: that axis is *within section*, the other one *across sections*. One row per
    volume, axis and contact.
"""))
cells.append(code_cell("""
    LATERAL_AXES = {
        INLINE: {WITHIN: CROSSLINE_AXIS, ACROSS: INLINE_AXIS},
        CROSSLINE: {WITHIN: INLINE_AXIS, ACROSS: CROSSLINE_AXIS},
    }


    def continuity_rows(predicted_volume: np.ndarray, set_name: str, run_info: dict, axes: dict) -> list[dict]:
        \"\"\"Roughness and contact depth error of one predicted volume, one row per axis and contact.\"\"\"
        contacts = contact_depths(predicted_volume, N_CLASSES)
        errors = contact_depth_error(contacts, true_contacts[set_name], n_depth)
        rows = []
        for relation in axes:
            roughness = contact_roughness(contacts, true_contacts[set_name], axes[relation], n_depth)
            true_roughness = contact_roughness(true_contacts[set_name], true_contacts[set_name], axes[relation],
                                               n_depth)
            for contact in range(N_CLASSES - 1):
                rows.append({**run_info, "set": set_name, "relation": relation, "contact": contact,
                             "roughness": roughness[contact], "true roughness": true_roughness[contact],
                             "depth error": errors[contact]})
        return rows


    continuity_records = []
    for run_key in CONTINUITY_RUNS:
        for seed in seeds:
            for set_name in test_sets:
                for direction in DIRECTIONS:
                    name = f"{CONTINUITY_RUNS[run_key]['prefix']}_seed{seed}_{set_name}_{direction}.npy"
                    predicted_volume = np.load(predictions_dir / name)  # (inline, crossline, depth), uint8
                    run_info = {"run": run_key, "label": CONTINUITY_RUNS[run_key]["label"], "seed": seed,
                                "direction": direction}
                    continuity_records.extend(continuity_rows(predicted_volume, set_name, run_info,
                                                              LATERAL_AXES[direction]))
        print(f"{CONTINUITY_RUNS[run_key]['label']:42s} done")

    # pixel classifiers predict pixel by pixel: no section, so both lateral axes are reported by name
    for run_key in PIXEL_RUNS:
        for set_name in test_sets:
            path = predictions_dir / f"{run_key}_{set_name}.npy"
            if not path.exists():
                print(f"{PIXEL_RUNS[run_key]}: {path.name} not found, skipped")
                continue
            run_info = {"run": run_key, "label": PIXEL_RUNS[run_key], "seed": 0, "direction": "pixel"}
            continuity_records.extend(continuity_rows(np.load(path), set_name, run_info,
                                                      {"inline axis": INLINE_AXIS, "crossline axis": CROSSLINE_AXIS}))

    continuity_table = pd.DataFrame(continuity_records)
    continuity_table.to_csv(run_dir / "continuity_per_contact.csv", index=False)
    print(len(continuity_table), "rows")
"""))

cells.append(markdown_cell("""
    ## Summary per run, seed and test set
    Roughness ratio = sum of the contact roughness over contacts and both directions, divided
    by the same sum for the true contacts (contacts never inside the true sections are left
    out). Contact depth error = mean over contacts and directions.
"""))
cells.append(code_cell("""
    valid = continuity_table.dropna(subset=["roughness", "true roughness"])
    group_columns = ["run", "label", "seed", "set", "relation"]
    sums = valid.groupby(group_columns, sort=False)[["roughness", "true roughness"]].sum()
    roughness_summary = (sums["roughness"] / sums["true roughness"]).rename("roughness ratio").reset_index()

    error_rows = continuity_table.drop_duplicates(subset=["run", "seed", "set", "direction", "contact"])
    error_summary = (error_rows.groupby(["run", "label", "seed", "set"], sort=False)["depth error"].mean()
                     .reset_index())

    roughness_summary.to_csv(run_dir / "roughness_ratio_per_seed.csv", index=False)
    error_summary.to_csv(run_dir / "contact_depth_error_per_seed.csv", index=False)

    roughness_means = (roughness_summary.groupby(["label", "set", "relation"], sort=False)["roughness ratio"]
                       .agg(["mean", "std"]).round(3))
    error_means = error_summary.groupby(["label", "set"], sort=False)["depth error"].agg(["mean", "std"]).round(2)
    network_labels = []
    for run_key in CONTINUITY_RUNS:
        network_labels.append(CONTINUITY_RUNS[run_key]["label"])
    is_network = roughness_means.index.get_level_values("label").isin(network_labels)
    print("Roughness ratio, networks (mean and std over seeds):")
    display(roughness_means[is_network].unstack(["set", "relation"]))
    print("Roughness ratio, pixel classifiers (one run):")
    display(roughness_means[~is_network]["mean"].unstack(["set", "relation"]))
    print("Contact depth error (samples):")
    display(error_means.unstack("set"))
"""))

cells.append(markdown_cell("""
    ## Figures: roughness ratio of the networks
    One dot per seed, tick = mean over seeds; dashed line = as rough as the true contacts.
    Within and across sections get separate figures, because their scales differ. Pixel
    classifiers are in the tables only (their contacts are far rougher, or flat for the
    depth-only baseline).
"""))
cells.append(code_cell("""
    for relation, file_tag in [(WITHIN, "within_sections"), (ACROSS, "across_sections")]:
        roughness_scores = {}
        for run_key in CONTINUITY_RUNS:
            label = CONTINUITY_RUNS[run_key]["label"]
            roughness_scores[label] = {}
            for set_name in test_sets:
                selected = roughness_summary[(roughness_summary["run"] == run_key)
                                             & (roughness_summary["set"] == set_name)
                                             & (roughness_summary["relation"] == relation)]
                roughness_scores[label][SET_LABELS[set_name]] = selected["roughness ratio"].tolist()
        fig = plot_seed_scores(roughness_scores, list(SET_LABELS.values()),
                               xlabel=f"Contact roughness {relation} / true contact roughness", reference_value=1.0)
        save_figure(fig, figures_dir / f"contact_roughness_ratio_{file_tag}_test1_test2.pdf")
        plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: contact depth error of the networks
"""))
cells.append(code_cell("""
    error_scores = {}
    for run_key in CONTINUITY_RUNS:
        label = CONTINUITY_RUNS[run_key]["label"]
        error_scores[label] = {}
        for set_name in test_sets:
            selected = error_summary[(error_summary["run"] == run_key) & (error_summary["set"] == set_name)]
            error_scores[label][SET_LABELS[set_name]] = selected["depth error"].tolist()
    fig = plot_seed_scores(error_scores, list(SET_LABELS.values()), xlabel="Contact depth error (samples)")
    save_figure(fig, figures_dir / "contact_depth_error_test1_test2.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    # Part B - Vertical-shift counterfactual

    ## Sections used
    Every `SECTION_STRIDE`-th section of each volume and direction (two per direction in the
    quick check).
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
            print(f"{SET_LABELS[set_name]} {direction:9s}: {len(section_indices(test_sets[set_name]['labels'].shape, direction))} sections")
"""))

cells.append(markdown_cell("""
    ## Example section
    Array index of the section shown in the example figure, and its shifted inputs and labels.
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
    for shift in EXAMPLE_SHIFTS:
        example_inputs[shift] = shift_vertical(example_section, shift, FILL_VALUE)
        example_label_sections[shift] = shift_vertical(example_labels, shift, IGNORE_LABEL)
    example_predictions = {}
"""))

cells.append(markdown_cell("""
    ## Predict the shifted sections
    For each network seed, every selected section is predicted unshifted and with each
    shift. Counted per (set, direction, shift): pixels where "follows the data" and "stays at
    its depth" differ, how many match each, and the confusion matrix against the shifted
    true labels on the rows that hold data. The unshifted predictions are compared with the
    volumes saved by notebook 07 (GPU), as a check of the CPU inference. Counts are written
    after each network, so a stopped run keeps what it finished.
"""))
cells.append(code_cell("""
    counterfactual_records = []
    agreement_records = []
    for run_key in COUNTERFACTUAL_RUNS:
        prefix = CONTINUITY_RUNS[run_key]["prefix"]
        label = CONTINUITY_RUNS[run_key]["label"]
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
                    saved = np.load(predictions_dir / f"{prefix}_seed{seed}_{set_name}_{direction}.npy", mmap_mode="r")
                    totals = {}
                    for shift in SHIFTS:
                        totals[shift] = {"n_differ": 0, "n_follow": 0, "n_stay": 0,
                                         "confusion": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)}
                    n_agree = 0
                    n_pixels = 0
                    for index in section_indices(seismic.shape, direction):
                        section = get_section(seismic, direction, index)  # (depth, width)
                        label_section = get_section(labels, direction, index)
                        original = predict_section(model, section, device)
                        n_agree += int((original == get_section(saved, direction, index)).sum())
                        n_pixels += original.size
                        totals[0]["confusion"] += confusion_matrix(original, label_section, N_CLASSES)
                        for shift in SHIFTS:
                            if shift == 0:
                                continue
                            shifted = predict_section(model, shift_vertical(section, shift, FILL_VALUE), device)
                            rows = valid_rows(section.shape[0], shift)
                            shifted_labels = shift_vertical(label_section, shift, 0)
                            totals[shift]["confusion"] += confusion_matrix(shifted[rows], shifted_labels[rows], N_CLASSES)
                            counts = shift_response_counts(original, shifted, shift)
                            for key in counts:
                                totals[shift][key] += counts[key]
                    agreement_records.append({"run": run_key, "seed": seed, "set": set_name, "direction": direction,
                                              "agreement with notebook 07": n_agree / n_pixels})
                    for shift in SHIFTS:
                        model_records.append({"run": run_key, "label": label, "seed": seed, "set": set_name,
                                              "direction": direction, "shift": shift,
                                              "n_differ": totals[shift]["n_differ"],
                                              "n_follow": totals[shift]["n_follow"],
                                              "n_stay": totals[shift]["n_stay"],
                                              "confusion": totals[shift]["confusion"].tolist()})
            if seed == EXAMPLE_SEED:
                example_predictions[label] = {}
                for shift in EXAMPLE_SHIFTS:
                    example_predictions[label][shift] = predict_section(model, example_inputs[shift], device)
            with open(counts_dir / f"{prefix}_seed{seed}.json", "w") as file:
                json.dump(model_records, file)
            counterfactual_records.extend(model_records)
            del model
            print(f"{label:26s} seed {seed} | {(time.perf_counter() - start_time) / 60:.1f} min", flush=True)
"""))

cells.append(markdown_cell("""
    ## Check: CPU predictions against notebook 07
    Fraction of pixels of the unshifted sections equal to the label volumes of notebook 07;
    it should be close to 1 (CPU and GPU arithmetic differ only in rounding).
"""))
cells.append(code_cell("""
    agreement_table = pd.DataFrame(agreement_records)
    agreement_table.to_csv(run_dir / "agreement_with_notebook_07.csv", index=False)
    print(f"Lowest agreement: {agreement_table['agreement with notebook 07'].min():.5f}")
    if agreement_table["agreement with notebook 07"].min() < 0.99:
        print("WARNING: CPU predictions differ from notebook 07 on more than 1% of the pixels.")
"""))

cells.append(markdown_cell("""
    ## Counterfactual table
    Both directions pooled. "follows" and "stays" are fractions of the pixels where the two
    hypotheses differ (they need not add up to 1: a pixel can match neither). mIoU is against
    the shifted true labels, on the rows that hold data.
"""))
cells.append(code_cell("""
    pooled = {}
    for record in counterfactual_records:
        key = (record["run"], record["label"], record["seed"], record["set"], record["shift"])
        if key not in pooled:
            pooled[key] = {"n_differ": 0, "n_follow": 0, "n_stay": 0,
                           "confusion": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)}
        for count_name in ["n_differ", "n_follow", "n_stay"]:
            pooled[key][count_name] += record[count_name]
        pooled[key]["confusion"] += np.array(record["confusion"])

    rows = []
    for key in pooled:
        run_key, label, seed, set_name, shift = key
        counts = pooled[key]
        follows = np.nan
        stays = np.nan
        if counts["n_differ"] > 0:
            follows = counts["n_follow"] / counts["n_differ"]
            stays = counts["n_stay"] / counts["n_differ"]
        rows.append({"run": run_key, "label": label, "seed": seed, "set": set_name, "shift": shift,
                     "follows": follows, "stays": stays, "n_differ": counts["n_differ"],
                     "mIoU": mean_iou(counts["confusion"])})
    counterfactual_table = pd.DataFrame(rows)
    counterfactual_table.to_csv(run_dir / "counterfactual_per_seed.csv", index=False)

    counterfactual_means = (counterfactual_table.groupby(["label", "set", "shift"], sort=False)[["follows", "stays", "mIoU"]]
                            .agg(["mean", "std"]).round(3))
    counterfactual_means.to_csv(run_dir / "counterfactual_mean_over_seeds.csv")
    display(counterfactual_means)
"""))

cells.append(markdown_cell("""
    ## Figure: does the prediction follow the shifted data?
    Mean over seeds, both directions pooled. Solid = U-Net and SegFormer-B1; dashed = the
    same networks trained with the random rotation.
"""))
cells.append(code_cell("""
    nonzero_shifts = []
    for shift in SHIFTS:
        if shift != 0:
            nonzero_shifts.append(shift)
    seed_means = counterfactual_table.groupby(["label", "set", "shift"], sort=False)[["follows", "stays", "mIoU"]].mean()

    def series_for(measure: str, set_name: str, shifts: list[int]) -> dict:
        \"\"\"Series of one measure against the shift, one per network, for plot_line_panels.\"\"\"
        series = {}
        for run_key in COUNTERFACTUAL_RUNS:
            label = CONTINUITY_RUNS[run_key]["label"]
            values = []
            for shift in shifts:
                values.append(seed_means.loc[(label, set_name, shift), measure])
            series[label] = (shifts, values)
        return series

    response_panels = {}
    for measure, ylabel in [("follows", "Follows the data (fraction)"), ("stays", "Stays at its depth (fraction)")]:
        for set_name in test_sets:
            response_panels[f"{SET_LABELS[set_name]}, {measure}"] = {
                "ylabel": ylabel, "series": series_for(measure, set_name, nonzero_shifts)}
    fig = plot_line_panels(response_panels, xlabel="Vertical shift of the input (samples, positive = downward)",
                           series_styles=SERIES_STYLES)
    save_figure(fig, figures_dir / "shift_response_test1_test2.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: mIoU against the shifted true labels
"""))
cells.append(code_cell("""
    miou_panels = {}
    for set_name in test_sets:
        miou_panels[SET_LABELS[set_name]] = {"ylabel": "mIoU", "series": series_for("mIoU", set_name, SHIFTS)}
    fig = plot_line_panels(miou_panels, xlabel="Vertical shift of the input (samples, positive = downward)",
                           series_styles=SERIES_STYLES)
    save_figure(fig, figures_dir / "miou_vs_shift_test1_test2.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: example section
    Shifted input and the prediction of seed 0 of each network; black lines = true contacts
    of the shifted section.
"""))
cells.append(code_cell("""
    amplitude_clip = float(np.percentile(np.abs(example_section), AMPLITUDE_CLIP_PERCENTILE))
    xlabel = "Crossline" if example_direction == INLINE else "Inline"
    fig = plot_shift_examples(example_inputs, example_label_sections, example_predictions, example_first_trace,
                              amplitude_clip, IGNORE_LABEL, xlabel)
    save_figure(fig, figures_dir / f"shift_examples_{example_set}_{example_direction}_{example_number}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
    Seed means used in the report and the slides.
"""))
cells.append(code_cell("""
    summary = {"predictions_dir": str(predictions_dir), "section_stride": SECTION_STRIDE, "shifts": SHIFTS,
               "seeds": seeds, "quick_run": QUICK_RUN, "device": str(device),
               "lowest agreement with notebook 07": float(agreement_table["agreement with notebook 07"].min()),
               "roughness ratio": {}, "contact depth error": {}, "counterfactual": {}}
    for (label, set_name, relation), row in roughness_means.iterrows():
        summary["roughness ratio"][f"{label} | {set_name} | {relation}"] = {"mean": row["mean"], "std": row["std"]}
    for (label, set_name), row in error_means.iterrows():
        summary["contact depth error"][f"{label} | {set_name}"] = {"mean": row["mean"], "std": row["std"]}
    for (label, set_name, shift), row in seed_means.iterrows():
        summary["counterfactual"][f"{label} | {set_name} | {shift:+d}"] = {
            "follows": row["follows"], "stays": row["stays"], "mIoU": row["mIoU"]}
    save_json(summary, run_dir / "continuity_depth_summary.json")
    print("Saved", run_dir / "continuity_depth_summary.json")
"""))

write_notebook(cells, NOTEBOOK_PATH)

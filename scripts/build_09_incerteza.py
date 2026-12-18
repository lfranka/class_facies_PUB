"""Build 09_incerteza.ipynb: uncertainty of the seed ensembles on test 1 and test 2.

Run from the project root:
    python scripts/build_09_incerteza.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("09_incerteza.ipynb")

cells = []

cells.append(markdown_cell("""
    # 09 - Uncertainty of the seed ensembles (course item 6)

    Each network was trained with five seeds. The five members of an architecture form a deep
    ensemble (Lakshminarayanan et al., 2017): their softmax probabilities are averaged pixel by
    pixel. For every pixel of test 1 and test 2, predicted as whole inline and crossline
    sections:

    - **Predictive entropy** of the mean probabilities: total uncertainty, in nats
      (at most ln 6 = 1.79 for six facies).
    - **Expected entropy**, the mean entropy of the members: the part every member already has.
    - **Mutual information** = predictive entropy - expected entropy: disagreement between the
      seeds (epistemic part).
    - **Calibration**: reliability diagram and expected calibration error (ECE, 15 equal-width
      confidence bins; Guo et al., 2017), and the negative log-likelihood (NLL) of the true facies,
      for the ensemble and for each member.

    Links with the question of the work: mIoU of the ensemble against its members; uncertainty
    per facies; uncertainty and error rate against the distance to the nearest true contact
    (lateral continuity lives at the contacts); and how well each measure flags wrong pixels
    (AUROC: 0.5 = no better than chance).

    Ensembles: the main protocol (inlines 350-700, best validation epoch) and the benchmark
    protocol of notebook 08 (inlines 300-700, last epoch), five seeds each. Test 2 is only
    evaluated: nothing is chosen with it, and no recalibration is fitted. Without a CUDA GPU
    the notebook runs a quick check on a few sections. Needs the checkpoints of notebooks 02,
    06 and 08.
"""))

cells.append(markdown_cell("""
    ## Imports
"""))
cells.append(code_cell("""
    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    from utils.data import CROSSLINE, INLINE, get_section, load_volume
    from utils.evaluation import load_network
    from utils.io import load_json, make_run_dir, save_json
    from utils.metrics import mean_iou
    from utils.plot import (FACIES_NAMES, LABEL_FONT_SIZE, SERIES_COLORS, apply_style, plot_class_score_heatmaps,
                            plot_line_panels, plot_reliability_diagrams, plot_uncertainty_sections, save_figure,
                            section_extent)
    from utils.train import get_device, set_seed
    from utils.uncertainty import (add_accumulators, empty_accumulators, ensemble_section, reliability_curve,
                                   summarize_accumulators, update_accumulators, vertical_distance_to_contact)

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
    RESULTS_BASE_DIR = Path("results/09_uncertainty")
    TEST_EVALUATION_DIR = Path("results/07_test")  # for the check against notebook 07

    N_CLASSES = 6
    SEEDS = [0, 1, 2, 3, 4]
    MIN_MEMBERS = 2  # mutual information needs at least two members
    DIRECTIONS = [INLINE, CROSSLINE]
    BOTH_DIRECTIONS = "both"
    SET_LABELS = {"test1": "Test 1", "test2": "Test 2"}

    # Ensembles: checkpoints <prefix>_seed<k>.pt; volumes are saved for the main protocol only
    ENSEMBLES = {
        "unet": {"label": "U-Net", "prefix": "unet", "save_volumes": True},
        "segformer": {"label": "SegFormer-B1", "prefix": "segformer", "save_volumes": True},
        "unet_all_last": {"label": "U-Net, train 300–700, last epoch", "prefix": "unet_all_last",
                          "save_volumes": False},
        "segformer_all_last": {"label": "SegFormer-B1, train 300–700, last epoch", "prefix": "segformer_all_last",
                               "save_volumes": False},
    }
    MAIN_ENSEMBLES = ["unet", "segformer"]

    N_CALIBRATION_BINS = 15
    N_HISTOGRAM_BINS = 1000  # entropy and mutual-information histograms, for the AUROC
    MAX_CONTACT_DISTANCE = 30  # samples; farther pixels share the last bin
    MAX_MEASURE = float(np.log(N_CLASSES))  # largest possible entropy, nats

    # Quick check, used automatically when there is no CUDA GPU
    QUICK_RUN = not torch.cuda.is_available()
    QUICK_SECTIONS_PER_DIRECTION = 3

    # Survey numbers (inline, crossline) of the first trace of each test volume
    FIRST_NUMBERS = {"test1": (100, 300), "test2": (100, 1001)}
    # Sections shown in the figures: (set, direction, survey number), as in notebook 07
    EXAMPLE_SECTIONS = [("test1", INLINE, 200), ("test2", CROSSLINE, 1100)]
    AMPLITUDE_CLIP_PERCENTILE = 99
    MEMBER_SHOWN = 0  # seed whose reliability curve is drawn next to the ensemble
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
    run_label = "quick_uncertainty" if QUICK_RUN else "uncertainty"
    run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
    figures_dir = run_dir / "figures"
    volumes_dir = run_dir / "volumes"
    volumes_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    if QUICK_RUN:
        print(f"QUICK CHECK: no CUDA GPU found; {QUICK_SECTIONS_PER_DIRECTION} sections per direction.")
    print("Outputs of this run:", run_dir)
    print("Device:", device)
"""))

cells.append(markdown_cell("""
    ## Test data
    Raw amplitudes are normalized with the z-score of the training block (the one stored in
    every checkpoint; checked below).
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
"""))

cells.append(markdown_cell("""
    ## Ensembles to evaluate
    An ensemble with fewer than `MIN_MEMBERS` checkpoints is skipped.
"""))
cells.append(code_cell("""
    ensemble_members = {}
    for ensemble_key in ENSEMBLES:
        found = []
        for seed in SEEDS:
            checkpoint_path = CHECKPOINT_DIR / f"{ENSEMBLES[ensemble_key]['prefix']}_seed{seed}.pt"
            if checkpoint_path.exists():
                found.append(checkpoint_path)
        print(f"{ENSEMBLES[ensemble_key]['label']:42s} {len(found)} of {len(SEEDS)} checkpoints")
        if len(found) >= MIN_MEMBERS:
            ensemble_members[ensemble_key] = found
"""))

cells.append(markdown_cell("""
    ## Section indices
    Every section of each volume and direction (a few evenly spaced ones in the quick check).
"""))
cells.append(code_cell("""
    def section_indices(volume_shape: tuple, direction: str) -> list[int]:
        \"\"\"Indices of the sections predicted along one direction.\"\"\"
        if direction == INLINE:
            n_sections = volume_shape[0]
        else:
            n_sections = volume_shape[1]
        if QUICK_RUN:
            return np.linspace(0, n_sections - 1, QUICK_SECTIONS_PER_DIRECTION).round().astype(int).tolist()
        return list(range(n_sections))
"""))

cells.append(markdown_cell("""
    ## Predict and accumulate
    For each ensemble, test set and direction: all members predict each section, the
    per-pixel measures are added to the counters, and (main protocol only) the ensemble
    prediction, entropy and mutual information are written to volumes with the layout of the
    data, (inline, crossline, depth), for notebook 10.
"""))
cells.append(code_cell("""
    accumulators = {}
    for ensemble_key in ensemble_members:
        models = []
        for checkpoint_path in ensemble_members[ensemble_key]:
            model, checkpoint = load_network(checkpoint_path, N_CLASSES, device)
            stored = checkpoint["config"]["normalization"]
            if stored["mean"] != normalization["mean"] or stored["std"] != normalization["std"]:
                raise RuntimeError(f"{checkpoint_path} was trained with another normalization.")
            models.append(model)
        save_volumes = ENSEMBLES[ensemble_key]["save_volumes"] and not QUICK_RUN

        for set_name in test_sets:
            seismic = test_sets[set_name]["seismic"]
            labels = test_sets[set_name]["labels"]
            for direction in DIRECTIONS:
                start_time = time.perf_counter()
                counters = empty_accumulators(len(models), N_CLASSES, N_CALIBRATION_BINS, N_HISTOGRAM_BINS,
                                              MAX_CONTACT_DISTANCE)
                if save_volumes:
                    prediction_volume = np.zeros(labels.shape, dtype=np.uint8)
                    entropy_volume = np.zeros(labels.shape, dtype=np.float16)
                    information_volume = np.zeros(labels.shape, dtype=np.float16)
                for index in section_indices(seismic.shape, direction):
                    section = get_section(seismic, direction, index)  # (depth, width)
                    label_section = get_section(labels, direction, index)
                    result = ensemble_section(models, section, label_section, device)
                    update_accumulators(counters, result, label_section, vertical_distance_to_contact(label_section),
                                        MAX_MEASURE)
                    if save_volumes:
                        # sections are (depth, width); volumes are (inline, crossline, depth)
                        if direction == INLINE:
                            prediction_volume[index] = result["prediction"].T
                            entropy_volume[index] = result["predictive_entropy"].T
                            information_volume[index] = result["mutual_information"].T
                        else:
                            prediction_volume[:, index] = result["prediction"].T
                            entropy_volume[:, index] = result["predictive_entropy"].T
                            information_volume[:, index] = result["mutual_information"].T
                accumulators[(ensemble_key, set_name, direction)] = counters
                if save_volumes:
                    stem = f"{ensemble_key}_ensemble_{set_name}_{direction}"
                    np.save(volumes_dir / f"{stem}_prediction.npy", prediction_volume)
                    np.save(volumes_dir / f"{stem}_entropy.npy", entropy_volume)
                    np.save(volumes_dir / f"{stem}_mutual_information.npy", information_volume)
                summary = summarize_accumulators(counters)
                print(f"{ENSEMBLES[ensemble_key]['label']:42s} | {set_name} | {direction:9s} | "
                      f"ensemble mIoU {summary['ensemble mIoU']:.4f} | ECE {summary['ensemble ECE']:.4f} | "
                      f"{time.perf_counter() - start_time:.0f} s")
            # both directions together, as in the benchmark format of notebook 07
            accumulators[(ensemble_key, set_name, BOTH_DIRECTIONS)] = add_accumulators(
                accumulators[(ensemble_key, set_name, INLINE)], accumulators[(ensemble_key, set_name, CROSSLINE)])
        del models
        torch.cuda.empty_cache()
"""))

cells.append(markdown_cell("""
    ## Scores table
    One row per ensemble, test set and direction ("both" pools inlines and crosslines).
"""))
cells.append(code_cell("""
    rows = []
    for key in accumulators:
        ensemble_key, set_name, direction = key
        row = {"ensemble": ENSEMBLES[ensemble_key]["label"], "key": ensemble_key, "set": SET_LABELS[set_name],
               "direction": direction}
        row.update(summarize_accumulators(accumulators[key]))
        rows.append(row)
    scores_table = pd.DataFrame(rows)
    scores_table.to_csv(run_dir / "uncertainty_metrics.csv", index=False)

    shown_columns = ["ensemble", "set", "ensemble mIoU", "member mIoU mean", "ensemble ECE", "member ECE mean",
                     "ensemble NLL", "member NLL mean", "mean entropy", "mean mutual information",
                     "entropy AUROC", "mutual information AUROC"]
    scores_table[scores_table["direction"] == BOTH_DIRECTIONS][shown_columns].round(3)
"""))

cells.append(markdown_cell("""
    ## Check: member scores match notebook 07
    Each member predicts the same pixels as in notebook 07, so its mIoU per test set and
    direction must match the latest `test_metrics.csv` there (up to non-deterministic GPU
    kernels). Skipped in the quick check and when notebook 07 has not run.
"""))
cells.append(code_cell("""
    test_tables = sorted(TEST_EVALUATION_DIR.glob("*_test_eval/test_metrics.csv"))
    if QUICK_RUN or len(test_tables) == 0:
        print("Check skipped.")
    else:
        reference_table = pd.read_csv(test_tables[-1])
        print("Compared with", test_tables[-1])
        largest_difference = 0.0
        n_compared = 0
        for key in accumulators:
            ensemble_key, set_name, direction = key
            if direction == BOTH_DIRECTIONS:
                continue
            for member_index in range(len(ensemble_members[ensemble_key])):
                run_name = ensemble_members[ensemble_key][member_index].stem
                selected = reference_table[(reference_table["run"] == run_name)
                                           & (reference_table["set"] == SET_LABELS[set_name])
                                           & (reference_table["direction"] == direction)]
                if len(selected) == 0:
                    continue
                recomputed = mean_iou(accumulators[key]["member_confusion"][member_index])
                largest_difference = max(largest_difference, abs(recomputed - float(selected["mIoU"].iloc[0])))
                n_compared += 1
        print(f"{n_compared} member scores compared; largest mIoU difference {largest_difference:.2e}")
"""))

cells.append(markdown_cell("""
    ## Curves for the figures
    Reliability curves, uncertainty and error rate by distance to the nearest true contact,
    and by true facies, with both directions pooled. Saved as JSON.
"""))
cells.append(code_cell("""
    curves = {}
    for key in accumulators:
        ensemble_key, set_name, direction = key
        if direction != BOTH_DIRECTIONS:
            continue
        counters = accumulators[key]
        entry = {"ensemble_reliability": reliability_curve(counters["ensemble_calibration"]),
                 "member_reliability": reliability_curve(counters["member_calibration"][MEMBER_SHOWN])}
        for group_name in ["by_contact_distance", "by_facies"]:
            group = counters[group_name]
            pixel_count = np.maximum(group["count"], 1)
            entry[group_name] = {"count": group["count"],
                                 "mean_entropy": group["entropy_sum"] / pixel_count,
                                 "mean_mutual_information": group["mutual_information_sum"] / pixel_count,
                                 "error_rate": group["error_count"] / pixel_count}
        curves[f"{ensemble_key}|{set_name}"] = entry

    curves_for_json = {}
    for curve_key in curves:
        curves_for_json[curve_key] = {}
        for part in curves[curve_key]:
            curves_for_json[curve_key][part] = {}
            for name in curves[curve_key][part]:
                curves_for_json[curve_key][part][name] = np.asarray(curves[curve_key][part][name]).tolist()
    save_json(curves_for_json, run_dir / "uncertainty_curves.json")
    print(len(curves), "curve sets saved")
"""))

cells.append(markdown_cell("""
    ## Figures: prediction, entropy and mutual information on one section of each test
    Main-protocol ensembles; the same sections as in notebook 07. Color scales are shared by
    both ensembles: entropy up to ln 6, mutual information up to the largest value shown.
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
        seismic_section = get_section(test_sets[set_name]["seismic"], direction, index)
        label_section = get_section(test_sets[set_name]["labels"], direction, index)

        rows_shown = {}
        for ensemble_key in MAIN_ENSEMBLES:
            if ensemble_key not in ensemble_members:
                continue
            models = []
            for checkpoint_path in ensemble_members[ensemble_key]:
                models.append(load_network(checkpoint_path, N_CLASSES, device)[0])
            result = ensemble_section(models, seismic_section, label_section, device)
            rows_shown[ENSEMBLES[ensemble_key]["label"]] = {"prediction": result["prediction"],
                                                            "entropy": result["predictive_entropy"],
                                                            "mutual_information": result["mutual_information"]}
            del models
        information_max = 0.0
        for name in rows_shown:
            information_max = max(information_max, float(rows_shown[name]["mutual_information"].max()))

        extent = section_extent(first_trace, seismic_section.shape[1], seismic_section.shape[0])
        clip = float(np.percentile(np.abs(seismic_section), AMPLITUDE_CLIP_PERCENTILE))
        fig = plot_uncertainty_sections(seismic_section, label_section, rows_shown, extent, clip, MAX_MEASURE,
                                        information_max, xlabel)
        fig.suptitle(f"{SET_LABELS[set_name]}, {direction} {survey_number}", fontsize=LABEL_FONT_SIZE)
        save_figure(fig, figures_dir / f"uncertainty_{set_name}_{direction}_{survey_number}.pdf")
        plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: reliability diagrams
    Accuracy against confidence (15 bins, both directions pooled) for the main-protocol
    ensembles (solid) and one of their members (dashed). Below the diagonal: overconfident.
"""))
cells.append(code_cell("""
    series_styles = {}
    reliability_panels = {}
    for set_name in SET_LABELS:
        reliability_panels[SET_LABELS[set_name]] = {}
        for ensemble_index in range(len(MAIN_ENSEMBLES)):
            ensemble_key = MAIN_ENSEMBLES[ensemble_index]
            curve_key = f"{ensemble_key}|{set_name}"
            if curve_key not in curves:
                continue
            label = ENSEMBLES[ensemble_key]["label"]
            ensemble_label = f"{label}, ensemble of {len(ensemble_members[ensemble_key])}"
            member_label = f"{label}, seed {MEMBER_SHOWN}"
            series_styles[ensemble_label] = {"color": SERIES_COLORS[ensemble_index], "linestyle": "-"}
            series_styles[member_label] = {"color": SERIES_COLORS[ensemble_index], "linestyle": "--"}
            reliability_panels[SET_LABELS[set_name]][ensemble_label] = curves[curve_key]["ensemble_reliability"]
            reliability_panels[SET_LABELS[set_name]][member_label] = curves[curve_key]["member_reliability"]
    fig = plot_reliability_diagrams(reliability_panels, series_styles)
    save_figure(fig, figures_dir / "reliability_test1_test2.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: uncertainty and error against the distance to the nearest true contact
    Distance in samples along the trace (the last point holds every pixel at
    `MAX_CONTACT_DISTANCE` or farther). Main-protocol ensembles; solid = test 1, dashed = test 2.
"""))
cells.append(code_cell("""
    distance_styles = {}
    distance_panels = {
        "Predictive entropy": {"ylabel": "Mean entropy (nats)", "series": {}},
        "Mutual information": {"ylabel": "Mean mutual information (nats)", "series": {}},
        "Errors": {"ylabel": "Error rate of the ensemble", "series": {}},
    }
    measure_names = {"Predictive entropy": "mean_entropy", "Mutual information": "mean_mutual_information",
                     "Errors": "error_rate"}
    distances = np.arange(MAX_CONTACT_DISTANCE + 1)
    for ensemble_index in range(len(MAIN_ENSEMBLES)):
        ensemble_key = MAIN_ENSEMBLES[ensemble_index]
        for set_name in SET_LABELS:
            curve_key = f"{ensemble_key}|{set_name}"
            if curve_key not in curves:
                continue
            label = f"{ENSEMBLES[ensemble_key]['label']}, {SET_LABELS[set_name]}"
            linestyle = "-" if set_name == "test1" else "--"
            distance_styles[label] = {"color": SERIES_COLORS[ensemble_index], "linestyle": linestyle}
            for panel_title in distance_panels:
                values = curves[curve_key]["by_contact_distance"][measure_names[panel_title]]
                distance_panels[panel_title]["series"][label] = (distances, values)
    fig = plot_line_panels(distance_panels, "Distance to the nearest true contact (samples)", distance_styles)
    save_figure(fig, figures_dir / "uncertainty_vs_contact_distance.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: mean predictive entropy per true facies
    Every evaluated ensemble, both directions pooled.
"""))
cells.append(code_cell("""
    entropy_tables = {}
    row_names = []
    for set_name in SET_LABELS:
        table_rows = []
        for ensemble_key in ensemble_members:
            table_rows.append(curves[f"{ensemble_key}|{set_name}"]["by_facies"]["mean_entropy"])
            if set_name == "test1":
                row_names.append(ENSEMBLES[ensemble_key]["label"])
        entropy_tables[SET_LABELS[set_name]] = np.array(table_rows)
    fig = plot_class_score_heatmaps(entropy_tables, row_names, "Mean predictive entropy (nats)", vmax=MAX_MEASURE)
    save_figure(fig, figures_dir / "entropy_per_facies_test1_test2.pdf")
    plt.show()

    facies_rows = []
    for curve_key in curves:
        ensemble_key, set_name = curve_key.split("|")
        by_facies = curves[curve_key]["by_facies"]
        for class_id in range(N_CLASSES):
            facies_rows.append({"ensemble": ENSEMBLES[ensemble_key]["label"], "set": SET_LABELS[set_name],
                                "facies": FACIES_NAMES[class_id], "pixels": int(by_facies["count"][class_id]),
                                "mean entropy": by_facies["mean_entropy"][class_id],
                                "mean mutual information": by_facies["mean_mutual_information"][class_id],
                                "error rate": by_facies["error_rate"][class_id]})
    facies_table = pd.DataFrame(facies_rows)
    facies_table.to_csv(run_dir / "uncertainty_per_facies.csv", index=False)
"""))

cells.append(markdown_cell("""
    ## Summary
    Main numbers for the log and the slides (both directions pooled).
"""))
cells.append(code_cell("""
    summary = {"ensembles": {}, "settings": {"n_calibration_bins": N_CALIBRATION_BINS,
                                             "max_contact_distance": MAX_CONTACT_DISTANCE, "quick_run": QUICK_RUN}}
    for row in rows:
        if row["direction"] != BOTH_DIRECTIONS:
            continue
        name = f"{row['ensemble']} | {row['set']}"
        summary["ensembles"][name] = {}
        for column in row:
            if column not in ["ensemble", "key", "set", "direction"]:
                summary["ensembles"][name][column] = float(row[column])
        print(f"{name:52s} mIoU {row['ensemble mIoU']:.3f} (members {row['member mIoU mean']:.3f}) | "
              f"ECE {row['ensemble ECE']:.3f} (members {row['member ECE mean']:.3f}) | "
              f"entropy {row['mean entropy']:.3f} | MI {row['mean mutual information']:.3f} | "
              f"AUROC H {row['entropy AUROC']:.3f}, MI {row['mutual information AUROC']:.3f}")
    save_json(summary, run_dir / "uncertainty_summary.json")
    print("Outputs of this run:", run_dir)
"""))

write_notebook(cells, NOTEBOOK_PATH)

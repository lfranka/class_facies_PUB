"""Build 14_delecao_gradcam.ipynb: deletion test of the Grad-CAM maps (H3).

Run from the project root:
    python scripts/build_14_delecao_gradcam.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("14_delecao_gradcam.ipynb")

cells = []

cells.append(markdown_cell("""
    # 14 - Deletion test of the Grad-CAM maps

    Notebook 11 showed that the Grad-CAM maps pass the randomization check (Adebayo et al.,
    2018): they change when the weights are random. That does not show that the pixels they
    mark are the ones the prediction depends on. The **deletion test** measures this directly:
    the pixels of a section are set to the training mean (0 after the z-score) in the order of
    the map, most salient first, and the confidence of the network in the explained class is
    recorded after each step. If the map is faithful, the confidence falls faster than when the
    same number of pixels is deleted in random order.

    Details:
    - Explained output, as in notebook 11: the logits of class c summed over the pixels the
      network predicts as c in the intact section. Confidence = mean softmax probability of c
      on those same pixels.
    - Deleted fractions: 0 to 50% of the section in steps of 10%. Random order: three
      permutations per section, shared by all classes. Ties of the Grad-CAM map (zeros) are
      broken at random.
    - Score: area under the relative-confidence curve (confidence / intact confidence), divided
      by the range; lower = faster fall. Ratio Grad-CAM / random below 1 = the map points to
      pixels that matter more than random ones.
    - Networks: U-Net (bottleneck, stride 16) and SegFormer-B1 (stage 4, stride 32), the layers
      of notebook 11, 5 seeds each. Sections: every 20th inline of test 1 and every 20th
      crossline of test 2. Classes with fewer than `MIN_TARGET_PIXELS` predicted pixels in a
      section are skipped.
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

    from utils.data import CROSSLINE, INLINE, get_section, load_volume
    from utils.evaluation import load_network
    from utils.io import load_json, make_run_dir, save_json
    from utils.plot import FACIES_NAMES, SERIES_COLORS, apply_style, plot_line_panels, save_figure
    from utils.train import get_device, set_seed
    from utils.xai import curve_area, delete_pixels, deletion_order, gradcam_maps, section_probabilities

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
    RESULTS_BASE_DIR = Path("results/14_deletion")

    N_CLASSES = 6
    SEEDS = [0, 1, 2, 3, 4]
    # Network label -> (checkpoint prefix, layer explained), as in notebook 11
    GRADCAM_RUNS = {"U-Net": ("unet", "bottleneck"), "SegFormer-B1": ("segformer", "stage4")}
    # (set, direction): every SECTION_STRIDE-th section along that direction
    SECTION_GROUPS = [("test1", INLINE), ("test2", CROSSLINE)]
    GROUP_LABELS = {("test1", INLINE): "Test 1 inlines", ("test2", CROSSLINE): "Test 2 crosslines"}
    SECTION_STRIDE = 20

    DELETED_FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    N_RANDOM_ORDERS = 3
    MIN_TARGET_PIXELS = 500  # skip a class predicted on fewer pixels in a section
    FILL_VALUE = 0.0  # normalized amplitude of a deleted pixel (the training mean)
    RANDOM_SEED = 0  # random orders and tie-breaking

    DEVICE_NAME = "auto"  # "cpu" or "auto" (GPU when available); inference only
    N_CPU_THREADS = 8

    # Quick check of the whole notebook on a few sections and one seed
    QUICK_RUN = False
    QUICK_SEEDS = [0]
    QUICK_SECTIONS_PER_GROUP = 1

    # Color per architecture; dashed = random order
    SERIES_STYLES = {
        "U-Net, Grad-CAM order": {"color": SERIES_COLORS[0], "linestyle": "-"},
        "U-Net, random order": {"color": SERIES_COLORS[0], "linestyle": "--"},
        "SegFormer-B1, Grad-CAM order": {"color": SERIES_COLORS[1], "linestyle": "-"},
        "SegFormer-B1, random order": {"color": SERIES_COLORS[1], "linestyle": "--"},
    }
"""))

cells.append(markdown_cell("""
    ## Seeds
    `rng` draws the random deletion orders and breaks ties in the Grad-CAM order.
"""))
cells.append(code_cell("""
    set_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)
"""))

cells.append(markdown_cell("""
    ## Run mode, output folder and device
"""))
cells.append(code_cell("""
    run_label = "quick_deletion" if QUICK_RUN else "deletion"
    run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
    figures_dir = run_dir / "figures"
    curves_dir = run_dir / "deletion_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    if DEVICE_NAME == "cpu":
        device = torch.device("cpu")
    else:
        device = get_device()
    if device.type == "cpu":
        torch.set_num_threads(N_CPU_THREADS)
    seeds = QUICK_SEEDS if QUICK_RUN else SEEDS
    print("Outputs of this run:", run_dir)
    print("Device:", device)
"""))

cells.append(markdown_cell("""
    ## Test data and sections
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

    sections = []
    for set_name, direction in SECTION_GROUPS:
        volume_shape = test_sets[set_name]["seismic"].shape
        n_sections = volume_shape[0] if direction == INLINE else volume_shape[1]
        indices = list(range(0, n_sections, SECTION_STRIDE))
        if QUICK_RUN:
            indices = indices[:QUICK_SECTIONS_PER_GROUP]
        for index in indices:
            sections.append({"set": set_name, "direction": direction, "index": index,
                             "section": get_section(test_sets[set_name]["seismic"], direction, index)})
    print(f"{len(sections)} sections")
"""))

cells.append(markdown_cell("""
    ## Random deletion orders
    Drawn once per section and shared by every network and class, so all compare to the same
    random baseline.
"""))
cells.append(code_cell("""
    for item in sections:
        orders = []
        for repeat in range(N_RANDOM_ORDERS):
            orders.append(rng.permutation(item["section"].size))
        item["random_orders"] = orders
"""))

cells.append(markdown_cell("""
    ## Deletion curves
    For each network seed and section: the Grad-CAM maps of every class (notebook 11 settings),
    the intact confidence, the confidence after each random deletion step (all classes at
    once) and after each Grad-CAM deletion step (one class at a time). Curves are written after
    each network, so a stopped run keeps what it finished.
"""))
cells.append(code_cell("""
    def deletion_batch(section: np.ndarray, order: np.ndarray) -> np.ndarray:
        \"\"\"Section with 10%, 20%, ... of its pixels deleted in the given order, shape (steps, depth, width).\"\"\"
        batch = []
        for fraction in DELETED_FRACTIONS[1:]:
            batch.append(delete_pixels(section, order, int(round(fraction * section.size)), FILL_VALUE))
        return np.stack(batch)


    records = []
    for network_label in GRADCAM_RUNS:
        prefix, layer_name = GRADCAM_RUNS[network_label]
        for seed in seeds:
            start_time = time.perf_counter()
            model, checkpoint = load_network(CHECKPOINT_DIR / f"{prefix}_seed{seed}.pt", N_CLASSES, device)
            model_records = []
            for item in sections:
                section = item["section"]
                prediction, maps = gradcam_maps(model, section, layer_name, N_CLASSES, device)
                intact = section_probabilities(model, section[None], device)[0]  # (n_classes, depth, width)
                classes = []
                intact_scores = {}
                for class_index in range(N_CLASSES):
                    mask = prediction == class_index
                    if mask.sum() >= MIN_TARGET_PIXELS:
                        classes.append(class_index)
                        intact_scores[class_index] = float(intact[class_index][mask].mean())

                # random orders: one forward pass per step serves every class
                random_curves = {}
                for class_index in classes:
                    random_curves[class_index] = []
                for order in item["random_orders"]:
                    probabilities = section_probabilities(model, deletion_batch(section, order), device)
                    for class_index in classes:
                        mask = prediction == class_index
                        curve = [1.0]
                        for step in range(probabilities.shape[0]):
                            curve.append(float(probabilities[step, class_index][mask].mean()) / intact_scores[class_index])
                        random_curves[class_index].append(curve)

                for class_index in classes:
                    mask = prediction == class_index
                    order = deletion_order(maps[class_index], rng)
                    probabilities = section_probabilities(model, deletion_batch(section, order), device)
                    gradcam_curve = [1.0]
                    for step in range(probabilities.shape[0]):
                        gradcam_curve.append(float(probabilities[step, class_index][mask].mean()) / intact_scores[class_index])
                    random_curve = np.mean(np.array(random_curves[class_index]), axis=0).tolist()
                    model_records.append({
                        "network": network_label, "seed": seed, "set": item["set"], "direction": item["direction"],
                        "index": item["index"], "class": FACIES_NAMES[class_index],
                        "n_target_pixels": int(mask.sum()), "intact_confidence": intact_scores[class_index],
                        "gradcam_curve": gradcam_curve, "random_curve": random_curve,
                        "gradcam_area": curve_area(DELETED_FRACTIONS, gradcam_curve),
                        "random_area": curve_area(DELETED_FRACTIONS, random_curve),
                    })
            with open(curves_dir / f"{prefix}_seed{seed}.json", "w") as file:
                json.dump(model_records, file)
            records.extend(model_records)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"{network_label:13s} seed {seed} | {len(model_records)} curves | "
                  f"{(time.perf_counter() - start_time) / 60:.1f} min", flush=True)
"""))

cells.append(markdown_cell("""
    ## Area ratio per network
    One row per (network, seed, section, class). The ratio Grad-CAM / random is computed per
    row and then averaged; the table gives the mean and standard deviation over the five seeds
    of the per-seed means.
"""))
cells.append(code_cell("""
    deletion_table = pd.DataFrame(records)
    deletion_table["area_ratio"] = deletion_table["gradcam_area"] / deletion_table["random_area"]
    deletion_table.drop(columns=["gradcam_curve", "random_curve"]).to_csv(run_dir / "deletion_per_curve.csv", index=False)

    group_names = []
    for set_name, direction in zip(deletion_table["set"], deletion_table["direction"]):
        group_names.append(GROUP_LABELS[(set_name, direction)])
    deletion_table["group"] = group_names

    per_seed = deletion_table.groupby(["network", "group", "seed"], sort=False)[["gradcam_area", "random_area", "area_ratio"]].mean()
    network_summary = per_seed.groupby(["network", "group"], sort=False).agg(["mean", "std"]).round(3)
    network_summary.to_csv(run_dir / "deletion_area_by_network.csv")
    display(network_summary)
"""))

cells.append(markdown_cell("""
    ## Area ratio per facies
    Mean over seeds, sections and both test groups; rare classes (Scruff, Zechstein) appear in
    fewer sections.
"""))
cells.append(code_cell("""
    per_seed_class = deletion_table.groupby(["network", "class", "seed"], sort=False)["area_ratio"].mean()
    class_summary = per_seed_class.groupby(["network", "class"], sort=False).agg(["mean", "std"]).round(3).unstack(0)
    class_counts = deletion_table.groupby(["class", "network"], sort=False).size().unstack(1)
    class_summary.to_csv(run_dir / "deletion_area_ratio_by_class.csv")
    display(class_summary)
    display(class_counts)
"""))

cells.append(markdown_cell("""
    ## Figure: relative confidence against the deleted fraction
    Mean over seeds, sections and classes. Solid = pixels deleted in Grad-CAM order; dashed =
    random order.
"""))
cells.append(code_cell("""
    panels = {}
    for set_name, direction in SECTION_GROUPS:
        group = GROUP_LABELS[(set_name, direction)]
        series = {}
        for network_label in GRADCAM_RUNS:
            rows = deletion_table[(deletion_table["network"] == network_label) & (deletion_table["group"] == group)]
            gradcam_mean = np.mean(np.array(rows["gradcam_curve"].tolist()), axis=0)
            random_mean = np.mean(np.array(rows["random_curve"].tolist()), axis=0)
            series[f"{network_label}, Grad-CAM order"] = (DELETED_FRACTIONS, gradcam_mean.tolist())
            series[f"{network_label}, random order"] = (DELETED_FRACTIONS, random_mean.tolist())
        panels[group] = {"ylabel": "Confidence / intact confidence", "series": series}
    fig = plot_line_panels(panels, xlabel="Deleted fraction of the section", series_styles=SERIES_STYLES,
                           legend_columns=2)
    save_figure(fig, figures_dir / "deletion_curves_test1_test2.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
"""))
cells.append(code_cell("""
    summary = {"seeds": seeds, "quick_run": QUICK_RUN, "device": str(device), "n_sections": len(sections),
               "deleted_fractions": DELETED_FRACTIONS, "n_random_orders": N_RANDOM_ORDERS, "by_network": {},
               "by_class": {}}
    for (network_label, group), row in network_summary.iterrows():
        summary["by_network"][f"{network_label} | {group}"] = {
            "gradcam_area": row[("gradcam_area", "mean")], "random_area": row[("random_area", "mean")],
            "area_ratio_mean": row[("area_ratio", "mean")], "area_ratio_std": row[("area_ratio", "std")]}
    for (network_label, class_name), value in per_seed_class.groupby(["network", "class"], sort=False).mean().items():
        summary["by_class"][f"{network_label} | {class_name}"] = float(value)
    save_json(summary, run_dir / "deletion_summary.json")
    print("Saved", run_dir / "deletion_summary.json")
"""))

write_notebook(cells, NOTEBOOK_PATH)
print("Wrote", NOTEBOOK_PATH)

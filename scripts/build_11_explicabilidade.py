"""Build 11_explicabilidade.ipynb: Grad-CAM of both networks and SegFormer attention.

Run from the project root:
    python scripts/build_11_explicabilidade.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("11_explicabilidade.ipynb")

cells = []

cells.append(markdown_cell("""
    # 11 - What the networks look at: Grad-CAM and SegFormer attention (course item 5)

    **Grad-CAM for segmentation** (Selvaraju et al., 2017; Vinogradova et al., 2020): for a
    facies class, the score is the sum of its logits over the pixels predicted as that class;
    the gradient of the score weights the channels of one layer, and the weighted sum (after
    ReLU) shows which regions support the class. Layers: the deepest of each network, the
    U-Net bottleneck (1/16 resolution) and the last SegFormer encoder stage (1/32). Maps are
    scaled to their maximum, so they show *where*, not *how much*.
    - *Randomization check* (Adebayo et al., 2018): the same maps from a network with random
      weights (same target pixels). A map that barely changes says little about the trained
      network (Spearman rank correlation near 1 = fails the check).
    - *Evidence inside the class*: share of the Grad-CAM mass that falls on the true pixels
      of the class itself; the rest comes from the context around it.

    **SegFormer attention**: every encoder block attends from each query cell to keys on a
    reduced grid (1/32 of the input in every stage). Shown: the attention of three query
    pixels, and the attention-weighted mean lateral and vertical distance between queries
    and keys, per stage, against the same distance for uniform attention (a head that looks
    everywhere equally). For comparison, the theoretical receptive field of the U-Net is
    computed below. This is the "global context" of the question of the work.

    Seed 0 of the main protocol for the maps; five seeds for the attention distances
    (every 20th section of each test volume and direction), with and without the random
    rotation. Inference on the CPU by default (a few minutes). Test 2 is only evaluated.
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

    from models.unet import N_LEVELS
    from utils.data import CROSSLINE, INLINE, get_section, load_volume
    from utils.evaluation import build_network, load_network
    from utils.io import load_json, make_run_dir, save_json
    from utils.plot import (FACIES_NAMES, NEUTRAL_COLOR, SERIES_COLORS, apply_style, plot_attention_queries,
                            plot_gradcam_maps, plot_line_panels, save_figure)
    from utils.train import get_device, set_seed
    from utils.xai import (attention_distances, gradcam_maps, query_attention_map, rank_correlation,
                           segformer_attentions, unet_receptive_field)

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
    RESULTS_BASE_DIR = Path("results/11_xai")

    N_CLASSES = 6
    SEEDS = [0, 1, 2, 3, 4]
    DIRECTIONS = [INLINE, CROSSLINE]
    SET_LABELS = {"test1": "Test 1", "test2": "Test 2"}
    # Survey numbers (inline, crossline) of the first trace of each test volume
    FIRST_NUMBERS = {"test1": (100, 300), "test2": (100, 1001)}

    # Grad-CAM: network name -> (checkpoint prefix, layer explained)
    GRADCAM_RUNS = {"U-Net": ("unet", "bottleneck"), "SegFormer-B1": ("segformer", "stage4")}
    GRADCAM_SEED = 0
    RANDOM_WEIGHTS_SEED = 0  # initialization of the randomized networks
    # (set, direction, survey number, classes shown); the figure shows three classes present in the section
    GRADCAM_SECTIONS = [("test1", INLINE, 200, [1, 3, 4]), ("test2", CROSSLINE, 1100, [1, 2, 3])]

    # Attention: checkpoint prefix -> label
    ATTENTION_RUNS = {"segformer": "SegFormer-B1", "segformer_rotation": "SegFormer-B1 + rotation"}
    SECTION_STRIDE = 20  # every 20th section of each volume and direction, for the distances
    ATTENTION_SECTION = ("test1", INLINE, 200)
    ATTENTION_QUERY_TRACE = 650  # survey crossline of the three query pixels
    ATTENTION_QUERY_CLASSES = [1, 2, 4]  # one query in the middle of each of these facies
    ATTENTION_STAGES_SHOWN = [1, 4]  # last block of these stages in the query figure
    UNIFORM_LABEL = "Uniform attention"

    UNET_KERNEL_SIZE = 3
    UNET_CONVS_PER_BLOCK = 2

    DEVICE_NAME = "cpu"  # "cpu" or "auto" (GPU when available); inference only
    N_CPU_THREADS = 4

    # Quick check of the whole notebook on a few sections and one seed
    QUICK_RUN = False
    QUICK_SEEDS = [0]
    QUICK_SECTIONS_PER_DIRECTION = 2

    SERIES_STYLES = {
        "SegFormer-B1": {"color": SERIES_COLORS[1], "linestyle": "-"},
        "SegFormer-B1 + rotation": {"color": SERIES_COLORS[1], "linestyle": "--"},
        UNIFORM_LABEL: {"color": NEUTRAL_COLOR, "linestyle": ":"},
    }
"""))

cells.append(markdown_cell("""
    ## Seeds
    Inference only; the seed fixes the random weights of the randomization check.
"""))
cells.append(code_cell("""
    set_seed(0)
"""))

cells.append(markdown_cell("""
    ## Run mode, output folder and device
"""))
cells.append(code_cell("""
    run_label = "quick_xai" if QUICK_RUN else "xai"
    run_dir = make_run_dir(RESULTS_BASE_DIR, run_label)
    figures_dir = run_dir / "figures"
    if DEVICE_NAME == "cpu":
        device = torch.device("cpu")
    else:
        device = get_device()
    if device.type == "cpu":
        torch.set_num_threads(N_CPU_THREADS)
    seeds = QUICK_SEEDS if QUICK_RUN else SEEDS
    print("Outputs of this run:", run_dir)
    print("Device:", device, "| CPU threads:", torch.get_num_threads())
"""))

cells.append(markdown_cell("""
    ## Test data
    Raw amplitudes normalized with the z-score of the training block (checked against each
    checkpoint).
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
    ## Helpers: example sections and checkpoints
"""))
cells.append(code_cell("""
    def example_section(set_name: str, direction: str, survey_number: int) -> dict:
        \"\"\"Normalized section, labels and first trace number of one section given by its survey number.\"\"\"
        if direction == INLINE:
            index = survey_number - FIRST_NUMBERS[set_name][0]
            first_trace = FIRST_NUMBERS[set_name][1]
        else:
            index = survey_number - FIRST_NUMBERS[set_name][1]
            first_trace = FIRST_NUMBERS[set_name][0]
        return {"section": get_section(test_sets[set_name]["seismic"], direction, index),
                "labels": get_section(test_sets[set_name]["labels"], direction, index),
                "first_trace": first_trace, "xlabel": "Crossline" if direction == INLINE else "Inline"}


    def load_checked_network(prefix: str, seed: int) -> tuple[torch.nn.Module, dict]:
        \"\"\"Load a checkpoint, check its normalization, and return the network and its configuration.\"\"\"
        model, checkpoint = load_network(CHECKPOINT_DIR / f"{prefix}_seed{seed}.pt", N_CLASSES, device)
        config = checkpoint["config"]
        if config["normalization"]["mean"] != normalization["mean"] or config["normalization"]["std"] != normalization["std"]:
            raise RuntimeError(f"{prefix}_seed{seed} was trained with another normalization.")
        return model, config
"""))

cells.append(markdown_cell("""
    # Grad-CAM

    ## Maps of the trained and of the randomized networks
    For each example section and network: Grad-CAM of every class; the randomized network
    (same architecture, random weights) explains the same target pixels. The share of the
    Grad-CAM mass on the true pixels of the class is also recorded. All maps are saved
    (`gradcam_<set>_<direction>_<number>.npz`).
"""))
cells.append(code_cell("""
    gradcam_results = {}
    check_rows = []
    for set_name, direction, survey_number, shown_classes in GRADCAM_SECTIONS:
        example = example_section(set_name, direction, survey_number)
        section_key = f"{set_name}_{direction}_{survey_number}"
        gradcam_results[section_key] = {}
        arrays_to_save = {}
        for network_name in GRADCAM_RUNS:
            start_time = time.perf_counter()
            prefix, layer_name = GRADCAM_RUNS[network_name]
            model, config = load_checked_network(prefix, GRADCAM_SEED)
            prediction, maps = gradcam_maps(model, example["section"], layer_name, N_CLASSES, device)
            target_masks = np.zeros((N_CLASSES,) + prediction.shape, dtype=bool)
            for class_index in range(N_CLASSES):
                target_masks[class_index] = prediction == class_index
            torch.manual_seed(RANDOM_WEIGHTS_SEED)
            random_model = build_network(config["model"], config["model_size"], N_CLASSES).to(device).eval()
            _, random_maps = gradcam_maps(random_model, example["section"], layer_name, N_CLASSES, device,
                                          target_masks=target_masks)
            gradcam_results[section_key][network_name] = {"prediction": prediction, "maps": maps}
            arrays_to_save[f"{prefix}_prediction"] = prediction
            arrays_to_save[f"{prefix}_maps"] = maps
            arrays_to_save[f"{prefix}_random_maps"] = random_maps
            for class_index in range(N_CLASSES):
                class_map = maps[class_index]
                inside_share = np.nan
                if not np.isnan(class_map).all() and class_map.sum() > 0:
                    inside_share = float(class_map[example["labels"] == class_index].sum() / class_map.sum())
                check_rows.append({"section": section_key, "network": network_name, "class": FACIES_NAMES[class_index],
                                   "predicted pixels": int(target_masks[class_index].sum()),
                                   "true pixels": int((example["labels"] == class_index).sum()),
                                   "share of Grad-CAM on the class": inside_share,
                                   "rank correlation with random weights": rank_correlation(class_map,
                                                                                            random_maps[class_index])})
            del model, random_model
            print(f"{section_key:22s} {network_name:13s} {time.perf_counter() - start_time:.0f} s")
        np.savez_compressed(run_dir / f"gradcam_{section_key}.npz", **arrays_to_save)

    gradcam_table = pd.DataFrame(check_rows)
    gradcam_table.to_csv(run_dir / "gradcam_checks.csv", index=False)
    display(gradcam_table.round(3))
"""))

cells.append(markdown_cell("""
    ## Figures: Grad-CAM of three facies per example section
    Black lines = true contacts.
"""))
cells.append(code_cell("""
    for set_name, direction, survey_number, shown_classes in GRADCAM_SECTIONS:
        example = example_section(set_name, direction, survey_number)
        section_key = f"{set_name}_{direction}_{survey_number}"
        maps_shown = {}
        for network_name in GRADCAM_RUNS:
            maps_shown[network_name] = {}
            for class_index in shown_classes:
                maps_shown[network_name][FACIES_NAMES[class_index]] = gradcam_results[section_key][network_name]["maps"][class_index]
        fig = plot_gradcam_maps(maps_shown, example["labels"], example["first_trace"], example["xlabel"])
        save_figure(fig, figures_dir / f"gradcam_{section_key}.pdf")
        plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary of the Grad-CAM checks
    Mean over the classes predicted in both example sections.
"""))
cells.append(code_cell("""
    gradcam_summary = (gradcam_table.groupby("network")[["share of Grad-CAM on the class",
                                                          "rank correlation with random weights"]]
                       .mean().round(3))
    display(gradcam_summary)
"""))

cells.append(markdown_cell("""
    # SegFormer attention

    ## Attention of three query pixels
    Seed 0, last block of stages 1 and 4, averaged over heads. Each key cell covers 32 x 32
    pixels, the real resolution of the keys. The star marks the query pixel; column title =
    facies of the query.
"""))
cells.append(code_cell("""
    attention_example = example_section(*ATTENTION_SECTION)
    query_trace_index = ATTENTION_QUERY_TRACE - attention_example["first_trace"]
    query_positions = []
    query_names = []
    for class_index in ATTENTION_QUERY_CLASSES:
        class_rows = np.where(attention_example["labels"][:, query_trace_index] == class_index)[0]
        if len(class_rows) == 0:
            raise ValueError(f"{FACIES_NAMES[class_index]} is not in the query trace; change ATTENTION_QUERY_TRACE.")
        query_positions.append((int(np.median(class_rows)), query_trace_index))
        query_names.append(FACIES_NAMES[class_index])
    print("Query pixels (depth sample, trace index):", query_positions)

    model, _ = load_checked_network("segformer", 0)
    example_attention = segformer_attentions(model, attention_example["section"], device)
    del model
    query_maps = {}
    for stage in ATTENTION_STAGES_SHOWN:
        last_block = max(np.where(np.array(example_attention["block_stages"]) == stage)[0])
        stage_maps = []
        for query_depth, query_trace in query_positions:
            stage_maps.append(query_attention_map(example_attention["attentions"][last_block],
                                                  example_attention["stage_strides"][stage - 1],
                                                  example_attention["key_stride"], example_attention["padded_shape"],
                                                  attention_example["section"].shape, query_depth, query_trace))
        query_maps[f"Stage {stage}"] = stage_maps
    fig = plot_attention_queries(query_maps, query_positions, query_names, attention_example["labels"],
                                 attention_example["first_trace"], attention_example["xlabel"])
    set_name, direction, survey_number = ATTENTION_SECTION
    save_figure(fig, figures_dir / f"attention_queries_{set_name}_{direction}_{survey_number}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Mean attention distance per block
    For every selected section: attention-weighted mean |lateral| and |vertical| distance
    between each query and the keys (queries centred in the padding are left out), and the
    same for uniform attention. One row per network seed, set, direction, section and block.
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


    distance_rows = []
    for prefix in ATTENTION_RUNS:
        for seed in seeds:
            start_time = time.perf_counter()
            model, _ = load_checked_network(prefix, seed)
            for set_name in test_sets:
                for direction in DIRECTIONS:
                    for index in section_indices(test_sets[set_name]["seismic"].shape, direction):
                        section = get_section(test_sets[set_name]["seismic"], direction, index)
                        attention = segformer_attentions(model, section, device)
                        for block in range(len(attention["attentions"])):
                            stage = attention["block_stages"][block]
                            distances = attention_distances(attention["attentions"][block],
                                                            attention["stage_strides"][stage - 1],
                                                            attention["key_stride"], attention["padded_shape"],
                                                            section.shape)
                            distance_rows.append({"run": prefix, "label": ATTENTION_RUNS[prefix], "seed": seed,
                                                  "set": set_name, "direction": direction, "section": index,
                                                  "block": block + 1, "stage": stage, **distances})
            del model
            print(f"{ATTENTION_RUNS[prefix]:24s} seed {seed} | {time.perf_counter() - start_time:.0f} s", flush=True)

    distance_table = pd.DataFrame(distance_rows)
    distance_table.to_csv(run_dir / "attention_distances_per_section.csv", index=False)
    print(len(distance_table), "rows")
"""))

cells.append(markdown_cell("""
    ## Distances per stage
    Mean over sections and both directions, then over the two blocks of each stage; mean
    and spread over seeds. "Ratio" = distance / distance of uniform attention (1 = no
    preference for nearby keys). Entropy 1 = attention spread evenly over all keys, near 0 =
    focused on a few keys: a ratio near 1 with a low entropy means focused on a few *distant*
    keys.
"""))
cells.append(code_cell("""
    measures = ["lateral", "vertical", "uniform_lateral", "uniform_vertical", "entropy"]
    per_seed = distance_table.groupby(["label", "seed", "set", "stage"], sort=False)[measures].mean().reset_index()
    per_seed["lateral ratio"] = per_seed["lateral"] / per_seed["uniform_lateral"]
    per_seed["vertical ratio"] = per_seed["vertical"] / per_seed["uniform_vertical"]
    per_seed.to_csv(run_dir / "attention_distances_per_stage_and_seed.csv", index=False)
    stage_means = (per_seed.groupby(["label", "set", "stage"], sort=False)
                   [measures + ["lateral ratio", "vertical ratio"]].agg(["mean", "std"]).round(2))
    stage_means.to_csv(run_dir / "attention_distances_per_stage.csv")
    display(stage_means)

    receptive_field = unet_receptive_field(N_LEVELS, UNET_KERNEL_SIZE, UNET_CONVS_PER_BLOCK)
    print(f"U-Net theoretical receptive field: {receptive_field} pixels "
          f"(a pixel can see at most {receptive_field // 2} traces to each side)")
"""))

cells.append(markdown_cell("""
    ## Figure: attention distance and entropy per stage
    Mean over seeds and over both test sets. Distances are divided by those of uniform
    attention on the same sections, so the dotted reference (uniform attention) is 1 in
    every panel.
"""))
cells.append(code_cell("""
    pooled_means = per_seed.groupby(["label", "stage"], sort=False)[["lateral ratio", "vertical ratio", "entropy"]].mean()
    stages = sorted(per_seed["stage"].unique().tolist())

    attention_panels = {}
    for measure, title, ylabel in [("lateral ratio", "Lateral distance", "Distance / uniform"),
                                   ("vertical ratio", "Vertical distance", "Distance / uniform"),
                                   ("entropy", "Spread of attention", "Normalized entropy")]:
        series = {}
        for prefix in ATTENTION_RUNS:
            values = []
            for stage in stages:
                values.append(pooled_means.loc[(ATTENTION_RUNS[prefix], stage), measure])
            series[ATTENTION_RUNS[prefix]] = (stages, values)
        series[UNIFORM_LABEL] = (stages, [1.0] * len(stages))
        attention_panels[title] = {"ylabel": ylabel, "series": series}
    fig = plot_line_panels(attention_panels, xlabel="SegFormer encoder stage", series_styles=SERIES_STYLES)
    for ax in fig.axes:
        ax.set_xticks(stages)
    save_figure(fig, figures_dir / "attention_distance_entropy_per_stage.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
"""))
cells.append(code_cell("""
    summary = {"quick_run": QUICK_RUN, "device": str(device), "seeds": seeds, "section_stride": SECTION_STRIDE,
               "gradcam_layers": {}, "unet_receptive_field_pixels": receptive_field,
               "gradcam_mean_over_classes": {}, "attention_per_stage": {}}
    for network_name in GRADCAM_RUNS:
        summary["gradcam_layers"][network_name] = GRADCAM_RUNS[network_name][1]
    for network_name, row in gradcam_summary.iterrows():
        summary["gradcam_mean_over_classes"][network_name] = row.to_dict()
    for (label, stage), row in pooled_means.iterrows():
        summary["attention_per_stage"][f"{label} | stage {stage}"] = row.to_dict()
    save_json(summary, run_dir / "xai_summary.json")
    print("Saved", run_dir / "xai_summary.json")
"""))

write_notebook(cells, NOTEBOOK_PATH)

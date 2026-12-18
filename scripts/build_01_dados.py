"""Build 01_dados.ipynb: download, check and describe the F3 benchmark data.

Run from the project root:
    python scripts/build_01_dados.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("01_dados.ipynb")

cells = []

cells.append(markdown_cell("""
    # 01 - F3 Netherlands data: download, integrity checks and description

    This notebook prepares the facies classification benchmark of Alaudah et al. (2019):

    1. downloads `data.zip` from Zenodo and checks its MD5 against the record;
    2. checks shapes, types and label values of the train, test 1 and test 2 volumes;
    3. describes amplitudes and class distributions, including the class fraction per depth (H1);
    4. defines the validation block and the normalization statistics, saved in `data/processed/`;
    5. plots an inline and a crossline with their labels.

    `data/raw/` is never modified after extraction, and no result file is overwritten.
"""))

cells.append(markdown_cell("""
    ## Imports
    Project helpers live in `utils/`; the notebook only calls them and shows results.
"""))
cells.append(code_cell("""
    import json
    import random
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from utils.data import (CROSSLINE, INLINE, amplitude_statistics, check_volume_pair,
                            class_fraction_by_depth, compute_normalization, count_labels,
                            download_file, extract_zip, get_section, load_volume,
                            make_inline_block_split)
    from utils.io import compute_file_hash, make_run_dir, save_json, save_json_or_verify
    from utils.plot import (FACIES_NAMES, NEUTRAL_COLOR, SERIES_COLORS, apply_style,
                            plot_class_distribution, plot_class_fraction_by_depth,
                            plot_sections_with_labels, plot_split_map, save_figure)

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
    Expected shapes and survey numbers come from the benchmark description. The expected
    train class fractions are inferred from the class weights (w = 1 - f) in the official code.
"""))
cells.append(code_cell("""
    # Zenodo record of the benchmark (DOI 10.5281/zenodo.3755060)
    ZENODO_URL = "https://zenodo.org/records/3755060/files/data.zip"
    EXPECTED_ZIP_MD5 = "bc5932279831a95c0b244fd765376d85"

    RAW_DIR = Path("data/raw")
    ZIP_PATH = RAW_DIR / "data.zip"
    EXTRACT_DIR = RAW_DIR / "f3_benchmark"
    VOLUME_DIR = EXTRACT_DIR / "data"  # the archive has a top-level "data/" folder
    PROCESSED_DIR = Path("data/processed")
    RESULTS_BASE_DIR = Path("results/01_data")
    # Earlier unzipped copy on the laptop; used only as a cross-check when present
    OLD_COPY_DIR = Path("../facies_classification_benchmark/data")

    VOLUME_NAMES = ["train", "test1", "test2"]
    VOLUME_LABELS = {"train": "Train", "test1": "Test 1", "test2": "Test 2"}
    RAW_FILES = {
        "train": ("train/train_seismic.npy", "train/train_labels.npy"),
        "test1": ("test_once/test1_seismic.npy", "test_once/test1_labels.npy"),
        "test2": ("test_once/test2_seismic.npy", "test_once/test2_labels.npy"),
    }
    # (inline, crossline, depth)
    EXPECTED_SHAPES = {"train": (401, 701, 255), "test1": (200, 701, 255), "test2": (601, 200, 255)}
    # Survey numbers of the first inline and crossline of each volume
    FIRST_INLINE = {"train": 300, "test1": 100, "test2": 100}
    FIRST_CROSSLINE = {"train": 300, "test1": 300, "test2": 1001}

    N_CLASSES = 6
    EXPECTED_TRAIN_FRACTIONS = [0.2849, 0.1189, 0.4844, 0.0654, 0.0317, 0.0148]
    FRACTION_TOLERANCE = 0.005

    # Validation block (decision D4): 10% of the training inlines at one edge, after a 10-inline gap.
    # "low" = inlines 300-339, the only edge block with all six classes ("high" has no Scruff)
    VAL_FRACTION = 0.10
    GAP_INLINES = 10
    VAL_BLOCK_SIDE = "low"

    # Sections of the main figure (survey numbers inside the training block)
    EXAMPLE_INLINE = 500
    EXAMPLE_CROSSLINE = 650
    AMPLITUDE_CLIP_PERCENTILE = 99

    SEED = 0
"""))

cells.append(markdown_cell("""
    ## Seeds
    No step here is random, but seeds are fixed so that later additions stay reproducible.
"""))
cells.append(code_cell("""
    random.seed(SEED)
    np.random.seed(SEED)
"""))

cells.append(markdown_cell("""
    ## Output folder
    Each run writes tables and figures to a new timestamped folder, so earlier results are kept.
"""))
cells.append(code_cell("""
    run_dir = make_run_dir(RESULTS_BASE_DIR, "data")
    figures_dir = run_dir / "figures"
    print("Outputs of this run:", run_dir)
"""))

cells.append(markdown_cell("""
    ## Download
    Downloads `data.zip` (about 1 GB) into `data/raw/`; skipped if the file is already there.
"""))
cells.append(code_cell("""
    download_file(ZENODO_URL, ZIP_PATH)
    print(f"{ZIP_PATH}: {ZIP_PATH.stat().st_size / 1e6:.1f} MB")
"""))

cells.append(markdown_cell("""
    ## MD5 check
    The archive must match the checksum published on Zenodo; otherwise the notebook stops.
"""))
cells.append(code_cell("""
    zip_md5 = compute_file_hash(ZIP_PATH, "md5")
    print("MD5 of data.zip:", zip_md5)
    if zip_md5 != EXPECTED_ZIP_MD5:
        raise ValueError("data.zip differs from the Zenodo record; delete it and download it again.")
    print("MD5 matches the Zenodo record.")
"""))

cells.append(markdown_cell("""
    ## Extraction
    Extracts the archive into its own folder inside `data/raw/` (skipped if already extracted).
"""))
cells.append(code_cell("""
    extracted_files = extract_zip(ZIP_PATH, EXTRACT_DIR)
    for path in extracted_files:
        print(f"{str(path):60s} {path.stat().st_size / 1e6:8.1f} MB")
"""))

cells.append(markdown_cell("""
    ## SHA-256 of the volumes
    Records a checksum per `.npy` file in `data/processed/raw_checksums.json`, so any later
    change to the raw data is detectable. When the earlier copy exists, it is compared too.
"""))
cells.append(code_cell("""
    raw_checksums = {}
    for volume_name in VOLUME_NAMES:
        for relative_path in RAW_FILES[volume_name]:
            raw_checksums[relative_path] = compute_file_hash(VOLUME_DIR / relative_path, "sha256")
    checksum_record = {"source": ZENODO_URL, "zip_md5": zip_md5, "sha256": raw_checksums}
    save_json_or_verify(checksum_record, PROCESSED_DIR / "raw_checksums.json")

    if OLD_COPY_DIR.exists():
        for relative_path in raw_checksums:
            old_hash = compute_file_hash(OLD_COPY_DIR / relative_path, "sha256")
            status = "same" if old_hash == raw_checksums[relative_path] else "DIFFERENT"
            print(f"Earlier copy, {relative_path:30s}: {status}")
    else:
        print("No earlier copy on this machine; cross-check skipped.")
"""))

cells.append(markdown_cell("""
    ## Integrity checks
    For each volume: expected shape, floating-point amplitudes without NaN or Inf,
    uint8 labels with every class 0-5 present and no other value. Any failure stops the notebook.
"""))
cells.append(code_cell("""
    check_rows = []
    for volume_name in VOLUME_NAMES:
        seismic_path, labels_path = RAW_FILES[volume_name]
        # memory mapping: the checks read the files without loading them whole
        seismic = np.load(VOLUME_DIR / seismic_path, mmap_mode="r")
        labels = np.load(VOLUME_DIR / labels_path, mmap_mode="r")
        check_volume_pair(seismic, labels, EXPECTED_SHAPES[volume_name], N_CLASSES)
        check_rows.append({
            "volume": volume_name,
            "shape (inline, crossline, depth)": seismic.shape,
            "seismic dtype": str(seismic.dtype),
            "labels dtype": str(labels.dtype),
            "checks": "passed",
        })
    pd.DataFrame(check_rows).set_index("volume")
"""))

cells.append(markdown_cell("""
    ## Amplitude statistics
    Compares the amplitude range of the three volumes; a scale difference in test 2 would
    matter for H4. Volumes are loaded one at a time as float32 to save memory.
"""))
cells.append(code_cell("""
    amplitude_rows = []
    for volume_name in VOLUME_NAMES:
        seismic = load_volume(VOLUME_DIR / RAW_FILES[volume_name][0], np.float32)
        statistics = amplitude_statistics(seismic)
        statistics["volume"] = volume_name
        amplitude_rows.append(statistics)
        del seismic  # free memory before loading the next volume
    amplitude_table = pd.DataFrame(amplitude_rows).set_index("volume")
    amplitude_table.to_csv(run_dir / "amplitude_statistics.csv")
    amplitude_table
"""))

cells.append(markdown_cell("""
    ## Label volumes
    Loads the three label volumes (uint8, about 140 MB together), used by the next cells.
"""))
cells.append(code_cell("""
    all_labels = {}
    for volume_name in VOLUME_NAMES:
        all_labels[volume_name] = load_volume(VOLUME_DIR / RAW_FILES[volume_name][1])
        print(f"{volume_name}: {all_labels[volume_name].shape}, {all_labels[volume_name].nbytes / 1e6:.0f} MB")
"""))

cells.append(markdown_cell("""
    ## Class distribution per volume
    Pixel counts per facies, saved in `data/processed/label_counts.json`. The train fractions are
    compared with those implied by the class weights of the official code.
"""))
cells.append(code_cell("""
    label_counts = {}
    class_fractions = {}
    for volume_name in VOLUME_NAMES:
        counts = count_labels(all_labels[volume_name], N_CLASSES)
        label_counts[volume_name] = counts.tolist()
        class_fractions[volume_name] = counts / counts.sum()
    save_json_or_verify({"class_names": FACIES_NAMES, "counts": label_counts},
                        PROCESSED_DIR / "label_counts.json")

    largest_difference = np.max(np.abs(class_fractions["train"] - np.array(EXPECTED_TRAIN_FRACTIONS)))
    print(f"Largest difference from the expected train fractions: {largest_difference:.4f}")
    if largest_difference > FRACTION_TOLERANCE:
        print("WARNING: train class fractions differ from the values implied by the official code.")

    percent_table = pd.DataFrame(index=FACIES_NAMES)
    for volume_name in VOLUME_NAMES:
        percent_table[f"{volume_name} (%)"] = 100 * class_fractions[volume_name]
    percent_table.to_csv(run_dir / "class_percentages.csv")
    percent_table.round(2)
"""))

cells.append(markdown_cell("""
    ## Figure: class distribution
    Grouped bars per facies; Scruff and Zechstein are the minority classes.
"""))
cells.append(code_cell("""
    distribution = {}
    for volume_name in VOLUME_NAMES:
        distribution[VOLUME_LABELS[volume_name]] = class_fractions[volume_name]
    fig = plot_class_distribution(distribution)
    save_figure(fig, figures_dir / "class_distribution.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Figure: class fraction per depth sample
    Descriptive evidence for H1: the narrower the depth interval of each facies, the more depth
    alone predicts it. The printed number is the in-sample accuracy of always predicting the
    most frequent class at each depth (train only; test labels are not used for any score).
"""))
cells.append(code_cell("""
    fractions_by_depth = {}
    for volume_name in VOLUME_NAMES:
        fractions_by_depth[VOLUME_LABELS[volume_name]] = class_fraction_by_depth(all_labels[volume_name], N_CLASSES)

    # every depth sample has the same number of traces, so the mean of the row maxima is the accuracy
    depth_only_accuracy = fractions_by_depth["Train"].max(axis=1).mean()
    print(f"Train, in-sample accuracy of a depth-only lookup: {depth_only_accuracy:.3f}")

    fig = plot_class_fraction_by_depth(fractions_by_depth)
    save_figure(fig, figures_dir / "class_fraction_by_depth.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Validation split (decision D4)
    10% of the training inlines, at the edge chosen in `VAL_BLOCK_SIDE`, form the validation
    block, after a 10-inline gap. Training and validation share no pixel in either direction.
    Test 1 and test 2 are not used here.
"""))
cells.append(code_cell("""
    split = make_inline_block_split(EXPECTED_SHAPES["train"][0], VAL_FRACTION, GAP_INLINES, VAL_BLOCK_SIDE)
    inline_numbers = {}
    for part in split:
        start, stop = split[part]
        inline_numbers[part] = [FIRST_INLINE["train"] + start, FIRST_INLINE["train"] + stop - 1]
    split_record = {
        "volume": "train",
        "axis": "inline",
        "index_ranges_half_open": split,
        "inline_numbers_inclusive": inline_numbers,
        "val_fraction": VAL_FRACTION,
        "gap_inlines": GAP_INLINES,
        "val_block_side": VAL_BLOCK_SIDE,
    }
    save_json_or_verify(split_record, PROCESSED_DIR / "split.json")

    for part in split:
        n_inlines = split[part][1] - split[part][0]
        print(f"{part:5s}: inlines {inline_numbers[part][0]}-{inline_numbers[part][1]} ({n_inlines} inlines)")
"""))

cells.append(markdown_cell("""
    ## Class distribution of the training and validation blocks
    A class missing from the validation block cannot be validated, and its false positives
    would set its IoU to zero, distorting the validation mIoU used to select the epoch.
"""))
cells.append(code_cell("""
    block_percentages = pd.DataFrame(index=FACIES_NAMES)
    for part in ["train", "val"]:
        start, stop = split[part]
        block_counts = count_labels(all_labels["train"][start:stop], N_CLASSES)
        block_percentages[f"{part} block (%)"] = 100 * block_counts / block_counts.sum()
        if part == "val":
            for class_id in range(N_CLASSES):
                if block_counts[class_id] == 0:
                    print(f"WARNING: {FACIES_NAMES[class_id]} is absent from the validation block.")
    block_percentages.to_csv(run_dir / "block_class_percentages.csv")
    block_percentages.round(2)
"""))

cells.append(markdown_cell("""
    ## Figure: map of the data splits
    Inline-crossline view of the training, gap, validation, test 1 and test 2 regions.
"""))
cells.append(code_cell("""
    train_crosslines = [FIRST_CROSSLINE["train"], FIRST_CROSSLINE["train"] + EXPECTED_SHAPES["train"][1] - 1]
    test_regions = {}
    for volume_name in ["test1", "test2"]:
        n_inlines, n_crosslines, n_depth = EXPECTED_SHAPES[volume_name]
        test_regions[volume_name] = {
            "inlines": [FIRST_INLINE[volume_name], FIRST_INLINE[volume_name] + n_inlines - 1],
            "crosslines": [FIRST_CROSSLINE[volume_name], FIRST_CROSSLINE[volume_name] + n_crosslines - 1],
        }

    regions = [
        {"name": "Training", "inlines": inline_numbers["train"], "crosslines": train_crosslines,
         "color": SERIES_COLORS[0], "show_label": True},
        {"name": "Gap", "inlines": inline_numbers["gap"], "crosslines": train_crosslines,
         "color": NEUTRAL_COLOR, "show_label": False},
        {"name": "Validation", "inlines": inline_numbers["val"], "crosslines": train_crosslines,
         "color": SERIES_COLORS[1], "show_label": True},
        {"name": "Test 1", "inlines": test_regions["test1"]["inlines"],
         "crosslines": test_regions["test1"]["crosslines"], "color": SERIES_COLORS[2], "show_label": True},
        {"name": "Test 2", "inlines": test_regions["test2"]["inlines"],
         "crosslines": test_regions["test2"]["crosslines"], "color": SERIES_COLORS[3], "show_label": True},
    ]
    fig = plot_split_map(regions)
    save_figure(fig, figures_dir / "split_map.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Normalization statistics
    Mean and standard deviation of the amplitudes in the training block only (no validation
    or test data), saved in `data/processed/normalization.json` for z-score normalization.
"""))
cells.append(code_cell("""
    train_seismic = load_volume(VOLUME_DIR / RAW_FILES["train"][0], np.float32)
    train_start, train_stop = split["train"]
    normalization = compute_normalization(train_seismic[train_start:train_stop])
    normalization["computed_on"] = f"train volume, inline indices [{train_start}, {train_stop})"
    save_json_or_verify(normalization, PROCESSED_DIR / "normalization.json")
    print(normalization)
"""))

cells.append(markdown_cell("""
    ## Figure: inline and crossline with labels
    Raw amplitudes (symmetric gray scale clipped at the 99th percentile of |amplitude|) next to
    the facies labels. The dashed lines mark where the two sections intersect.
"""))
cells.append(code_cell("""
    inline_index = EXAMPLE_INLINE - FIRST_INLINE["train"]
    crossline_index = EXAMPLE_CROSSLINE - FIRST_CROSSLINE["train"]
    inline_seismic = get_section(train_seismic, INLINE, inline_index)  # (depth, crossline)
    inline_labels = get_section(all_labels["train"], INLINE, inline_index)
    crossline_seismic = get_section(train_seismic, CROSSLINE, crossline_index)  # (depth, inline)
    crossline_labels = get_section(all_labels["train"], CROSSLINE, crossline_index)

    both_sections = np.concatenate([inline_seismic.ravel(), crossline_seismic.ravel()])
    amplitude_clip = float(np.percentile(np.abs(both_sections), AMPLITUDE_CLIP_PERCENTILE))

    fig = plot_sections_with_labels(inline_seismic, inline_labels, crossline_seismic, crossline_labels,
                                    EXAMPLE_INLINE, EXAMPLE_CROSSLINE,
                                    FIRST_CROSSLINE["train"], FIRST_INLINE["train"], amplitude_clip)
    save_figure(fig, figures_dir / "f3_sections_with_labels.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
    Collects the checks and derived values in `data_summary.json` inside the run folder.
"""))
cells.append(code_cell("""
    shapes = {}
    for volume_name in VOLUME_NAMES:
        shapes[volume_name] = list(EXPECTED_SHAPES[volume_name])
    summary = {
        "zip_md5": zip_md5,
        "md5_matches_zenodo": zip_md5 == EXPECTED_ZIP_MD5,
        "shapes_inline_crossline_depth": shapes,
        "integrity_checks": "passed",
        "label_counts": label_counts,
        "train_depth_only_accuracy_in_sample": float(depth_only_accuracy),
        "split": split_record,
        "normalization": normalization,
    }
    save_json(summary, run_dir / "data_summary.json")
    print(json.dumps(summary, indent=2))
"""))

write_notebook(cells, NOTEBOOK_PATH)

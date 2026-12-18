"""Build 03_atributos.ipynb: seismic attributes for the classical baselines.

Run from the project root:
    python scripts/build_03_atributos.py [--overwrite]
"""

from pathlib import Path

from nb_builder import code_cell, markdown_cell, write_notebook

NOTEBOOK_PATH = Path("03_atributos.ipynb")

cells = []

cells.append(markdown_cell("""
    # 03 - Seismic attributes for the classical baselines

    Computes, for every pixel of the train, test 1 and test 2 volumes, the attributes used by
    the Random Forest and the logistic regression (course item 2) and by the exploratory
    analysis (item 1):

    - from the analytic trace (Hilbert transform along depth): envelope (instantaneous
      amplitude), cosine of the instantaneous phase and instantaneous frequency;
    - RMS amplitude in a vertical window;
    - GLCM textures (contrast, homogeneity, energy) in a sliding window on inline sections.

    Test volumes only provide seismic amplitudes here; their labels are not read.
    Results go to `data/processed/attributes/`; files that already exist are not recomputed.
    Needs `01_dados.ipynb` (raw data and `split.json`).
"""))

cells.append(markdown_cell("""
    ## Imports
"""))
cells.append(code_cell("""
    import random
    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from utils.attributes import (ATTRIBUTE_NAMES, GLCM_OFFSETS, attribute_paths,
                                  compute_volume_attributes, load_attribute_volumes)
    from utils.data import INLINE, get_section, load_volume
    from utils.io import load_json, make_run_dir, save_json, save_json_or_verify
    from utils.plot import apply_style, plot_attribute_panels, save_figure, section_extent

    apply_style()
"""))

cells.append(markdown_cell("""
    ## Constants and paths
    Window lengths follow common practice for F3 (11 samples, about 44 ms at 4 ms sampling).
    The GLCM uses 16 gray levels between plus and minus the 99th percentile of |amplitude|
    of the training block.
"""))
cells.append(code_cell("""
    RAW_VOLUME_DIR = Path("data/raw/f3_benchmark/data")
    RAW_SEISMIC_FILES = {
        "train": RAW_VOLUME_DIR / "train" / "train_seismic.npy",
        "test1": RAW_VOLUME_DIR / "test_once" / "test1_seismic.npy",
        "test2": RAW_VOLUME_DIR / "test_once" / "test2_seismic.npy",
    }
    VOLUME_NAMES = ["train", "test1", "test2"]
    SPLIT_PATH = Path("data/processed/split.json")
    ATTRIBUTE_DIR = Path("data/processed/attributes")
    ATTRIBUTE_INFO_PATH = ATTRIBUTE_DIR / "attribute_info.json"
    RESULTS_BASE_DIR = Path("results/03_attributes")

    RMS_WINDOW = 11  # samples
    GLCM_LEVELS = 16
    GLCM_WINDOW = 11  # samples, square window
    GLCM_CLIP_PERCENTILE = 99
    CLIP_DIGITS = 6  # significant digits kept, so the saved value is reproducible

    # Section of the attribute figure (survey numbers of the training volume)
    FIRST_INLINE = 300
    FIRST_CROSSLINE = 300
    EXAMPLE_INLINE = 500

    SEED = 0
"""))

cells.append(markdown_cell("""
    ## Seeds
    Nothing here is random; seeds are fixed for consistency with the other notebooks.
"""))
cells.append(code_cell("""
    random.seed(SEED)
    np.random.seed(SEED)
"""))

cells.append(markdown_cell("""
    ## Output folder
"""))
cells.append(code_cell("""
    run_dir = make_run_dir(RESULTS_BASE_DIR, "attributes")
    figures_dir = run_dir / "figures"
    print("Outputs of this run:", run_dir)
"""))

cells.append(markdown_cell("""
    ## Attribute parameters
    The GLCM clip value comes from the training block only. All parameters are saved in
    `attribute_info.json`; a later run with different parameters stops instead of mixing files.
"""))
cells.append(code_cell("""
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    train_start, train_stop = split["train"]
    train_seismic = load_volume(RAW_SEISMIC_FILES["train"], np.float32)
    clip_value = float(np.percentile(np.abs(train_seismic[train_start:train_stop]), GLCM_CLIP_PERCENTILE))
    clip_value = float(f"{clip_value:.{CLIP_DIGITS}g}")

    attribute_info = {
        "attributes": ATTRIBUTE_NAMES,
        "rms_window_samples": RMS_WINDOW,
        "glcm_levels": GLCM_LEVELS,
        "glcm_window_samples": GLCM_WINDOW,
        "glcm_offsets_depth_width": GLCM_OFFSETS,
        "glcm_clip_value": clip_value,
        "glcm_clip_computed_on": f"train volume, inline indices [{train_start}, {train_stop})",
        "inst_frequency_unit": "cycles per sample, clipped to [0, 0.5]",
        "glcm_sections": "inline sections, (depth, crossline)",
    }
    save_json_or_verify(attribute_info, ATTRIBUTE_INFO_PATH)
    print(f"GLCM clip value: {clip_value}")
"""))

cells.append(markdown_cell("""
    ## Compute and save the attributes
    Inline by inline, written straight to disk (about 0.55 GB per attribute for the three
    volumes together). This is the slow step, roughly 20 min on a laptop CPU, done once.
"""))
cells.append(code_cell("""
    computing_minutes = {}
    for volume_name in VOLUME_NAMES:
        print(f"{volume_name}:")
        start_time = time.perf_counter()
        seismic = np.load(RAW_SEISMIC_FILES[volume_name], mmap_mode="r")
        compute_volume_attributes(seismic, attribute_paths(ATTRIBUTE_DIR, volume_name), RMS_WINDOW,
                                  clip_value, GLCM_LEVELS, GLCM_WINDOW)
        computing_minutes[volume_name] = (time.perf_counter() - start_time) / 60
        print(f"  {computing_minutes[volume_name]:.1f} min")
"""))

cells.append(markdown_cell("""
    ## Attribute statistics
    Range and spread of each attribute per volume; the notebook stops if any value is NaN.
"""))
cells.append(code_cell("""
    statistics_rows = []
    for volume_name in VOLUME_NAMES:
        volumes = load_attribute_volumes(attribute_paths(ATTRIBUTE_DIR, volume_name))
        for name in ATTRIBUTE_NAMES:
            values = np.asarray(volumes[name])
            n_missing = int(np.count_nonzero(~np.isfinite(values)))
            if n_missing > 0:
                raise ValueError(f"{volume_name}/{name} has {n_missing} NaN or infinite values.")
            statistics_rows.append({
                "volume": volume_name,
                "attribute": name,
                "mean": float(values.mean(dtype=np.float64)),
                "std": float(values.std(dtype=np.float64)),
                "min": float(values.min()),
                "max": float(values.max()),
            })
    statistics_table = pd.DataFrame(statistics_rows).set_index(["attribute", "volume"]).sort_index()
    statistics_table.to_csv(run_dir / "attribute_statistics.csv")
    statistics_table.round(4)
"""))

cells.append(markdown_cell("""
    ## Figure: attributes of one inline
    Amplitude and the seven attributes of the same training inline.
"""))
cells.append(code_cell("""
    inline_index = EXAMPLE_INLINE - FIRST_INLINE
    train_volumes = load_attribute_volumes(attribute_paths(ATTRIBUTE_DIR, "train"))
    sections = {"amplitude": get_section(train_seismic, INLINE, inline_index)}
    for name in ATTRIBUTE_NAMES:
        sections[name] = get_section(train_volumes[name], INLINE, inline_index)
    extent = section_extent(FIRST_CROSSLINE, sections["amplitude"].shape[1], sections["amplitude"].shape[0])
    fig = plot_attribute_panels(sections, extent, "Crossline")
    save_figure(fig, figures_dir / f"attributes_inline_{EXAMPLE_INLINE}.pdf")
    plt.show()
"""))

cells.append(markdown_cell("""
    ## Summary
"""))
cells.append(code_cell("""
    summary = {"attribute_info": attribute_info, "computing_minutes": computing_minutes}
    save_json(summary, run_dir / "attributes_summary.json")
    for volume_name in VOLUME_NAMES:
        print(f"{volume_name}: {computing_minutes[volume_name]:.1f} min")
"""))

write_notebook(cells, NOTEBOOK_PATH)

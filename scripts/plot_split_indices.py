"""Draw the map of the data splits with array indices on the axes.

Reads the validation split (data/processed/split.json) and the shapes of the
official .npy files, and saves the figure in a new folder under results/01_data/.

Run from the repository root:
    python scripts/plot_split_indices.py
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # so that "utils" can be imported from scripts/

from utils.io import load_json, make_run_dir  # noqa: E402
from utils.plot import (NEUTRAL_COLOR, SERIES_COLORS, apply_style,  # noqa: E402
                        plot_split_index_map, save_figure)

SPLIT_PATH = REPO_ROOT / "data" / "processed" / "split.json"
VOLUME_DIR = REPO_ROOT / "data" / "raw" / "f3_benchmark" / "data"
SEISMIC_FILES = {
    "train": VOLUME_DIR / "train" / "train_seismic.npy",
    "test1": VOLUME_DIR / "test_once" / "test1_seismic.npy",
    "test2": VOLUME_DIR / "test_once" / "test2_seismic.npy",
}
RESULTS_BASE_DIR = REPO_ROOT / "results" / "01_data"
FIGURE_NAME = "split_index_map.pdf"

# Survey numbers of the first inline and crossline of each file (Alaudah et al., 2019)
FIRST_INLINE = {"train": 300, "test1": 100, "test2": 100}
FIRST_CROSSLINE = {"train": 300, "test1": 300, "test2": 1001}
# Whole-survey index 0 is the smallest line number of the labelled area
SURVEY_FIRST_INLINE = 100
SURVEY_FIRST_CROSSLINE = 300


def read_shape(path: Path) -> tuple:
    """Shape of a .npy file, read from its header without loading the data.

    Parameters
    ----------
    path : Path
        Path to the .npy file.

    Returns
    -------
    tuple
        Array shape, here (inline, crossline, depth).
    """
    volume = np.load(path, mmap_mode="r")
    return volume.shape


def file_to_survey_range(first_index: int, last_index: int, file_first_number: int,
                         survey_first_number: int) -> list[int]:
    """Convert an inclusive index range inside one file to whole-survey indices.

    Parameters
    ----------
    first_index, last_index : int
        Inclusive index range inside the file.
    file_first_number : int
        Survey number of index 0 of the file.
    survey_first_number : int
        Survey number of whole-survey index 0.

    Returns
    -------
    list[int]
        [first, last] whole-survey indices, inclusive.
    """
    offset = file_first_number - survey_first_number
    return [first_index + offset, last_index + offset]


def range_text(index_range: list[int]) -> str:
    """Write an inclusive range as "first–last".

    Parameters
    ----------
    index_range : list[int]
        [first, last], inclusive.

    Returns
    -------
    str
        Text such as "50–400".
    """
    return f"{index_range[0]}–{index_range[1]}"


def build_regions(split: dict, shapes: dict) -> list[dict]:
    """Regions of the map, with whole-survey ranges and the text of each one.

    Parameters
    ----------
    split : dict
        Half-open inline index ranges [start, stop) of "train", "gap" and "val"
        inside the training file.
    shapes : dict
        File name -> shape (inline, crossline, depth).

    Returns
    -------
    list[dict]
        Regions in the format of ``plot_split_index_map``.
    """
    regions = []

    # Training, gap and validation: inline blocks of the training file, all its crosslines
    train_crosslines_file = [0, shapes["train"][1] - 1]
    train_crosslines = file_to_survey_range(train_crosslines_file[0], train_crosslines_file[1],
                                            FIRST_CROSSLINE["train"], SURVEY_FIRST_CROSSLINE)
    block_names = {"train": "Training", "gap": "Gap (not used)", "val": "Validation"}
    block_colors = {"train": SERIES_COLORS[0], "gap": NEUTRAL_COLOR, "val": SERIES_COLORS[1]}
    for block in ["train", "gap", "val"]:
        start, stop = split[block]
        inlines_file = [start, stop - 1]  # half-open [start, stop) -> inclusive
        inlines = file_to_survey_range(inlines_file[0], inlines_file[1],
                                       FIRST_INLINE["train"], SURVEY_FIRST_INLINE)
        center_crossline = (train_crosslines[0] + train_crosslines[1]) / 2
        center_inline = (inlines[0] + inlines[1]) / 2
        if block == "train":
            text = (f"{block_names[block]}\n"
                    f"train_seismic.npy: inline {range_text(inlines_file)}, "
                    f"crossline {range_text(train_crosslines_file)}\n"
                    f"(whole survey: inline {range_text(inlines)}, crossline {range_text(train_crosslines)})")
            text_xy = (center_crossline, center_inline + 40)
            arrow = False
        elif block == "gap":
            text = (f"{block_names[block]}\n"
                    f"train_seismic.npy: inline {range_text(inlines_file)} "
                    f"(whole survey: {range_text(inlines)})")
            # gap is too thin for text: write it inside the training block, with an arrow
            text_xy = (center_crossline, inlines[1] + 60)
            arrow = True
        else:
            text = (f"{block_names[block]}   train_seismic.npy: inline {range_text(inlines_file)} "
                    f"(whole survey: {range_text(inlines)})")
            text_xy = (center_crossline, center_inline)
            arrow = False
        regions.append({"inlines": inlines, "crosslines": train_crosslines, "color": block_colors[block],
                        "text": text, "text_xy": text_xy, "arrow": arrow})

    # Test 1 and test 2: each file is used whole
    test_names = {"test1": "Test 1", "test2": "Test 2"}
    test_colors = {"test1": SERIES_COLORS[2], "test2": SERIES_COLORS[3]}
    for volume_name in ["test1", "test2"]:
        n_inlines, n_crosslines, n_depth = shapes[volume_name]
        inlines_file = [0, n_inlines - 1]
        crosslines_file = [0, n_crosslines - 1]
        inlines = file_to_survey_range(inlines_file[0], inlines_file[1],
                                       FIRST_INLINE[volume_name], SURVEY_FIRST_INLINE)
        crosslines = file_to_survey_range(crosslines_file[0], crosslines_file[1],
                                          FIRST_CROSSLINE[volume_name], SURVEY_FIRST_CROSSLINE)
        file_name = SEISMIC_FILES[volume_name].name
        if volume_name == "test1":
            text = (f"{test_names[volume_name]}\n"
                    f"{file_name}: inline {range_text(inlines_file)}, crossline {range_text(crosslines_file)}\n"
                    f"(whole survey: inline {range_text(inlines)}, crossline {range_text(crosslines)})")
        else:
            # narrow strip: one item per line
            text = (f"{test_names[volume_name]}\n{file_name}\n"
                    f"inline {range_text(inlines_file)}\ncrossline {range_text(crosslines_file)}\n\n"
                    f"(whole survey:\ninline {range_text(inlines)}\ncrossline {range_text(crosslines)})")
        text_xy = ((crosslines[0] + crosslines[1]) / 2, (inlines[0] + inlines[1]) / 2)
        regions.append({"inlines": inlines, "crosslines": crosslines, "color": test_colors[volume_name],
                        "text": text, "text_xy": text_xy, "arrow": False})
    return regions


def main() -> None:
    """Build the regions, draw the map and save it in a new results folder."""
    apply_style()
    split = load_json(SPLIT_PATH)["index_ranges_half_open"]
    shapes = {}
    for volume_name in SEISMIC_FILES:
        shapes[volume_name] = read_shape(SEISMIC_FILES[volume_name])
    regions = build_regions(split, shapes)
    fig = plot_split_index_map(regions, SURVEY_FIRST_INLINE, SURVEY_FIRST_CROSSLINE)
    run_dir = make_run_dir(RESULTS_BASE_DIR, "split_indices")
    save_figure(fig, run_dir / "figures" / FIGURE_NAME)


if __name__ == "__main__":
    main()

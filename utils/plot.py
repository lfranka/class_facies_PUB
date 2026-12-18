"""Figure style, fixed facies colors and plotting functions.

Figures are created at their final size in the article (inches) and saved as PDF.
Style is set only here, through ``apply_style()``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

# Article layout [adjust when the target journal is chosen]
SINGLE_COLUMN_WIDTH = 3.5  # inches
DOUBLE_COLUMN_WIDTH = 7.5  # inches

LABEL_FONT_SIZE = 9  # axis labels and titles
SMALL_FONT_SIZE = 8  # ticks, legends, colorbars (absolute minimum)
PANEL_LETTER_SIZE = 10
LINE_WIDTH = 0.8  # minimum line width in points
SAVE_DPI = 300
SCREEN_DPI = 150  # only for display inside notebooks

# Facies of the F3 benchmark, in label order (0 to 5), as named in the article.
FACIES_NAMES = [
    "Upper North Sea",
    "Middle North Sea",
    "Lower North Sea",
    "Rijnland/Chalk",
    "Scruff",
    "Zechstein",
]
# ColorBrewer RdYlBu (6 classes), the palette of Alaudah et al. (2019);
# ordered like the stratigraphy and colorblind-safe.
FACIES_COLORS = ["#4575b4", "#91bfdb", "#e0f3f8", "#fee090", "#fc8d59", "#d73027"]
FACIES_EDGE_COLOR = "#404040"  # outlines the near-white "Lower North Sea" patch in legends

# Categorical colors for series and data splits, in fixed order
# (checked for color-vision deficiency with the dataviz palette validator).
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
NEUTRAL_COLOR = "#bdbdbd"
CORRECT_COLOR = "#d9d9d9"
ERROR_COLOR = "#000000"

# Seed plots: one dot per seed, a vertical tick at the mean
SEED_DOT_SIZE = 14  # marker area, points^2
SEED_DOT_ALPHA = 0.7
MEAN_TICK_SIZE = 120  # marker area, points^2
MEAN_TICK_WIDTH = 1.5  # points
SCORE_AXIS_MARGIN = 0.02  # padding of a zoomed score axis, in score units
SCORE_AXIS_RELATIVE_MARGIN = 0.05  # same padding as a fraction of the score range, if larger

SEISMIC_COLORMAP = "gray"
CONFUSION_COLORMAP = "viridis"
ATTRIBUTE_COLORMAP = "viridis"  # unsigned attributes; signed ones use the seismic gray scale
CORRELATION_COLORMAP = "RdBu_r"  # diverging, centred at zero

# Figure labels of the pixel features (attributes computed in utils/attributes.py)
ATTRIBUTE_LABELS = {
    "amplitude": "Amplitude",
    "envelope": "Envelope",
    "cos_phase": "Cosine of phase",
    "inst_frequency": "Inst. frequency (cycles/sample)",
    "rms": "RMS amplitude",
    "glcm_contrast": "GLCM contrast",
    "glcm_homogeneity": "GLCM homogeneity",
    "glcm_energy": "GLCM energy",
    "depth": "Depth (samples)",
}
SIGNED_ATTRIBUTES = ["amplitude", "cos_phase"]
# Units used on colorbars and value axes (amplitudes are in arbitrary units)
ATTRIBUTE_UNITS = {
    "amplitude": "Amplitude (a.u.)",
    "envelope": "Amplitude (a.u.)",
    "cos_phase": "Dimensionless",
    "inst_frequency": "Cycles per sample",
    "rms": "Amplitude (a.u.)",
    "glcm_contrast": "Gray levels squared",
    "glcm_homogeneity": "Dimensionless",
    "glcm_energy": "Dimensionless",
    "depth": "Samples",
}
DARK_TEXT_THRESHOLD = 0.5  # viridis cells above this value get black text


def apply_style() -> None:
    """Set the matplotlib style used by every figure of the project."""
    plt.rcParams.update({
        "font.size": SMALL_FONT_SIZE,
        "axes.titlesize": LABEL_FONT_SIZE,
        "axes.labelsize": LABEL_FONT_SIZE,
        "xtick.labelsize": SMALL_FONT_SIZE,
        "ytick.labelsize": SMALL_FONT_SIZE,
        "legend.fontsize": SMALL_FONT_SIZE,
        "legend.frameon": False,
        "lines.linewidth": 1.0,
        "axes.linewidth": LINE_WIDTH,
        "xtick.major.width": LINE_WIDTH,
        "ytick.major.width": LINE_WIDTH,
        "patch.linewidth": LINE_WIDTH,
        "figure.dpi": SCREEN_DPI,
        "savefig.dpi": SAVE_DPI,
        # embed TrueType fonts so the text stays editable in the PDF
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def facies_colormap() -> tuple[ListedColormap, BoundaryNorm]:
    """Colormap and norm that map each facies label to its fixed color.

    Returns
    -------
    tuple[ListedColormap, BoundaryNorm]
        Use as ``imshow(labels, cmap=cmap, norm=norm)``.
    """
    colormap = ListedColormap(FACIES_COLORS)
    boundaries = np.arange(len(FACIES_COLORS) + 1) - 0.5
    norm = BoundaryNorm(boundaries, colormap.N)
    return colormap, norm


def facies_legend_handles() -> list[Patch]:
    """Legend patches for the six facies.

    Returns
    -------
    list[Patch]
        One patch per facies, in label order.
    """
    handles = []
    for class_id in range(len(FACIES_NAMES)):
        handles.append(Patch(facecolor=FACIES_COLORS[class_id], edgecolor=FACIES_EDGE_COLOR,
                             linewidth=LINE_WIDTH, label=FACIES_NAMES[class_id]))
    return handles


def add_panel_label(ax: plt.Axes, letter: str) -> None:
    """Write the panel letter, e.g. "(a)", above the top-left corner of an axes.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    letter : str
        Panel letter without parentheses.
    """
    ax.text(-0.01, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=PANEL_LETTER_SIZE, fontweight="bold")


def section_extent(first_trace_number: int, n_traces: int, n_depth: int) -> list[float]:
    """Image extent so that pixel centres sit on survey numbers and depth samples.

    Parameters
    ----------
    first_trace_number : int
        Survey number (inline or crossline) of the first trace.
    n_traces : int
        Number of traces in the section.
    n_depth : int
        Number of depth samples.

    Returns
    -------
    list[float]
        [left, right, bottom, top] for ``imshow``; depth grows downward.
    """
    return [first_trace_number - 0.5, first_trace_number + n_traces - 0.5, n_depth - 0.5, -0.5]


def plot_seismic(ax: plt.Axes, section: np.ndarray, vmax: float, extent: list[float]):
    """Show a seismic section in gray with a symmetric amplitude scale.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    section : np.ndarray
        Amplitudes, shape (depth, width).
    vmax : float
        Clip value; the color scale is [-vmax, vmax].
    extent : list[float]
        Image extent from ``section_extent``.

    Returns
    -------
    matplotlib.image.AxesImage
        The image, for a colorbar.
    """
    return ax.imshow(section, cmap=SEISMIC_COLORMAP, vmin=-vmax, vmax=vmax, extent=extent,
                     aspect="auto", interpolation="nearest", rasterized=True)


def plot_facies(ax: plt.Axes, label_section: np.ndarray, extent: list[float]):
    """Show a facies section with the fixed class colors.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    label_section : np.ndarray
        Labels 0..5, shape (depth, width).
    extent : list[float]
        Image extent from ``section_extent``.

    Returns
    -------
    matplotlib.image.AxesImage
        The image.
    """
    colormap, norm = facies_colormap()
    return ax.imshow(label_section, cmap=colormap, norm=norm, extent=extent,
                     aspect="auto", interpolation="nearest", rasterized=True)


def plot_sections_with_labels(inline_seismic: np.ndarray, inline_labels: np.ndarray,
                              crossline_seismic: np.ndarray, crossline_labels: np.ndarray,
                              inline_number: int, crossline_number: int,
                              first_crossline: int, first_inline: int, vmax: float) -> Figure:
    """Two-by-two figure: an inline and a crossline, each as amplitude and as facies.

    Parameters
    ----------
    inline_seismic, inline_labels : np.ndarray
        Inline section and labels, shape (depth, n_crosslines).
    crossline_seismic, crossline_labels : np.ndarray
        Crossline section and labels, shape (depth, n_inlines).
    inline_number, crossline_number : int
        Survey numbers of the two sections (marked where they intersect).
    first_crossline, first_inline : int
        Survey numbers of the first trace of the inline and of the crossline.
    vmax : float
        Amplitude clip value.

    Returns
    -------
    Figure
        Figure of width ``DOUBLE_COLUMN_WIDTH``.
    """
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 4.8), layout="constrained")
    # rows: inline, crossline, then a thin row for the colorbar and the facies legend
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.08])
    top_left = fig.add_subplot(grid[0, 0])
    axes = np.empty((2, 2), dtype=object)
    axes[0, 0] = top_left
    axes[0, 1] = fig.add_subplot(grid[0, 1], sharey=top_left)
    axes[1, 0] = fig.add_subplot(grid[1, 0], sharey=top_left)
    axes[1, 1] = fig.add_subplot(grid[1, 1], sharey=top_left)
    colorbar_ax = fig.add_subplot(grid[2, 0])
    legend_ax = fig.add_subplot(grid[2, 1])
    legend_ax.axis("off")
    n_depth = inline_seismic.shape[0]
    inline_extent = section_extent(first_crossline, inline_seismic.shape[1], n_depth)
    crossline_extent = section_extent(first_inline, crossline_seismic.shape[1], n_depth)

    image = plot_seismic(axes[0, 0], inline_seismic, vmax, inline_extent)
    plot_facies(axes[0, 1], inline_labels, inline_extent)
    plot_seismic(axes[1, 0], crossline_seismic, vmax, crossline_extent)
    plot_facies(axes[1, 1], crossline_labels, crossline_extent)

    axes[0, 0].set_title(f"Inline {inline_number}, amplitude")
    axes[0, 1].set_title(f"Inline {inline_number}, facies")
    axes[1, 0].set_title(f"Crossline {crossline_number}, amplitude")
    axes[1, 1].set_title(f"Crossline {crossline_number}, facies")
    for column in range(2):
        axes[0, column].set_xlabel("Crossline")
        axes[1, column].set_xlabel("Inline")
        # dashed line: where the inline and the crossline intersect
        axes[0, column].axvline(crossline_number, color="black", linestyle="--", linewidth=LINE_WIDTH)
        axes[1, column].axvline(inline_number, color="black", linestyle="--", linewidth=LINE_WIDTH)
    for row in range(2):
        axes[row, 0].set_ylabel("Depth (samples)")
        axes[row, 1].tick_params(labelleft=False)

    letters = ["a", "b", "c", "d"]
    for position in range(4):
        add_panel_label(axes.flat[position], letters[position])

    # amplitude colorbar under the amplitude column, facies legend under the facies column
    fig.colorbar(image, cax=colorbar_ax, orientation="horizontal", label="Amplitude")
    legend_ax.legend(handles=facies_legend_handles(), loc="center", ncols=3)
    return fig


def plot_split_map(regions: list[dict]) -> Figure:
    """Map view (crossline x inline) of the training, validation and test regions.

    Parameters
    ----------
    regions : list[dict]
        Each dict has "name", "inlines" [first, last], "crosslines" [first, last],
        "color" and "show_label" (write the name inside the rectangle).

    Returns
    -------
    Figure
        Single-column figure.
    """
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.9), layout="constrained")
    handles = []
    for region in regions:
        first_inline, last_inline = region["inlines"]
        first_crossline, last_crossline = region["crosslines"]
        rectangle = Rectangle((first_crossline - 0.5, first_inline - 0.5),
                              last_crossline - first_crossline + 1, last_inline - first_inline + 1,
                              facecolor=region["color"], edgecolor="white", linewidth=LINE_WIDTH)
        ax.add_patch(rectangle)
        handles.append(Patch(facecolor=region["color"], label=region["name"]))
        if region["show_label"]:
            ax.text((first_crossline + last_crossline) / 2, (first_inline + last_inline) / 2,
                    region["name"], ha="center", va="center", fontsize=SMALL_FONT_SIZE, color="black")

    all_inlines = []
    all_crosslines = []
    for region in regions:
        all_inlines.extend(region["inlines"])
        all_crosslines.extend(region["crosslines"])
    ax.set_xlim(min(all_crosslines) - 0.5, max(all_crosslines) + 0.5)
    ax.set_ylim(min(all_inlines) - 0.5, max(all_inlines) + 0.5)
    ax.set_xlabel("Crossline")
    ax.set_ylabel("Inline")
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return fig


def plot_split_index_map(regions: list[dict], survey_first_inline: int,
                         survey_first_crossline: int) -> Figure:
    """Map of the data splits with array indices on the axes.

    Bottom and left axes show the index in the whole survey (0 = first line);
    top and right axes show the survey line numbers.

    Parameters
    ----------
    regions : list[dict]
        Each dict has "inlines" and "crosslines" [first, last] as whole-survey
        indices (inclusive), "color", "text" (written on the map), "text_xy"
        (text position, whole-survey indices) and "arrow" (True draws an arrow
        from the text to the region, for regions too thin to hold text).
    survey_first_inline, survey_first_crossline : int
        Survey numbers of whole-survey index 0.

    Returns
    -------
    Figure
        Double-column figure.
    """
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_WIDTH, 4.6), layout="constrained")
    all_inlines = []
    all_crosslines = []
    for region in regions:
        first_inline, last_inline = region["inlines"]
        first_crossline, last_crossline = region["crosslines"]
        all_inlines.extend(region["inlines"])
        all_crosslines.extend(region["crosslines"])
        # +-0.5 so each line index covers one full cell
        rectangle = Rectangle((first_crossline - 0.5, first_inline - 0.5),
                              last_crossline - first_crossline + 1, last_inline - first_inline + 1,
                              facecolor=region["color"], edgecolor="white", linewidth=LINE_WIDTH)
        ax.add_patch(rectangle)
        if region["arrow"]:
            region_center_inline = (first_inline + last_inline) / 2
            ax.annotate(region["text"], xy=(region["text_xy"][0], region_center_inline),
                        xytext=region["text_xy"], ha="center", va="center",
                        fontsize=SMALL_FONT_SIZE, arrowprops={"arrowstyle": "->", "linewidth": LINE_WIDTH})
        else:
            ax.text(region["text_xy"][0], region["text_xy"][1], region["text"],
                    ha="center", va="center", fontsize=SMALL_FONT_SIZE)

    ax.set_xlim(min(all_crosslines) - 0.5, max(all_crosslines) + 0.5)
    ax.set_ylim(min(all_inlines) - 0.5, max(all_inlines) + 0.5)
    ax.set_xlabel("Crossline index (whole survey)")
    ax.set_ylabel("Inline index (whole survey)")
    ax.xaxis.set_major_locator(MaxNLocator(10, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(7, integer=True))

    # survey line numbers are the indices shifted by the number of the first line
    top_ax = ax.twiny()
    top_ax.set_xlim(ax.get_xlim()[0] + survey_first_crossline, ax.get_xlim()[1] + survey_first_crossline)
    top_ax.xaxis.set_major_locator(MaxNLocator(10, integer=True))
    top_ax.set_xlabel("Crossline number")
    right_ax = ax.twinx()
    right_ax.set_ylim(ax.get_ylim()[0] + survey_first_inline, ax.get_ylim()[1] + survey_first_inline)
    right_ax.yaxis.set_major_locator(MaxNLocator(7, integer=True))
    right_ax.set_ylabel("Inline number")
    return fig


def plot_class_distribution(fractions: dict) -> Figure:
    """Grouped bars: percentage of pixels of each facies in each volume.

    Parameters
    ----------
    fractions : dict
        Volume name -> class fractions, shape (n_classes,).

    Returns
    -------
    Figure
        Single-column figure.
    """
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.8), layout="constrained")
    volume_names = list(fractions.keys())
    n_volumes = len(volume_names)
    bar_width = 0.8 / n_volumes
    class_positions = np.arange(len(FACIES_NAMES))
    for volume_index in range(n_volumes):
        name = volume_names[volume_index]
        offsets = class_positions + (volume_index - (n_volumes - 1) / 2) * bar_width
        ax.bar(offsets, 100 * np.asarray(fractions[name]), width=bar_width * 0.9,
               color=SERIES_COLORS[volume_index], label=name)
    ax.set_xticks(class_positions)
    ax.set_xticklabels(FACIES_NAMES, rotation=30, ha="right")
    ax.set_xlabel("Facies")
    ax.set_ylabel("Pixels (%)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right")
    return fig


def plot_class_fraction_by_depth(fractions_by_volume: dict) -> Figure:
    """Stacked fraction of each facies at every depth sample, one panel per volume.

    Parameters
    ----------
    fractions_by_volume : dict
        Volume name -> fractions, shape (depth, n_classes).

    Returns
    -------
    Figure
        Double-column figure.
    """
    volume_names = list(fractions_by_volume.keys())
    fig, axes = plt.subplots(1, len(volume_names), figsize=(DOUBLE_COLUMN_WIDTH, 3.0),
                             sharey=True, layout="constrained")
    letters = ["a", "b", "c", "d"]
    for panel_index in range(len(volume_names)):
        ax = axes[panel_index]
        fractions = fractions_by_volume[volume_names[panel_index]]
        depth = np.arange(fractions.shape[0])
        left_edge = np.zeros(fractions.shape[0])
        for class_id in range(fractions.shape[1]):
            right_edge = left_edge + fractions[:, class_id]
            ax.fill_betweenx(depth, left_edge, right_edge, color=FACIES_COLORS[class_id],
                             linewidth=0, rasterized=True)
            left_edge = right_edge
        ax.set_xlim(0, 1)
        ax.set_ylim(fractions.shape[0] - 0.5, -0.5)
        ax.set_title(volume_names[panel_index])
        ax.set_xlabel("Fraction of traces")
        add_panel_label(ax, letters[panel_index])
    axes[0].set_ylabel("Depth (samples)")
    fig.legend(handles=facies_legend_handles(), loc="outside lower center", ncols=3)
    return fig


def plot_training_curves(history: list[dict], best_epoch: int, directions: list[str]) -> Figure:
    """Loss and validation mIoU per epoch.

    Parameters
    ----------
    history : list[dict]
        One dict per epoch with "epoch", "train_loss", "val_loss", "val_miou"
        and "val_miou_<direction>".
    best_epoch : int
        Epoch of the saved weights (dotted vertical line).
    directions : list[str]
        Directions evaluated, e.g. ["inline", "crossline"].

    Returns
    -------
    Figure
        Double-column figure.
    """
    epochs = []
    train_loss = []
    val_loss = []
    for record in history:
        epochs.append(record["epoch"])
        train_loss.append(record["train_loss"])
        val_loss.append(record["val_loss"])

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 2.5), layout="constrained")
    axes[0].plot(epochs, train_loss, color=SERIES_COLORS[0], marker="o", markersize=2.5, label="Training")
    axes[0].plot(epochs, val_loss, color=SERIES_COLORS[1], marker="o", markersize=2.5, label="Validation")
    axes[0].set_ylabel("Cross-entropy loss")

    series_keys = ["val_miou"]
    series_names = ["Validation, both directions"]
    for direction in directions:
        series_keys.append(f"val_miou_{direction}")
        series_names.append(f"Validation, {direction}s")
    for series_index in range(len(series_keys)):
        values = []
        for record in history:
            values.append(record[series_keys[series_index]])
        axes[1].plot(epochs, values, color=SERIES_COLORS[series_index], marker="o",
                     markersize=2.5, label=series_names[series_index])
    axes[1].set_ylabel("mIoU")

    letters = ["a", "b"]
    for panel_index in range(2):
        ax = axes[panel_index]
        ax.axvline(best_epoch, color=NEUTRAL_COLOR, linestyle=":", linewidth=LINE_WIDTH)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        add_panel_label(ax, letters[panel_index])
    return fig


def plot_training_loss(histories: dict) -> Figure:
    """Training loss per epoch of one or more runs (no validation).

    Parameters
    ----------
    histories : dict
        Curve label -> history (list of dicts with "epoch" and "train_loss"); at most four.

    Returns
    -------
    Figure
        Single-column figure.
    """
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.4), layout="constrained")
    labels = list(histories.keys())
    for curve_index in range(len(labels)):
        epochs = []
        losses = []
        for record in histories[labels[curve_index]]:
            epochs.append(record["epoch"])
            losses.append(record["train_loss"])
        ax.plot(epochs, losses, color=SERIES_COLORS[curve_index], marker="o", markersize=2.5,
                label=labels[curve_index])
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training cross-entropy loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    return fig


def plot_confusion_matrices(matrices: dict) -> Figure:
    """Row-normalized confusion matrices side by side, with one shared color scale.

    Parameters
    ----------
    matrices : dict
        Panel title -> confusion matrix (rows = true class), shape (n_classes, n_classes).

    Returns
    -------
    Figure
        Double-column figure.
    """
    titles = list(matrices.keys())
    fig, axes = plt.subplots(1, len(titles), figsize=(DOUBLE_COLUMN_WIDTH, 3.6), sharey=True,
                             layout="constrained")
    letters = ["a", "b", "c", "d"]
    for panel_index in range(len(titles)):
        ax = axes[panel_index]
        matrix = matrices[titles[panel_index]].astype(float)
        row_sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
        image = ax.imshow(normalized, cmap=CONFUSION_COLORMAP, vmin=0, vmax=1, rasterized=True)
        for true_class in range(normalized.shape[0]):
            for predicted_class in range(normalized.shape[1]):
                value = normalized[true_class, predicted_class]
                text_color = "black" if value > DARK_TEXT_THRESHOLD else "white"
                ax.text(predicted_class, true_class, f"{value:.2f}", ha="center", va="center",
                        fontsize=SMALL_FONT_SIZE, color=text_color)
        ax.set_xticks(np.arange(len(FACIES_NAMES)))
        ax.set_xticklabels(FACIES_NAMES, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(FACIES_NAMES)))
        ax.set_yticklabels(FACIES_NAMES)
        ax.set_xlabel("Predicted facies")
        ax.set_title(titles[panel_index])
        add_panel_label(ax, letters[panel_index])
    axes[0].set_ylabel("True facies")
    fig.colorbar(image, ax=axes, location="right", label="Fraction of true class", shrink=0.8)
    return fig


def plot_prediction_panels(rows: list[dict], vmax: float) -> Figure:
    """For each section: amplitude, true facies, predicted facies and error map.

    Parameters
    ----------
    rows : list[dict]
        Each dict has "seismic", "labels", "prediction" (all (depth, width)),
        "extent", "name" (e.g. "Inline 680") and "xlabel" ("Crossline" or "Inline").
    vmax : float
        Amplitude clip value.

    Returns
    -------
    Figure
        Double-column figure with four panels per row.
    """
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 4, figsize=(DOUBLE_COLUMN_WIDTH, 1.9 * n_rows + 0.9),
                             sharey=True, layout="constrained", squeeze=False)
    error_colormap = ListedColormap([CORRECT_COLOR, ERROR_COLOR])
    letters = "abcdefghijklmnop"
    for row_index in range(n_rows):
        row = rows[row_index]
        image = plot_seismic(axes[row_index, 0], row["seismic"], vmax, row["extent"])
        plot_facies(axes[row_index, 1], row["labels"], row["extent"])
        plot_facies(axes[row_index, 2], row["prediction"], row["extent"])
        is_wrong = (row["prediction"] != row["labels"]).astype(int)
        axes[row_index, 3].imshow(is_wrong, cmap=error_colormap, vmin=0, vmax=1, extent=row["extent"],
                                  aspect="auto", interpolation="nearest", rasterized=True)
        column_titles = ["Amplitude", "True facies", "Predicted facies", "Errors"]
        for column in range(4):
            ax = axes[row_index, column]
            ax.set_title(column_titles[column])
            ax.set_xlabel(row["xlabel"])
            add_panel_label(ax, letters[4 * row_index + column])
        # the section name goes on the row's y label, keeping the panel titles short
        axes[row_index, 0].set_ylabel(f"{row['name']}\nDepth (samples)")
    fig.colorbar(image, ax=axes[:, 0], location="bottom", label="Normalized amplitude", shrink=0.9)

    handles = facies_legend_handles()
    handles.append(Patch(facecolor=CORRECT_COLOR, edgecolor=FACIES_EDGE_COLOR, label="Correct"))
    handles.append(Patch(facecolor=ERROR_COLOR, edgecolor=FACIES_EDGE_COLOR, label="Wrong"))
    fig.legend(handles=handles, loc="outside lower right", ncols=4)
    return fig


def plot_augmentation_example(original: np.ndarray, augmented: np.ndarray,
                              extent: list[float], vmax: float, xlabel: str,
                              augmented_title: str = "Augmented (flip and noise)") -> Figure:
    """Show a section before and after augmentation with the same amplitude scale.

    Parameters
    ----------
    original, augmented : np.ndarray
        Normalized sections, shape (depth, width).
    extent : list[float]
        Image extent from ``section_extent``.
    vmax : float
        Amplitude clip value.
    xlabel : str
        Horizontal axis label ("Crossline" or "Inline").
    augmented_title : str
        Title of the augmented panel.

    Returns
    -------
    Figure
        Double-column figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 2.4), sharey=True,
                             layout="constrained")
    image = plot_seismic(axes[0], original, vmax, extent)
    plot_seismic(axes[1], augmented, vmax, extent)
    axes[0].set_title("Original")
    axes[1].set_title(augmented_title)
    axes[0].set_ylabel("Depth (samples)")
    letters = ["a", "b"]
    for panel_index in range(2):
        axes[panel_index].set_xlabel(xlabel)
        add_panel_label(axes[panel_index], letters[panel_index])
    fig.colorbar(image, ax=axes, location="right", label="Normalized amplitude", shrink=0.9)
    return fig


def save_figure(fig: Figure, path: Path) -> None:
    """Save a figure as PDF at its final size; refuse to overwrite.

    Parameters
    ----------
    fig : Figure
        Figure to save.
    path : Path
        Destination .pdf file.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; figures are never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # no bbox_inches="tight": it would change the figure size chosen for the article
    fig.savefig(path, dpi=SAVE_DPI)
    print(f"Saved {path}")


def plot_attribute_panels(sections: dict, extent: list[float], xlabel: str) -> Figure:
    """One panel per attribute of the same section, each with its own color scale.

    Signed attributes use a symmetric gray scale; unsigned ones a sequential colormap
    clipped to the 1st-99th percentiles.

    Parameters
    ----------
    sections : dict
        Attribute name (key of ``ATTRIBUTE_LABELS``) -> section, shape (depth, width).
        At most eight attributes.
    extent : list[float]
        Image extent from ``section_extent``.
    xlabel : str
        Horizontal axis label ("Crossline" or "Inline").

    Returns
    -------
    Figure
        Double-column figure with two rows of four panels.
    """
    names = list(sections.keys())
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE_COLUMN_WIDTH, 4.6), sharey=True,
                             layout="constrained")
    letters = "abcdefgh"
    for panel_index in range(len(names)):
        ax = axes.flat[panel_index]
        name = names[panel_index]
        section = sections[name]
        if name in SIGNED_ATTRIBUTES:
            vmax = float(np.percentile(np.abs(section), 99))
            image = plot_seismic(ax, section, vmax, extent)
        else:
            vmin, vmax = np.percentile(section, [1, 99])
            image = ax.imshow(section, cmap=ATTRIBUTE_COLORMAP, vmin=vmin, vmax=vmax, extent=extent,
                              aspect="auto", interpolation="nearest", rasterized=True)
        ax.set_title(ATTRIBUTE_SHORT_LABELS[name])
        ax.set_xlabel(xlabel)
        add_panel_label(ax, letters[panel_index])
        colorbar = fig.colorbar(image, ax=ax, location="bottom", shrink=0.9, aspect=25,
                                label=ATTRIBUTE_UNITS[name])
        colorbar.ax.tick_params(labelsize=SMALL_FONT_SIZE)
    for row in range(2):
        axes[row, 0].set_ylabel("Depth (samples)")
    for panel_index in range(len(names), 8):
        axes.flat[panel_index].axis("off")
    return fig


# Short tick labels for matrices and bar charts (full names in ATTRIBUTE_LABELS)
ATTRIBUTE_SHORT_LABELS = {
    "amplitude": "Amplitude",
    "envelope": "Envelope",
    "cos_phase": "Cos. phase",
    "inst_frequency": "Inst. frequency",
    "rms": "RMS",
    "glcm_contrast": "GLCM contrast",
    "glcm_homogeneity": "GLCM homogeneity",
    "glcm_energy": "GLCM energy",
    "depth": "Depth",
}
# Cluster colors: categorical and distinct from the facies palette, so a cluster is
# never mistaken for a facies (checked with the dataviz palette validator)
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]


def plot_attribute_boxplots(features: np.ndarray, labels: np.ndarray, names: list[str]) -> Figure:
    """Box plots of each attribute per facies (outliers hidden).

    Parameters
    ----------
    features : np.ndarray
        Pixel features, shape (n_pixels, n_features).
    labels : np.ndarray
        Facies of each pixel, shape (n_pixels,).
    names : list[str]
        Feature names (keys of ``ATTRIBUTE_LABELS``), at most eight.

    Returns
    -------
    Figure
        Double-column figure with two rows of four panels.
    """
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE_COLUMN_WIDTH, 4.0), layout="constrained")
    letters = "abcdefgh"
    for feature_index in range(len(names)):
        ax = axes.flat[feature_index]
        groups = []
        for class_id in range(len(FACIES_NAMES)):
            groups.append(features[labels == class_id, feature_index])
        boxes = ax.boxplot(groups, showfliers=False, patch_artist=True, widths=0.7,
                           medianprops={"color": "black", "linewidth": LINE_WIDTH})
        for class_id in range(len(FACIES_NAMES)):
            boxes["boxes"][class_id].set_facecolor(FACIES_COLORS[class_id])
            boxes["boxes"][class_id].set_edgecolor(FACIES_EDGE_COLOR)
        ax.set_xticks([])
        ax.set_title(ATTRIBUTE_SHORT_LABELS[names[feature_index]])
        ax.set_ylabel(ATTRIBUTE_UNITS[names[feature_index]])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        add_panel_label(ax, letters[feature_index])
    for feature_index in range(len(names), 8):
        axes.flat[feature_index].axis("off")
    fig.legend(handles=facies_legend_handles(), loc="outside lower center", ncols=6)
    return fig


def plot_correlation_matrix(matrix: np.ndarray, names: list[str]) -> Figure:
    """Pearson correlation matrix of the pixel features.

    Parameters
    ----------
    matrix : np.ndarray
        Correlation coefficients, shape (n_features, n_features).
    names : list[str]
        Feature names (keys of ``ATTRIBUTE_SHORT_LABELS``).

    Returns
    -------
    Figure
        Single-column figure.
    """
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 3.4), layout="constrained")
    image = ax.imshow(matrix, cmap=CORRELATION_COLORMAP, vmin=-1, vmax=1, rasterized=True)
    tick_labels = []
    for name in names:
        tick_labels.append(ATTRIBUTE_SHORT_LABELS[name])
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(tick_labels, rotation=60, ha="right")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(tick_labels)
    fig.colorbar(image, ax=ax, label="Pearson correlation", shrink=0.8)
    return fig


def plot_pca_summary(explained_ratio: np.ndarray, scores: np.ndarray, labels: np.ndarray) -> Figure:
    """Explained variance of the principal components and the PC1-PC2 scatter by facies.

    Parameters
    ----------
    explained_ratio : np.ndarray
        Explained variance ratio of each component, shape (n_components,).
    scores : np.ndarray
        First two principal components of a pixel subsample, shape (n_points, 2).
    labels : np.ndarray
        Facies of those pixels, shape (n_points,).

    Returns
    -------
    Figure
        Double-column figure with two panels.
    """
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 2.9), layout="constrained")
    components = np.arange(1, len(explained_ratio) + 1)
    axes[0].bar(components, 100 * explained_ratio, color=SERIES_COLORS[0], label="Per component")
    axes[0].plot(components, 100 * np.cumsum(explained_ratio), color=SERIES_COLORS[1], marker="o",
                 markersize=3, label="Cumulative")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance (%)")
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend()
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    for class_id in range(len(FACIES_NAMES)):
        selected = labels == class_id
        axes[1].scatter(scores[selected, 0], scores[selected, 1], s=1, color=FACIES_COLORS[class_id],
                        linewidths=0, rasterized=True)
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(handles=facies_legend_handles(), loc="upper left", bbox_to_anchor=(1.02, 1.0))
    add_panel_label(axes[0], "a")
    add_panel_label(axes[1], "b")
    return fig


def plot_kmeans_selection(k_values: list[int], inertias: list[float], silhouettes: list[float],
                          ari_values: list[float], nmi_values: list[float]) -> Figure:
    """Inertia, silhouette and agreement with the facies (ARI, NMI) against K.

    Parameters
    ----------
    k_values : list[int]
        Numbers of clusters tried.
    inertias, silhouettes, ari_values, nmi_values : list[float]
        One value per K.

    Returns
    -------
    Figure
        Double-column figure with three panels.
    """
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 2.4), layout="constrained")
    axes[0].plot(k_values, inertias, color=SERIES_COLORS[0], marker="o", markersize=3)
    axes[0].set_ylabel("Inertia")
    axes[1].plot(k_values, silhouettes, color=SERIES_COLORS[0], marker="o", markersize=3)
    axes[1].set_ylabel("Silhouette")
    axes[2].plot(k_values, ari_values, color=SERIES_COLORS[0], marker="o", markersize=3, label="ARI")
    axes[2].plot(k_values, nmi_values, color=SERIES_COLORS[1], marker="o", markersize=3, label="NMI")
    axes[2].set_ylabel("Agreement with facies")
    axes[2].legend()
    letters = ["a", "b", "c"]
    for panel_index in range(3):
        ax = axes[panel_index]
        ax.set_xlabel("Number of clusters K")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        add_panel_label(ax, letters[panel_index])
    return fig


def plot_cluster_section(seismic_section: np.ndarray, label_section: np.ndarray,
                         cluster_section: np.ndarray, extent: list[float], vmax: float,
                         xlabel: str) -> Figure:
    """Amplitude, facies labels and K-means clusters of the same section.

    Parameters
    ----------
    seismic_section, label_section, cluster_section : np.ndarray
        Shape (depth, width); clusters are 0 .. K-1 with K <= len(CLUSTER_COLORS).
    extent : list[float]
        Image extent from ``section_extent``.
    vmax : float
        Amplitude clip value.
    xlabel : str
        Horizontal axis label.

    Returns
    -------
    Figure
        Double-column figure with three panels.
    """
    n_clusters = int(cluster_section.max()) + 1
    cluster_colormap = ListedColormap(CLUSTER_COLORS[:n_clusters])
    cluster_norm = BoundaryNorm(np.arange(n_clusters + 1) - 0.5, n_clusters)

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 3.2), sharey=True,
                             layout="constrained")
    plot_seismic(axes[0], seismic_section, vmax, extent)
    plot_facies(axes[1], label_section, extent)
    axes[2].imshow(cluster_section, cmap=cluster_colormap, norm=cluster_norm, extent=extent,
                   aspect="auto", interpolation="nearest", rasterized=True)
    titles = ["Amplitude", "Facies", f"K-means clusters (K = {n_clusters})"]
    letters = ["a", "b", "c"]
    for panel_index in range(3):
        axes[panel_index].set_title(titles[panel_index])
        axes[panel_index].set_xlabel(xlabel)
        add_panel_label(axes[panel_index], letters[panel_index])
    axes[0].set_ylabel("Depth (samples)")

    # two separate legends (facies left, clusters right), so the two sets of colors
    # are never read as one
    fig.legend(handles=facies_legend_handles(), loc="outside lower left", ncols=3, title="Facies")
    cluster_handles = []
    for cluster_id in range(n_clusters):
        cluster_handles.append(Patch(facecolor=CLUSTER_COLORS[cluster_id], label=f"Cluster {cluster_id}"))
    fig.legend(handles=cluster_handles, loc="outside lower right", ncols=3, title="K-means")
    return fig


def plot_baseline_scores(scores: dict, metric_names: list[str], xlabel: str = "Score") -> Figure:
    """Horizontal grouped bars of a few metrics (or data sets) for each model.

    Parameters
    ----------
    scores : dict
        Model name -> {metric or data set name: value in [0, 1]}.
    metric_names : list[str]
        Bars to show per model (at most four), e.g. ["mIoU", "F1 macro"] or
        ["Validation", "Test 1", "Test 2"].
    xlabel : str
        Label of the value axis.

    Returns
    -------
    Figure
        Double-column figure.
    """
    model_names = list(scores.keys())
    n_models = len(model_names)
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_WIDTH, 0.45 * n_models + 0.9), layout="constrained")
    bar_height = 0.8 / len(metric_names)
    positions = np.arange(n_models)
    for metric_index in range(len(metric_names)):
        metric = metric_names[metric_index]
        values = []
        for model in model_names:
            values.append(scores[model][metric])
        offsets = positions + (metric_index - (len(metric_names) - 1) / 2) * bar_height
        bars = ax.barh(offsets, values, height=bar_height * 0.9, color=SERIES_COLORS[metric_index],
                       label=metric)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=SMALL_FONT_SIZE)
    ax.set_yticks(positions)
    ax.set_yticklabels(model_names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right")
    return fig


def plot_seed_scores(seed_scores: dict, set_names: list[str], xlabel: str = "Score",
                     reference_value: float | None = None) -> Figure:
    """Score of every seed (dots) and their mean (vertical tick) for each model and data set.

    The score axis is zoomed on the data, because differences between seeds are small;
    it does not start at zero.

    Parameters
    ----------
    seed_scores : dict
        Model name -> {data set name: list of scores, one per seed}. A data set missing
        for a model is left blank.
    set_names : list[str]
        Data sets shown per model (at most four), e.g. ["Validation", "Test 1", "Test 2"].
    xlabel : str
        Label of the score axis.
    reference_value : float or None
        If given, a dashed vertical line at this score (e.g. 1 for a ratio to the truth).

    Returns
    -------
    Figure
        Double-column figure.
    """
    model_names = list(seed_scores.keys())
    n_models = len(model_names)
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_WIDTH, 0.45 * n_models + 0.9), layout="constrained")
    row_spacing = 0.8 / len(set_names)
    all_values = []
    for set_index in range(len(set_names)):
        set_name = set_names[set_index]
        color = SERIES_COLORS[set_index]
        for model_index in range(n_models):
            if set_name not in seed_scores[model_names[model_index]]:
                continue
            values = np.asarray(seed_scores[model_names[model_index]][set_name], dtype=float)
            row = model_index + (set_index - (len(set_names) - 1) / 2) * row_spacing
            ax.scatter(values, np.full(len(values), row), s=SEED_DOT_SIZE, color=color, alpha=SEED_DOT_ALPHA,
                       linewidths=0)
            ax.scatter([values.mean()], [row], s=MEAN_TICK_SIZE, marker="|", color=color, linewidths=MEAN_TICK_WIDTH)
            all_values.extend(values.tolist())
        # empty scatter: legend entry of this data set
        ax.scatter([], [], s=SEED_DOT_SIZE, color=color, label=set_name)
    ax.scatter([], [], s=MEAN_TICK_SIZE, marker="|", color=ERROR_COLOR, linewidths=MEAN_TICK_WIDTH,
               label="Mean over seeds")
    ax.set_yticks(np.arange(n_models))
    ax.set_yticklabels(model_names)
    ax.invert_yaxis()
    if reference_value is not None:
        ax.axvline(reference_value, color=NEUTRAL_COLOR, linestyle="--", linewidth=LINE_WIDTH, zorder=0)
        all_values.append(reference_value)
    # margin of at least SCORE_AXIS_MARGIN, wider for scores with a large range (e.g. in samples)
    margin = max(SCORE_AXIS_MARGIN, SCORE_AXIS_RELATIVE_MARGIN * (max(all_values) - min(all_values)))
    ax.set_xlim(min(all_values) - margin, max(all_values) + margin)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linewidth=LINE_WIDTH, color=CORRECT_COLOR)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    return fig


def plot_class_score_heatmaps(tables: dict, model_names: list[str], metric_label: str,
                              vmax: float = 1.0) -> Figure:
    """Per-class scores of several models, one heatmap per data set, shared color scale.

    Parameters
    ----------
    tables : dict
        Panel title (data set) -> scores, shape (n_models, n_classes), values in [0, vmax].
    model_names : list[str]
        Row names, in the order of the table rows.
    metric_label : str
        Name of the score, e.g. "IoU", for the colorbar.
    vmax : float
        Top of the color scale (the bottom is 0).

    Returns
    -------
    Figure
        Double-column figure.
    """
    titles = list(tables.keys())
    n_models = len(model_names)
    fig, axes = plt.subplots(1, len(titles), figsize=(DOUBLE_COLUMN_WIDTH, 0.3 * n_models + 1.9),
                             sharey=True, layout="constrained", squeeze=False)
    axes = axes[0]
    letters = ["a", "b", "c", "d"]
    for panel_index in range(len(titles)):
        ax = axes[panel_index]
        table = np.asarray(tables[titles[panel_index]], dtype=float)
        image = ax.imshow(table, cmap=CONFUSION_COLORMAP, vmin=0, vmax=vmax, aspect="auto", rasterized=True)
        for row in range(table.shape[0]):
            for column in range(table.shape[1]):
                value = table[row, column]
                text_color = "black" if value / vmax > DARK_TEXT_THRESHOLD else "white"
                ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                        fontsize=SMALL_FONT_SIZE, color=text_color)
        ax.set_xticks(np.arange(len(FACIES_NAMES)))
        ax.set_xticklabels(FACIES_NAMES, rotation=45, ha="right")
        ax.set_xlabel("Facies")
        ax.set_title(titles[panel_index])
        add_panel_label(ax, letters[panel_index])
    axes[0].set_yticks(np.arange(n_models))
    axes[0].set_yticklabels(model_names)
    fig.colorbar(image, ax=axes, location="right", label=metric_label, shrink=0.8)
    return fig


def plot_permutation_importance(names: list[str], means: np.ndarray, stds: np.ndarray,
                                metric_label: str) -> Figure:
    """Horizontal bars of permutation importance, largest on top.

    Parameters
    ----------
    names : list[str]
        Feature names (keys of ``ATTRIBUTE_SHORT_LABELS``).
    means, stds : np.ndarray
        Mean and standard deviation of the score drop over repeats.
    metric_label : str
        Name of the score, for the axis label.

    Returns
    -------
    Figure
        Single-column figure.
    """
    order = np.argsort(means)
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.8), layout="constrained")
    tick_labels = []
    for feature_index in order:
        tick_labels.append(ATTRIBUTE_SHORT_LABELS[names[feature_index]])
    ax.barh(np.arange(len(order)), means[order], xerr=stds[order], color=SERIES_COLORS[0],
            error_kw={"elinewidth": LINE_WIDTH, "capsize": 2})
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(tick_labels)
    ax.set_xlabel(f"Drop in {metric_label} when permuted")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return fig


def plot_model_predictions(seismic_section: np.ndarray, label_section: np.ndarray,
                           predictions: dict, extent: list[float], vmax: float,
                           xlabel: str) -> Figure:
    """Amplitude, true facies and up to four model predictions for one section.

    Parameters
    ----------
    seismic_section, label_section : np.ndarray
        Shape (depth, width).
    predictions : dict
        Model name -> predicted facies, shape (depth, width); at most four models.
    extent : list[float]
        Image extent from ``section_extent``.
    vmax : float
        Amplitude clip value.
    xlabel : str
        Horizontal axis label.

    Returns
    -------
    Figure
        Double-column figure, two rows of three panels.
    """
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COLUMN_WIDTH, 4.4), sharey=True,
                             layout="constrained")
    plot_seismic(axes[0, 0], seismic_section, vmax, extent)
    axes[0, 0].set_title("Amplitude")
    plot_facies(axes[0, 1], label_section, extent)
    axes[0, 1].set_title("True facies")
    model_names = list(predictions.keys())
    for model_index in range(len(model_names)):
        ax = axes.flat[2 + model_index]
        plot_facies(ax, predictions[model_names[model_index]], extent)
        ax.set_title(model_names[model_index])
    letters = "abcdef"
    for panel_index in range(6):
        ax = axes.flat[panel_index]
        if panel_index < 2 + len(model_names):
            ax.set_xlabel(xlabel)
            add_panel_label(ax, letters[panel_index])
        else:
            ax.axis("off")
    for row in range(2):
        axes[row, 0].set_ylabel("Depth (samples)")
    fig.legend(handles=facies_legend_handles(), loc="outside lower center", ncols=6)
    return fig


UNCERTAINTY_COLORMAP = "magma"  # unsigned maps: sequential and perceptually uniform


def plot_uncertainty_sections(seismic_section: np.ndarray, label_section: np.ndarray, rows: dict,
                              extent: list[float], vmax: float, entropy_max: float,
                              mutual_information_max: float, xlabel: str) -> Figure:
    """Amplitude and true facies, then prediction, entropy and mutual information per ensemble.

    Parameters
    ----------
    seismic_section, label_section : np.ndarray
        Shape (depth, width).
    rows : dict
        Ensemble name -> {"prediction", "entropy", "mutual_information"}, each (depth, width).
    extent : list[float]
        Image extent from ``section_extent``.
    vmax : float
        Amplitude clip value.
    entropy_max, mutual_information_max : float
        Tops of the shared color scales (nats); both start at 0.
    xlabel : str
        Horizontal axis label.

    Returns
    -------
    Figure
        Double-column figure, one row for the data and one per ensemble, three columns.
    """
    n_rows = 1 + len(rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(DOUBLE_COLUMN_WIDTH, 1.55 * n_rows + 0.6), sharex=True,
                             sharey=True, layout="constrained")
    plot_seismic(axes[0, 0], seismic_section, vmax, extent)
    axes[0, 0].set_title("Amplitude")
    plot_facies(axes[0, 1], label_section, extent)
    axes[0, 1].set_title("True facies")
    axes[0, 2].axis("off")
    axes[0, 2].legend(handles=facies_legend_handles(), loc="center", ncols=1)

    names = list(rows.keys())
    entropy_image = None
    information_image = None
    for row_index in range(len(names)):
        name = names[row_index]
        row_axes = axes[1 + row_index]
        plot_facies(row_axes[0], rows[name]["prediction"], extent)
        entropy_image = row_axes[1].imshow(rows[name]["entropy"], cmap=UNCERTAINTY_COLORMAP, vmin=0,
                                           vmax=entropy_max, extent=extent, aspect="auto",
                                           interpolation="nearest", rasterized=True)
        information_image = row_axes[2].imshow(rows[name]["mutual_information"], cmap=UNCERTAINTY_COLORMAP,
                                               vmin=0, vmax=mutual_information_max, extent=extent,
                                               aspect="auto", interpolation="nearest", rasterized=True)
        # the ensemble name labels the row; the measure names head the first ensemble row
        row_axes[0].set_ylabel(f"{name}\nDepth (samples)")
        if row_index == 0:
            row_axes[0].set_title("Ensemble prediction")
            row_axes[1].set_title("Predictive entropy")
            row_axes[2].set_title("Mutual information")
    fig.colorbar(entropy_image, ax=axes[1:, 1], location="bottom", label="Predictive entropy (nats)", shrink=0.9)
    fig.colorbar(information_image, ax=axes[1:, 2], location="bottom", label="Mutual information (nats)",
                 shrink=0.9)

    letters = "abcdefghijklmnop"
    panel_index = 0
    for ax in axes.flat:
        if not ax.axison:
            continue
        add_panel_label(ax, letters[panel_index])
        panel_index += 1
    axes[0, 0].set_ylabel("Depth (samples)")
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    return fig


def plot_reliability_diagrams(panels: dict, series_styles: dict) -> Figure:
    """Accuracy against confidence, one panel per data set, with the identity line.

    Parameters
    ----------
    panels : dict
        Panel title -> {series label: curve from ``utils.uncertainty.reliability_curve``}.
    series_styles : dict
        Series label -> {"color": str, "linestyle": str}.

    Returns
    -------
    Figure
        Double-column figure, panels side by side.
    """
    titles = list(panels.keys())
    fig, axes = plt.subplots(1, len(titles), figsize=(DOUBLE_COLUMN_WIDTH, 3.0), sharey=True,
                             layout="constrained", squeeze=False)
    axes = axes[0]
    letters = "abcd"
    for panel_index in range(len(titles)):
        ax = axes[panel_index]
        ax.plot([0, 1], [0, 1], color=NEUTRAL_COLOR, linewidth=LINE_WIDTH, label="Perfect calibration")
        series = panels[titles[panel_index]]
        for label in series:
            style = series_styles[label]
            ax.plot(series[label]["confidence"], series[label]["accuracy"], color=style["color"],
                    linestyle=style["linestyle"], marker="o", markersize=2.5, label=label)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Confidence")
        ax.set_title(titles[panel_index])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        add_panel_label(ax, letters[panel_index])
    axes[0].set_ylabel("Accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    return fig


def plot_line_panels(panels: dict, xlabel: str, series_styles: dict, legend_columns: int = 4) -> Figure:
    """Line plots that share the horizontal axis, one panel per measure.

    Parameters
    ----------
    panels : dict
        Panel title -> {"ylabel": str, "series": {series label: (x values, y values)}}.
    xlabel : str
        Horizontal axis label, shared by every panel.
    series_styles : dict
        Series label -> {"color": str, "linestyle": str}.
    legend_columns : int
        Maximum number of legend columns; use 2 for long series labels.

    Returns
    -------
    Figure
        Double-column figure, panels side by side.
    """
    titles = list(panels.keys())
    fig, axes = plt.subplots(1, len(titles), figsize=(DOUBLE_COLUMN_WIDTH, 3.0), layout="constrained",
                             squeeze=False)
    axes = axes[0]
    letters = "abcd"
    for panel_index in range(len(titles)):
        ax = axes[panel_index]
        panel = panels[titles[panel_index]]
        for label in panel["series"]:
            x_values, y_values = panel["series"][label]
            style = series_styles[label]
            ax.plot(x_values, y_values, color=style["color"], linestyle=style["linestyle"], label=label)
        ax.set_ylabel(panel["ylabel"])
        ax.set_title(titles[panel_index])
        ax.set_ylim(bottom=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        add_panel_label(ax, letters[panel_index])
    fig.supxlabel(xlabel, fontsize=LABEL_FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(len(labels), legend_columns))
    return fig


CONTACT_LEVELS = [0.5, 1.5, 2.5, 3.5, 4.5]  # boundaries between consecutive facies classes


def plot_true_contacts(ax: plt.Axes, label_section: np.ndarray, first_trace_number: int, ignore_label: int) -> None:
    """Draw the true facies contacts of a section as thin black lines.

    Parameters
    ----------
    ax : plt.Axes
        Target axes, already holding an image drawn with ``section_extent``.
    label_section : np.ndarray
        True labels, shape (depth, width); pixels equal to ``ignore_label`` are left out.
    first_trace_number : int
        Survey number of the first trace (the image extent uses the same numbering).
    ignore_label : int
        Label of the rows without data (the fill of a shifted section).
    """
    trace_numbers = first_trace_number + np.arange(label_section.shape[1])
    depth_samples = np.arange(label_section.shape[0])
    masked_labels = np.ma.masked_equal(label_section.astype(float), ignore_label)
    ax.contour(trace_numbers, depth_samples, masked_labels, levels=CONTACT_LEVELS, colors=ERROR_COLOR,
               linewidths=LINE_WIDTH)


def plot_shift_examples(sections: dict, label_sections: dict, predictions: dict, first_trace_number: int,
                        vmax: float, ignore_label: int, xlabel: str, column_titles: dict | None = None) -> Figure:
    """Vertical-shift counterfactual on one section: shifted input and each network's prediction.

    The true contacts of the shifted section are drawn on every panel, so a prediction that
    moves with the data stays on the lines and one tied to depth does not.

    Parameters
    ----------
    sections : dict
        Shift in samples -> shifted amplitude section, shape (depth, width); at most four shifts.
    label_sections : dict
        Shift -> shifted true labels, same shape, ``ignore_label`` in the filled rows.
    predictions : dict
        Network name -> {shift: predicted labels, shape (depth, width)}.
    first_trace_number : int
        Survey number of the first trace.
    vmax : float
        Amplitude clip value.
    ignore_label : int
        Label of the filled rows.
    xlabel : str
        Horizontal axis label.
    column_titles : dict or None
        Key of ``sections`` -> title of the input panel; None = titles for vertical shifts.
        Used for other transforms, such as the vertical stretch.

    Returns
    -------
    Figure
        Double-column figure: one column per shift, one row for the input and one per network.
    """
    shifts = list(sections.keys())
    names = list(predictions.keys())
    n_rows = 1 + len(names)
    n_depth, n_traces = sections[shifts[0]].shape
    extent = section_extent(first_trace_number, n_traces, n_depth)
    fig, axes = plt.subplots(n_rows, len(shifts), figsize=(DOUBLE_COLUMN_WIDTH, 1.2 * n_rows + 0.7),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    middle_column = len(shifts) // 2
    for column in range(len(shifts)):
        shift = shifts[column]
        plot_seismic(axes[0, column], sections[shift], vmax, extent)
        if column_titles is not None:
            axes[0, column].set_title(column_titles[shift])
        elif shift != 0:
            axes[0, column].set_title(f"Input, shift {shift:+d} samples")
        else:
            axes[0, column].set_title("Input, no shift")
        for row in range(len(names)):
            plot_facies(axes[1 + row, column], predictions[names[row]][shift], extent)
            if column == middle_column:
                # the network name heads its row
                axes[1 + row, column].set_title(names[row])
        for row in range(n_rows):
            plot_true_contacts(axes[row, column], label_sections[shift], first_trace_number, ignore_label)
        axes[-1, column].set_xlabel(xlabel)
    for row in range(n_rows):
        axes[row, 0].set_ylabel("Depth (samples)")
    letters = "abcdefghijklmnopqrstuvwxyz"
    for panel_index in range(axes.size):
        add_panel_label(axes.flat[panel_index], letters[panel_index])
    fig.legend(handles=facies_legend_handles(), loc="outside lower center", ncols=6)
    return fig



XAI_COLORMAP = "magma"  # unsigned explanation maps (Grad-CAM, attention)
QUERY_MARKER_COLOR = "#1baf7a"  # visible on magma
QUERY_MARKER_SIZE = 40  # points^2


def plot_gradcam_maps(maps: dict, label_section: np.ndarray, first_trace_number: int, xlabel: str) -> Figure:
    """Grad-CAM maps, one row per network and one column per facies class.

    Parameters
    ----------
    maps : dict
        Network name -> {class name: map (depth, width) in [0, 1], or all NaN if the class is
        not predicted}; at most four classes.
    label_section : np.ndarray
        True labels, shape (depth, width); their contacts are drawn on every panel.
    first_trace_number : int
        Survey number of the first trace.
    xlabel : str
        Horizontal axis label.

    Returns
    -------
    Figure
        Double-column figure with one shared colorbar.
    """
    names = list(maps.keys())
    class_names = list(maps[names[0]].keys())
    n_depth, n_traces = label_section.shape
    extent = section_extent(first_trace_number, n_traces, n_depth)
    fig, axes = plt.subplots(len(names), len(class_names), figsize=(DOUBLE_COLUMN_WIDTH, 1.35 * len(names) + 0.9),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    image = None
    for row in range(len(names)):
        for column in range(len(class_names)):
            ax = axes[row, column]
            class_map = maps[names[row]][class_names[column]]
            if np.isnan(class_map).all():
                ax.text(0.5, 0.5, "not predicted", transform=ax.transAxes, ha="center", va="center")
            else:
                image = ax.imshow(class_map, cmap=XAI_COLORMAP, vmin=0, vmax=1, extent=extent, aspect="auto",
                                  interpolation="nearest", rasterized=True)
            plot_true_contacts(ax, label_section, first_trace_number, ignore_label=-1)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            if row == 0:
                ax.set_title(class_names[column])
        axes[row, 0].set_ylabel(f"{names[row]}\nDepth (samples)")
    for column in range(len(class_names)):
        axes[-1, column].set_xlabel(xlabel)
    letters = "abcdefghijklmnop"
    for panel_index in range(axes.size):
        add_panel_label(axes.flat[panel_index], letters[panel_index])
    if image is not None:
        fig.colorbar(image, ax=axes, location="bottom", label="Grad-CAM (scaled to its maximum)", shrink=0.6)
    return fig


def plot_attention_queries(maps: dict, query_positions: list, query_names: list[str], label_section: np.ndarray,
                           first_trace_number: int, xlabel: str) -> Figure:
    """Head-averaged attention of a few query pixels, one row per encoder block shown.

    Parameters
    ----------
    maps : dict
        Row name (e.g. "Stage 1") -> list of attention maps (depth, width), one per query.
    query_positions : list
        (depth sample, array trace index) of each query pixel.
    query_names : list[str]
        Column titles, one per query.
    label_section : np.ndarray
        True labels, shape (depth, width); their contacts are drawn on every panel.
    first_trace_number : int
        Survey number of the first trace.
    xlabel : str
        Horizontal axis label.

    Returns
    -------
    Figure
        Double-column figure; the panels of a row share one color scale and colorbar.
    """
    names = list(maps.keys())
    n_depth, n_traces = label_section.shape
    extent = section_extent(first_trace_number, n_traces, n_depth)
    fig, axes = plt.subplots(len(names), len(query_names), figsize=(DOUBLE_COLUMN_WIDTH, 1.45 * len(names) + 0.6),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    for row in range(len(names)):
        row_maximum = 0.0
        for row_map in maps[names[row]]:
            row_maximum = max(row_maximum, float(row_map.max()))
        image = None
        for column in range(len(query_names)):
            ax = axes[row, column]
            image = ax.imshow(maps[names[row]][column], cmap=XAI_COLORMAP, vmin=0, vmax=row_maximum, extent=extent,
                              aspect="auto", interpolation="nearest", rasterized=True)
            plot_true_contacts(ax, label_section, first_trace_number, ignore_label=-1)
            query_depth, query_trace = query_positions[column]
            ax.scatter([first_trace_number + query_trace], [query_depth], s=QUERY_MARKER_SIZE, marker="*",
                       color=QUERY_MARKER_COLOR, edgecolors="white", linewidths=0.5, zorder=3)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            if row == 0:
                ax.set_title(query_names[column])
        axes[row, 0].set_ylabel(f"{names[row]}\nDepth (samples)")
        fig.colorbar(image, ax=axes[row, :], location="right", label="Attention", shrink=0.9)
    for column in range(len(query_names)):
        axes[-1, column].set_xlabel(xlabel)
    letters = "abcdefghijklmnop"
    for panel_index in range(axes.size):
        add_panel_label(axes.flat[panel_index], letters[panel_index])
    return fig

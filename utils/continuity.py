"""Lateral continuity of facies contacts and the vertical-shift counterfactual (notebook 10).

Contacts: the F3 facies are stacked in class order (class 0 on top, class 5 at the bottom),
so in each trace the depth of contact c (between classes <= c and > c) is the number of
samples with label <= c. Small islands of another facies change that count, so they show
up as rough contacts, as they should.

Counterfactual: a section is shifted vertically and predicted again. A network that reads
the seismic character moves its prediction with the data; a network that relies on the
absolute depth (H1) keeps its prediction where it was.
"""

import numpy as np


def contact_depths(label_volume: np.ndarray, n_classes: int) -> np.ndarray:
    """Depth of every facies contact in every trace of a volume.

    Parameters
    ----------
    label_volume : np.ndarray
        Labels, shape (inline, crossline, depth).
    n_classes : int
        Number of facies classes.

    Returns
    -------
    np.ndarray
        Contact depths in samples, shape (n_classes - 1, inline, crossline), float32.
        A value of 0 or n_depth means the contact is not inside the trace.
    """
    n_contacts = n_classes - 1
    depths = np.empty((n_contacts, label_volume.shape[0], label_volume.shape[1]), dtype=np.float32)
    for contact in range(n_contacts):
        depths[contact] = (label_volume <= contact).sum(axis=-1)
    return depths


def neighbour_pairs(values: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Values at each trace and at its next neighbour along one lateral axis.

    Parameters
    ----------
    values : np.ndarray
        Per-trace values, shape (n_contacts, inline, crossline).
    axis : int
        Lateral axis of the volume: 0 = inline axis, 1 = crossline axis.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Current and next values, both of shape (n_contacts, ...) with one trace fewer along ``axis``.
    """
    if axis == 0:
        return values[:, :-1, :], values[:, 1:, :]
    if axis == 1:
        return values[:, :, :-1], values[:, :, 1:]
    raise ValueError(f"Unknown lateral axis {axis}; use 0 (inline) or 1 (crossline).")


def contact_roughness(contacts: np.ndarray, true_contacts: np.ndarray, axis: int, n_depth: int) -> np.ndarray:
    """Mean absolute depth step of each contact between neighbouring traces.

    Only neighbour pairs where the true contact lies inside the section in both traces are
    used, so a facies missing from the truth does not count as a perfectly smooth contact.

    Parameters
    ----------
    contacts : np.ndarray
        Contact depths from ``contact_depths``, shape (n_contacts, inline, crossline).
    true_contacts : np.ndarray
        Contact depths of the true labels, same shape.
    axis : int
        Lateral axis of the volume: 0 = inline axis, 1 = crossline axis.
    n_depth : int
        Number of depth samples per trace.

    Returns
    -------
    np.ndarray
        Roughness per contact in samples per trace, shape (n_contacts,); NaN where no pair is valid.
    """
    current, following = neighbour_pairs(contacts, axis)
    steps = np.abs(following - current)
    true_inside = (true_contacts > 0) & (true_contacts < n_depth)
    inside_current, inside_following = neighbour_pairs(true_inside, axis)
    valid_pairs = inside_current & inside_following
    roughness = np.full(contacts.shape[0], np.nan)
    for contact in range(contacts.shape[0]):
        if valid_pairs[contact].any():
            roughness[contact] = steps[contact][valid_pairs[contact]].mean()
    return roughness


def contact_depth_error(contacts: np.ndarray, true_contacts: np.ndarray, n_depth: int) -> np.ndarray:
    """Mean absolute depth difference between predicted and true contacts.

    Separates contacts that are smooth and in place from contacts that are smooth only
    because they are flat at the wrong depth.

    Parameters
    ----------
    contacts : np.ndarray
        Predicted contact depths, shape (n_contacts, inline, crossline).
    true_contacts : np.ndarray
        True contact depths, same shape.
    n_depth : int
        Number of depth samples per trace.

    Returns
    -------
    np.ndarray
        Error per contact in samples, shape (n_contacts,); NaN where the true contact never lies inside.
    """
    true_inside = (true_contacts > 0) & (true_contacts < n_depth)
    errors = np.full(contacts.shape[0], np.nan)
    for contact in range(contacts.shape[0]):
        if true_inside[contact].any():
            difference = contacts[contact][true_inside[contact]] - true_contacts[contact][true_inside[contact]]
            errors[contact] = np.abs(difference).mean()
    return errors


def shift_vertical(section: np.ndarray, n_samples: int, fill_value: float) -> np.ndarray:
    """Shift a section vertically, filling the emptied rows.

    Parameters
    ----------
    section : np.ndarray
        Section, shape (depth, width).
    n_samples : int
        Number of samples to shift (positive = downward).
    fill_value : float
        Value of the rows left empty by the shift.

    Returns
    -------
    np.ndarray
        Shifted section, same shape and dtype as the input.
    """
    shifted = np.full_like(section, fill_value)
    if n_samples > 0:
        shifted[n_samples:] = section[:-n_samples]
    elif n_samples < 0:
        shifted[:n_samples] = section[-n_samples:]
    else:
        shifted[:] = section
    return shifted


def valid_rows(n_depth: int, n_samples: int) -> slice:
    """Rows of a shifted section that hold real data (not the fill).

    Parameters
    ----------
    n_depth : int
        Number of depth samples of the section.
    n_samples : int
        Shift used in ``shift_vertical`` (positive = downward).

    Returns
    -------
    slice
        Row slice of the shifted section.
    """
    if n_samples >= 0:
        return slice(n_samples, n_depth)
    return slice(0, n_depth + n_samples)


def shift_response_counts(original_prediction: np.ndarray, shifted_prediction: np.ndarray,
                          n_samples: int) -> dict:
    """Count where the prediction of a shifted section follows the data or stays at its depth.

    Two hypotheses for each pixel of the shifted section: "follows" = the original prediction
    shifted with the data; "stays" = the original prediction at the same absolute depth.
    Only pixels where the two hypotheses differ can tell them apart, so only those are counted.

    Parameters
    ----------
    original_prediction : np.ndarray
        Prediction of the unshifted section, shape (depth, width).
    shifted_prediction : np.ndarray
        Prediction of the shifted section, same shape.
    n_samples : int
        Shift applied to the input (positive = downward), not zero.

    Returns
    -------
    dict
        "n_differ" (pixels where the hypotheses differ), "n_follow" and "n_stay" (pixels of
        those that match each hypothesis).
    """
    rows = valid_rows(original_prediction.shape[0], n_samples)
    follows = shift_vertical(original_prediction, n_samples, fill_value=0)[rows]
    stays = original_prediction[rows]
    response = shifted_prediction[rows]
    differ = follows != stays
    return {
        "n_differ": int(differ.sum()),
        "n_follow": int((response == follows)[differ].sum()),
        "n_stay": int((response == stays)[differ].sum()),
    }


def stretch_vertical(section: np.ndarray, factor: float, fill_value: float, nearest: bool) -> np.ndarray:
    """Stretch a section vertically about its top row.

    Output row z takes the input at row z / factor, so a factor above 1 pushes every
    reflector down in proportion to its depth (as a slower overburden would) and a factor
    below 1 pulls them up. Rows whose source lies below the input are filled.

    Parameters
    ----------
    section : np.ndarray
        Section, shape (depth, width).
    factor : float
        Stretch factor (1 = unchanged).
    fill_value : float
        Value of the rows without data.
    nearest : bool
        Nearest-row sampling (labels, predictions) instead of linear interpolation (amplitudes).

    Returns
    -------
    np.ndarray
        Stretched section, same shape and dtype as the input.
    """
    n_depth = section.shape[0]
    source_rows = np.arange(n_depth) / factor  # input row read by each output row
    valid = stretch_valid_rows(n_depth, factor)
    stretched = np.full_like(section, fill_value)
    if nearest:
        nearest_rows = np.minimum(np.round(source_rows[valid]).astype(int), n_depth - 1)
        stretched[valid] = section[nearest_rows]
    else:
        lower_rows = np.floor(source_rows[valid]).astype(int)
        upper_rows = np.minimum(lower_rows + 1, n_depth - 1)
        weights = (source_rows[valid] - lower_rows)[:, None]  # (rows, 1)
        stretched[valid] = (1 - weights) * section[lower_rows] + weights * section[upper_rows]
    return stretched


def stretch_valid_rows(n_depth: int, factor: float) -> np.ndarray:
    """Rows of a stretched section that hold real data (not the fill).

    Parameters
    ----------
    n_depth : int
        Number of depth samples of the section.
    factor : float
        Stretch factor used in ``stretch_vertical``.

    Returns
    -------
    np.ndarray
        Boolean mask of the rows, shape (n_depth,).
    """
    source_rows = np.arange(n_depth) / factor
    return source_rows <= n_depth - 1


def hypothesis_counts(response: np.ndarray, follows: np.ndarray, stays: np.ndarray) -> dict:
    """Count pixels of a transformed section that match "follows the data" or "stays at its depth".

    Same counts as ``shift_response_counts``, for any vertical transform: only the pixels
    where the two hypotheses differ are counted.

    Parameters
    ----------
    response : np.ndarray
        Prediction of the transformed section, on the rows that hold data.
    follows : np.ndarray
        Original prediction transformed with the data, same shape.
    stays : np.ndarray
        Original prediction at the same absolute position, same shape.

    Returns
    -------
    dict
        "n_differ", "n_follow" and "n_stay".
    """
    differ = follows != stays
    return {
        "n_differ": int(differ.sum()),
        "n_follow": int((response == follows)[differ].sum()),
        "n_stay": int((response == stays)[differ].sum()),
    }

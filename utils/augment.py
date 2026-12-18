"""Data augmentation of whole sections.

The default augmentation (horizontal flip and Gaussian noise) keeps the absolute depth of
every sample. Vertical flips, shifts and stretches are left out on purpose: they change the
depth cue that H1 tests. The random rotation of the reference benchmark (Alaudah et al.,
2019) is available as a separate variant (rotation_degrees > 0); it moves samples up or
down near the section edges, so it weakens the depth cue.
"""

import numpy as np
from PIL import Image


def horizontal_flip(section: np.ndarray, label_section: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a section and its labels left to right.

    Parameters
    ----------
    section : np.ndarray
        Seismic section, shape (depth, width).
    label_section : np.ndarray
        Facies labels, shape (depth, width).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Flipped section and labels, same shapes.
    """
    flipped_section = np.ascontiguousarray(section[:, ::-1])
    flipped_labels = np.ascontiguousarray(label_section[:, ::-1])
    return flipped_section, flipped_labels


def add_gaussian_noise(section: np.ndarray, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    """Add zero-mean Gaussian noise to a section.

    Parameters
    ----------
    section : np.ndarray
        Normalized seismic section, shape (depth, width).
    noise_std : float
        Standard deviation of the noise, in normalized amplitude units.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Noisy section, same shape and type as the input.
    """
    noise = rng.normal(0.0, noise_std, size=section.shape)
    return (section + noise).astype(section.dtype)


def rotate_section(section: np.ndarray, label_section: np.ndarray, angle_degrees: float,
                   ignore_label: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a section and its labels about the section centre, keeping the shape.

    Same method as the reference code (PIL): bilinear interpolation for the amplitudes,
    nearest neighbour for the labels. Corners that come from outside the section get
    amplitude 0 (the mean after normalization) and the label ``ignore_label``.

    Parameters
    ----------
    section : np.ndarray
        Normalized seismic section, shape (depth, width).
    label_section : np.ndarray
        Facies labels, shape (depth, width), integers below ``ignore_label``.
    angle_degrees : float
        Rotation angle in degrees (positive = counterclockwise).
    ignore_label : int
        Label of the pixels without data, left out of the loss (at most 255).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Rotated section (float32) and labels (uint8), same shapes as the input.
    """
    section_image = Image.fromarray(section.astype(np.float32))  # float32 -> PIL mode "F"
    label_image = Image.fromarray(label_section.astype(np.uint8))
    rotated_section = section_image.rotate(angle_degrees, Image.BILINEAR, fillcolor=0.0)
    rotated_labels = label_image.rotate(angle_degrees, Image.NEAREST, fillcolor=ignore_label)
    return np.asarray(rotated_section, dtype=np.float32), np.asarray(rotated_labels, dtype=np.uint8)


def augment_section(section: np.ndarray, label_section: np.ndarray, rng: np.random.Generator,
                    flip_probability: float, noise_std: float, rotation_degrees: float = 0.0,
                    ignore_label: int = 255) -> tuple[np.ndarray, np.ndarray]:
    """Apply a random rotation (optional), a random horizontal flip and Gaussian noise.

    Same order as the reference code: rotation, flip, noise. With rotation_degrees = 0 no
    angle is drawn, so the random sequence (and every earlier run) is unchanged.

    Parameters
    ----------
    section : np.ndarray
        Normalized seismic section, shape (depth, width).
    label_section : np.ndarray
        Facies labels, shape (depth, width).
    rng : np.random.Generator
        Random number generator.
    flip_probability : float
        Probability of a horizontal flip.
    noise_std : float
        Noise standard deviation; 0 disables the noise.
    rotation_degrees : float
        Largest rotation angle; the angle is uniform in [-rotation_degrees, rotation_degrees].
        0 disables the rotation.
    ignore_label : int
        Label given to the pixels that the rotation brings in from outside the section.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Augmented section and labels.
    """
    if rotation_degrees > 0:
        angle = rng.uniform(-rotation_degrees, rotation_degrees)
        section, label_section = rotate_section(section, label_section, angle, ignore_label)
    if rng.random() < flip_probability:
        section, label_section = horizontal_flip(section, label_section)
    if noise_std > 0:
        section = add_gaussian_noise(section, noise_std, rng)
    return section, label_section

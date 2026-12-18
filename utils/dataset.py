"""PyTorch dataset of whole seismic sections and direction-grouped batches."""

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.augment import augment_section
from utils.data import CROSSLINE, DIRECTIONS, INLINE, get_section


class SectionDataset(Dataset):
    """Whole inline and/or crossline sections taken from one sub-volume."""

    def __init__(self, seismic: np.ndarray, labels: np.ndarray, directions: tuple = DIRECTIONS,
                 augment: bool = False, flip_probability: float = 0.0, noise_std: float = 0.0,
                 seed: int = 0, max_per_direction: int | None = None,
                 section_indices: dict | None = None, rotation_degrees: float = 0.0,
                 ignore_label: int = 255):
        """Build the list of sections.

        Parameters
        ----------
        seismic : np.ndarray
            Normalized amplitudes, shape (inline, crossline, depth).
        labels : np.ndarray
            Facies labels, same shape.
        directions : tuple
            Which sections to include: ("inline",), ("crossline",) or both.
        augment : bool
            Apply random flip and noise (training only).
        flip_probability : float
            Probability of a horizontal flip when augmenting.
        noise_std : float
            Noise standard deviation when augmenting.
        rotation_degrees : float
            Largest angle of the random rotation when augmenting (0 = no rotation).
        ignore_label : int
            Label of the pixels without data after a rotation (left out of the loss).
        seed : int
            Seed of the augmentation random generator.
        max_per_direction : int or None
            Keep only this many evenly spaced sections per direction (quick checks).
        section_indices : dict or None
            Direction -> list of section indices to use (e.g. a random split);
            None uses every section of the volume.
        """
        self.seismic = seismic
        self.labels = labels
        self.augment = augment
        self.flip_probability = flip_probability
        self.noise_std = noise_std
        self.rotation_degrees = rotation_degrees
        self.ignore_label = ignore_label
        self.rng = np.random.default_rng(seed)

        # each item is (direction, index along that direction)
        self.items = []
        for direction in directions:
            if direction == INLINE:
                n_sections = seismic.shape[0]
            elif direction == CROSSLINE:
                n_sections = seismic.shape[1]
            else:
                raise ValueError(f"Unknown direction '{direction}'.")
            if section_indices is None:
                indices = np.arange(n_sections)
            else:
                indices = np.asarray(section_indices[direction])
            if max_per_direction is not None and max_per_direction < len(indices):
                positions = np.linspace(0, len(indices) - 1, max_per_direction).round().astype(int)
                indices = indices[positions]
            for section_index in indices:
                self.items.append((direction, int(section_index)))

    def __len__(self) -> int:
        """Number of sections."""
        return len(self.items)

    def __getitem__(self, item_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one section and its labels.

        Parameters
        ----------
        item_index : int
            Position in ``self.items``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Section, shape (1, depth, width), float32; labels, shape (depth, width), int64.
        """
        direction, section_index = self.items[item_index]
        section = get_section(self.seismic, direction, section_index)
        label_section = get_section(self.labels, direction, section_index)
        if self.augment:
            section, label_section = augment_section(
                section, label_section, self.rng, self.flip_probability, self.noise_std,
                self.rotation_degrees, self.ignore_label
            )
        section_tensor = torch.from_numpy(section.astype(np.float32)).unsqueeze(0)
        label_tensor = torch.from_numpy(label_section.astype(np.int64))
        return section_tensor, label_tensor


def make_direction_batches(items: list, batch_size: int,
                           rng: np.random.Generator | None = None) -> list[list[int]]:
    """Group dataset items into batches that contain only one direction.

    Inlines and crosslines have different widths, so they cannot share a batch
    without padding.

    Parameters
    ----------
    items : list
        ``SectionDataset.items``: list of (direction, index).
    batch_size : int
        Maximum number of sections per batch.
    rng : np.random.Generator or None
        If given, sections and batch order are shuffled; otherwise order is kept.

    Returns
    -------
    list[list[int]]
        Batches of item positions, usable as ``DataLoader(batch_sampler=...)``.
    """
    batches = []
    for direction in DIRECTIONS:
        positions = []
        for position in range(len(items)):
            if items[position][0] == direction:
                positions.append(position)
        if rng is not None:
            rng.shuffle(positions)
        for start in range(0, len(positions), batch_size):
            batches.append(positions[start:start + batch_size])
    if rng is not None:
        rng.shuffle(batches)
    return batches

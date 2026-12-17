"""
Morphology encoding, voxel-overlap similarity, and pairwise edit-distance utilities.

Supports arbitrary 2D `(H, W)` and batched 3D `(N, H, W)` VSR grids
(e.g. `5x5` standard and `10x10` scalability settings in Appendix G),
as well as the Diversity Reflection (DiRect) similarity check (Section 3.3)
and pairwise edit distance metric (Section 4.1 & Appendix J).
"""

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

NUM_VOXEL_TYPES = 5


def operator(width: int, height: Optional[int] = None) -> torch.Tensor:
    """
    Construct linear projection matrix mapping flattened one-hot vectors of shape
    `(N, H * W * 5)` back to flattened integer voxel grids `(N, H * W)`.
    """
    h = width if height is None else height
    num_cells = h * width
    op = torch.zeros((NUM_VOXEL_TYPES * num_cells, num_cells), dtype=torch.float32)
    weights = torch.arange(NUM_VOXEL_TYPES, dtype=torch.float32)
    for idx in range(num_cells):
        op[NUM_VOXEL_TYPES * idx : NUM_VOXEL_TYPES * (idx + 1), idx] = weights
    return op


def morph_to_vec(robots: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
    """
    Convert one `(H, W)` morphology or a batch of `(N, H, W)` morphologies
    into flattened 5-class one-hot vectors of shape `(N, H * W * 5)`.
    """
    tensor = torch.as_tensor(robots, dtype=torch.long)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 3:
        raise ValueError(
            "Expected 2D `(H, W)` or 3D `(N, H, W)` morphology array, got shape {}".format(
                tuple(tensor.shape)
            )
        )
    if tensor.numel() > 0 and (int(tensor.min()) < 0 or int(tensor.max()) >= NUM_VOXEL_TYPES):
        raise ValueError(
            "Voxel material IDs must lie in [0, {}], got [{}, {}]".format(
                NUM_VOXEL_TYPES - 1, int(tensor.min()), int(tensor.max())
            )
        )
    one_hot = F.one_hot(tensor, num_classes=NUM_VOXEL_TYPES).to(torch.float32)
    return one_hot.reshape(tensor.shape[0], -1)


def vec_to_morph(
    robots: torch.Tensor,
    operator_2: Optional[torch.Tensor] = None,
    width: int = 5,
    height: Optional[int] = None,
) -> torch.Tensor:
    """
    Decode flattened one-hot vectors `(N, H * W * 5)` back into `(N, H, W)` voxel matrices.
    """
    h = width if height is None else height
    vec = torch.as_tensor(robots, dtype=torch.float32)
    if vec.ndim == 1:
        vec = vec.unsqueeze(0)
    if operator_2 is None:
        operator_2 = operator(width=width, height=h).to(vec.device)
    else:
        operator_2 = operator_2.to(dtype=torch.float32, device=vec.device)
    decoded = torch.mm(vec, operator_2)
    return torch.round(decoded).to(torch.long).reshape(vec.shape[0], h, width)


def count_identical_voxels(
    archive_bodies: Union[Sequence[np.ndarray], np.ndarray],
    candidate_body: np.ndarray,
) -> np.ndarray:
    """
    Compute the number of identical voxels between `candidate_body` `(H, W)`
    and each morphology in `archive_bodies` `(N, H, W)` (Section 3.3 & Table 3).
    """
    candidate = np.asarray(candidate_body, dtype=np.int64)
    if isinstance(archive_bodies, np.ndarray):
        archive = archive_bodies
    else:
        if len(archive_bodies) == 0:
            return np.zeros((0,), dtype=np.int64)
        archive = np.stack([np.asarray(b, dtype=np.int64) for b in archive_bodies], axis=0)

    if archive.size == 0:
        return np.zeros((0,), dtype=np.int64)
    return np.sum(archive == candidate[np.newaxis, :, :], axis=(1, 2))


def max_identical_voxels(
    archive_bodies: Union[Sequence[np.ndarray], np.ndarray],
    candidate_body: np.ndarray,
) -> int:
    """Return maximum number of shared voxels with any existing design (0 if archive is empty)."""
    overlaps = count_identical_voxels(archive_bodies, candidate_body)
    if overlaps.size == 0:
        return 0
    return int(np.max(overlaps))


def edit_distance(body_a: np.ndarray, body_b: np.ndarray) -> int:
    """
    Voxel-level edit (Hamming) distance between two equal-shaped VSR morphologies,
    ranging from `0` to `H * W` (Section 4.1, Appendix J, Figure 17).
    """
    a = np.asarray(body_a, dtype=np.int64)
    b = np.asarray(body_b, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError("Morphology shapes must match: {} vs {}".format(a.shape, b.shape))
    return int(np.sum(a != b))


def average_pairwise_edit_distance(bodies: Sequence[np.ndarray]) -> Optional[float]:
    """
    Compute the mean pairwise edit distance across all distinct pairs `(i < j)`
    in `bodies` (Table 6 & Appendix J). Returns `None` when `len(bodies) <= 1`.
    """
    n = len(bodies)
    if n <= 1:
        return None
    stacked = np.stack([np.asarray(b, dtype=np.int64) for b in bodies], axis=0)
    flat = stacked.reshape(n, -1)
    # Vectorized pairwise Hamming distance across all pairs i < j
    total_diff = 0
    for i in range(n - 1):
        total_diff += int(np.sum(flat[i + 1 :] != flat[i]))
    num_pairs = n * (n - 1) // 2
    return float(total_diff) / float(num_pairs)


def default_similarity_threshold(structure_shape: Tuple[int, int]) -> int:
    """
    Default DiRect similarity threshold `s` scaled to grid size:
    `20` identical voxels for `5x5` (80% overlap, Table 3 & Appendix L)
    and `80` identical voxels for `10x10` (Appendix G).
    """
    total_voxels = int(structure_shape[0]) * int(structure_shape[1])
    return int(round(0.8 * total_voxels))

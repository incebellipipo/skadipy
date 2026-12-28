# This file is part of skadipy.
#
# skadi is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# skadi is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# skadipy. If not, see <https://www.gnu.org/licenses/>.
#
# Copyright (C) 2024 Emir Cem Gezer, NTNU
# Small number to avoid division by zero

import numpy as np


def null_space(matrix: np.ndarray) -> np.ndarray:
    """
    Orthonormal basis for the null space of a matrix, computed from its SVD.

    Uses the same rank tolerance as ``scipy.linalg.null_space``.

    :param matrix: Matrix of shape (m, n)
    :return: Matrix of shape (n, n - rank) whose columns span the null space
    """
    _, s, vh = np.linalg.svd(matrix, full_matrices=True)
    tolerance = np.max(s, initial=0.0) * np.finfo(s.dtype).eps * max(matrix.shape)
    rank = np.count_nonzero(s > tolerance)
    return vh[rank:].T

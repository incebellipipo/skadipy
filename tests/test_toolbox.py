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

import unittest

import numpy as np

import skadipy.toolbox as toolbox


class TestNullSpace(unittest.TestCase):
    def check(self, matrix, dimension):
        basis = toolbox.null_space(matrix)
        self.assertEqual(basis.shape, (matrix.shape[1], dimension))
        np.testing.assert_allclose(matrix @ basis, 0.0, atol=1e-6)
        np.testing.assert_allclose(basis.T @ basis, np.eye(dimension), atol=1e-6)

    def test_wide_matrix(self):
        self.check(np.array([[1.0, 0, 1, 0], [0, 1, 0, 1], [0.1, 0.9, -0.1, 0.9]]), 1)

    def test_rank_deficient_float32(self):
        self.check(np.array([[1, 2, 3], [2, 4, 6]], dtype=np.float32), 2)

    def test_full_rank(self):
        self.check(np.eye(3), 0)


class TestPoint(unittest.TestCase):
    def test_coordinates(self):
        for point in (toolbox.Point([1, 2, 3]), toolbox.Point(1, 2, 3)):
            self.assertEqual((point.x, point.y, point.z), (1.0, 2.0, 3.0))

    def test_defaults(self):
        self.assertEqual(toolbox.Point(), toolbox.Point(0, 0, 0))
        self.assertEqual(toolbox.Point(1, 2).z, 0.0)

    def test_wrong_size(self):
        with self.assertRaises(ValueError):
            toolbox.Point([1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()

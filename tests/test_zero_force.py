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
# Copyright (C) 2026 Emir Cem Gezer, NTNU

import unittest

import numpy as np

import skadipy.actuator
import skadipy.allocator
import skadipy.toolbox as toolbox
from skadipy.allocator import reference_filters

ZERO = (0.0, 0.0, 0.0)
FORCE = (1.0, 0.5, 0.2)


class TestZeroForce(unittest.TestCase):
    ALLOCATORS = (
        reference_filters.MinimumMagnitude,
        reference_filters.MinimumMagnitudeAndAzimuth,
    )

    @staticmethod
    def build(cls):
        # A tunnel and two azimuth thrusters, so that both gradient branches run
        def attributes():
            return {"rate_limit": 1.0, "saturation_limit": 10.0}

        allocator = cls(
            actuators=[
                skadipy.actuator.Fixed(
                    position=toolbox.Point([0.4, 0.0, 0.0]),
                    orientation=toolbox.Quaternion(axis=(0.0, 0.0, 1.0), radians=np.pi / 2),
                    extra_attributes=attributes(),
                ),
                skadipy.actuator.Azimuth(
                    position=toolbox.Point([-0.45, -0.05, 0.0]),
                    extra_attributes=attributes(),
                ),
                skadipy.actuator.Azimuth(
                    position=toolbox.Point([-0.45, 0.05, 0.0]),
                    extra_attributes=attributes(),
                ),
            ],
            force_torque_components=[
                skadipy.allocator.ForceTorqueComponent.X,
                skadipy.allocator.ForceTorqueComponent.Y,
                skadipy.allocator.ForceTorqueComponent.N,
            ],
            derivative=toolbox.derivative.ExponentialSmoothing(r=0.1),
            time_step=0.05,
        )
        allocator.compute_configuration_matrix()
        return allocator

    def run_forces(self, allocator, force, steps=100):
        tau = np.zeros((6, 1), dtype=np.float32)
        tau[[0, 1, 5], 0] = force
        for _ in range(steps):
            xi, theta = allocator.allocate(tau=tau)
            self.assertTrue(np.isfinite(xi).all(), f"force: {xi.ravel()}")
            self.assertTrue(np.isfinite(theta).all(), f"theta: {theta.ravel()}")
        return xi

    def test_zero_from_start(self):
        for cls in self.ALLOCATORS:
            with self.subTest(cls.__name__):
                xi = self.run_forces(self.build(cls), ZERO)
                np.testing.assert_array_equal(xi, 0.0)

    def test_zero_then_non_zero(self):
        for cls in self.ALLOCATORS:
            with self.subTest(cls.__name__):
                allocator = self.build(cls)
                self.run_forces(allocator, ZERO)
                xi = self.run_forces(allocator, FORCE)
                self.assertGreater(np.linalg.norm(xi), 0.1)

    def test_non_zero_then_zero(self):
        for cls in self.ALLOCATORS:
            with self.subTest(cls.__name__):
                allocator = self.build(cls)
                before = np.linalg.norm(self.run_forces(allocator, FORCE))
                after = np.linalg.norm(self.run_forces(allocator, ZERO))
                self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()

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


class TestReferenceAngle(unittest.TestCase):
    @staticmethod
    def allocate(**reference):
        """Forces after a while, with `reference` set on the first thruster."""
        actuators = [
            skadipy.actuator.Azimuth(
                position=toolbox.Point([x, y, 0.0]),
                extra_attributes={"rate_limit": 1.0, "saturation_limit": 10.0, **extra},
            )
            for x, y, extra in ((-1.0, 0.0, reference), (1.0, -0.5, {}), (1.0, 0.5, {}))
        ]
        allocator = reference_filters.MinimumMagnitudeAndAzimuth(
            actuators=actuators,
            force_torque_components=[
                skadipy.allocator.ForceTorqueComponent.X,
                skadipy.allocator.ForceTorqueComponent.Y,
                skadipy.allocator.ForceTorqueComponent.N,
            ],
            gamma=0.1,
            derivative=toolbox.derivative.ExponentialSmoothing(r=0.1),
            time_step=0.05,
        )
        allocator.compute_configuration_matrix()

        tau = np.zeros((6, 1), dtype=np.float32)
        tau[[0, 1, 5], 0] = (1.0, 0.5, 0.2)
        for _ in range(500):
            xi, _ = allocator.allocate(tau=tau)
        return xi

    def test_zero_is_a_reference_angle(self):
        zero = self.allocate(reference_angle=0.0)

        np.testing.assert_allclose(zero, self.allocate(reference_angle=0.001), atol=1e-3)
        self.assertGreater(np.abs(zero - self.allocate()).max(), 0.05)


if __name__ == "__main__":
    unittest.main()

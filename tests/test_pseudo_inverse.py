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

DOFS = [
    skadipy.allocator.ForceTorqueComponent.X,
    skadipy.allocator.ForceTorqueComponent.Y,
    skadipy.allocator.ForceTorqueComponent.N,
]


class TestPseudoInverse(unittest.TestCase):
    def test_desired_force_does_not_change_resulting_force(self):
        rng = np.random.default_rng(0)
        for trial in range(100):
            with self.subTest(trial=trial):
                allocator = skadipy.allocator.PseudoInverse(
                    actuators=[
                        skadipy.actuator.Azimuth(
                            position=toolbox.Point([x, y, 0.0]),
                            weight=rng.uniform(0.1, 10.0),
                            extra_attributes={"desired_force": rng.uniform(-2, 2, 2)},
                        )
                        for x, y in ((1.0, -0.5), (1.0, 0.5), (-1.0, -0.5), (-1.0, 0.5))
                    ],
                    force_torque_components=DOFS,
                )
                allocator.compute_configuration_matrix()

                tau = np.zeros((6, 1), dtype=np.float32)
                tau[DOFS, 0] = rng.uniform(-2, 2, 3)
                f, _ = allocator.allocate(tau=tau)

                np.testing.assert_allclose(
                    allocator._b_matrix[DOFS, :] @ f, tau[DOFS, :], atol=1e-4
                )

    def test_desired_force_is_applied_in_the_null_space(self):
        # Opposing sideways forces on two thrusters at the same x cancel out,
        # so they must be produced exactly when nothing else is requested.
        allocator = skadipy.allocator.PseudoInverse(
            actuators=[
                skadipy.actuator.Azimuth(
                    position=toolbox.Point([-0.5, y, 0.0]),
                    extra_attributes={"desired_force": [0.0, fy]},
                )
                for y, fy in ((-0.1, 0.3), (0.1, -0.3))
            ],
            force_torque_components=DOFS,
        )
        allocator.compute_configuration_matrix()

        f, _ = allocator.allocate(tau=np.zeros((6, 1), dtype=np.float32))

        np.testing.assert_allclose(f.ravel(), [0.0, 0.3, 0.0, -0.3], atol=1e-6)


if __name__ == "__main__":
    unittest.main()

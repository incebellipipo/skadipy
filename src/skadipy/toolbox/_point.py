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


class Point:
    """
    Immutable point in 3D space, the origin by default.

    Accepts separate coordinates, ``Point(x, y, z)``, or one sequence,
    ``Point([x, y, z])``. A missing z is zero.
    """

    __slots__ = ("_xyz",)

    def __init__(self, *args) -> None:
        coordinates = args[0] if len(args) == 1 else args
        xyz = tuple(float(c) for c in coordinates) or (0.0, 0.0, 0.0)
        if len(xyz) not in (2, 3):
            raise ValueError(f"Point takes 2 or 3 coordinates, got {len(xyz)}")
        self._xyz = xyz if len(xyz) == 3 else (*xyz, 0.0)

    @property
    def x(self) -> float:
        return self._xyz[0]

    @property
    def y(self) -> float:
        return self._xyz[1]

    @property
    def z(self) -> float:
        return self._xyz[2]

    def __iter__(self):
        return iter(self._xyz)

    def __eq__(self, other) -> bool:
        return isinstance(other, Point) and self._xyz == other._xyz

    def __hash__(self) -> int:
        return hash(self._xyz)

    def __repr__(self) -> str:
        return f"Point({self.x}, {self.y}, {self.z})"

"""Hex grid functions."""

import math
from enum import Enum
from functools import cached_property
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

# Use to express positions or offsets.
AxialCoord: TypeAlias = tuple[int, int]
type IndexArrays = tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]

_SQRT3 = math.sqrt(3)


class Move(AxialCoord, Enum):
    """Directions based on axial coordinates."""

    NONE = (0, 0)
    EAST = (1, 0)
    WEST = (-1, 0)
    NORTHEAST = (0, 1)
    SOUTHWEST = (0, -1)
    SOUTHEAST = (1, -1)
    NORTHWEST = (-1, 1)


DIRECTIONS = tuple(move for move in Move if move is not Move.NONE)


def distance(a: AxialCoord, b: AxialCoord) -> int:
    """Returns the distance (in hex moves) between two cells."""
    dq = a[0] - b[0]
    dr = a[1] - b[1]
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


def step(cell: AxialCoord, move: AxialCoord) -> AxialCoord:
    """Returns the new coordinates after a move."""
    return (cell[0] + move[0], cell[1] + move[1])


def direction_between(start: AxialCoord, end: AxialCoord) -> Move:
    return Move((end[0] - start[0], end[1] - start[1]))


def bearing(dq: float, dr: float) -> tuple[float, float]:
    x = _SQRT3 * (dq + dr / 2)
    y = 1.5 * dr
    length = math.hypot(x, y)
    if not length:
        return (0.0, 0.0)
    return (x / length, y / length)


class HexGrid:
    def __init__(self, radius: int) -> None:
        self.radius = radius

        # Used to compute distance arrays.
        self._q, self._r = np.indices((self.size, self.size))
        self.off_grid_mask = self.distances_from(self.origin) > radius
        # Index arrays for cells within reach, built once per cell and reach.
        self._reach_cache: dict[tuple[AxialCoord, int], IndexArrays] = {}

    @cached_property
    def cells(self) -> list[AxialCoord]:
        return [(int(q), int(r)) for q, r in np.argwhere(~self.off_grid_mask)]

    @property
    def origin(self) -> AxialCoord:
        return (self.radius, self.radius)

    @property
    def size(self) -> int:
        return 2 * self.radius + 1

    def is_inbounds(self, cell: AxialCoord) -> bool:
        return (
            0 <= cell[0] < self.size
            and 0 <= cell[1] < self.size
            and not self.off_grid_mask[cell]
        )

    def neighbors_of(self, cell: AxialCoord) -> list[AxialCoord]:
        return [
            neighbour
            for neighbour in self.cells_within_reach_of(cell, 1)
            if neighbour != cell
        ]

    def indices_within_reach_of(
        self, cell: AxialCoord, reach: int
    ) -> IndexArrays:
        """Return index arrays for the in-arena cells within reach of cell.

        Results are cached per cell and reach.
        """
        cached = self._reach_cache.get((cell, reach))
        if not cached:
            in_reach = self.distances_from(cell) <= reach
            qs, rs = np.nonzero(in_reach & ~self.off_grid_mask)
            cached = (qs, rs)
            self._reach_cache[(cell, reach)] = cached
        return cached

    def cells_within_reach_of(
        self, cell: AxialCoord, reach: int
    ) -> list[AxialCoord]:
        """Return the in-arena cells within reach of cell, including cell."""
        qs, rs = self.indices_within_reach_of(cell, reach)
        return [(int(q), int(r)) for q, r in zip(qs, rs)]

    def distances_from(self, cell: AxialCoord) -> np.ndarray:
        """Return the hex distance from cell to every array position."""
        dq = self._q - cell[0]
        dr = self._r - cell[1]
        return (np.abs(dq) + np.abs(dr) + np.abs(dq + dr)) // 2

    def proximity_to(self, cell: AxialCoord, reach: int) -> np.ndarray:
        """Return reach minus the hex distance to cell, floored at zero."""
        field = np.maximum(reach - self.distances_from(cell), 0)
        field[self.off_grid_mask] = 0
        return field

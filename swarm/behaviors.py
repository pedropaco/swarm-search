"""Hex-grid adaptations of pyswarming behaviors.

Behaviors are derived from implementations at:
    https://github.com/mrsonandrade/pyswarming

pyswarming's behaviors return a velocity vector in continuous space. The
hex grid format and limited single-step quantized movements allow for some
simplification. Instead of returning a vector, a cost score is returned, and
movements are directed toward lowest cost.
"""

import math

from swarm import hexgrid

AxialCoord = hexgrid.AxialCoord
Locations = list[AxialCoord]


def rim_signed_distance(cell: AxialCoord, grid: hexgrid.HexGrid) -> int:
    """Signed hex distance from the cell to the arena rim.

    A cell in the field of play returns negative values. A cell at the edge or
    out of bounds returns zero and positive values.
    """
    return hexgrid.distance(grid.origin, cell) - grid.radius


def _sigmoid(value: float) -> float:
    """The weight pyswarming applies to geofencing."""
    return 1.0 / (1.0 + math.exp(-value))


def repulsion(cell: AxialCoord, teammates: Locations, strength: float) -> float:
    """Score a cell by how crowded it is.

    Each teammate adds strength squared divided by its hex distance from
    the cell, so a cell next to a teammate costs far more than one two
    cells away, etc.

    pyswarming's repulsion pushes the robot away from each teammate with
    a strength that falls off with the square of the distance.
    """
    cost = 0.0
    for teammate in teammates:
        cost += strength**2 / hexgrid.distance(cell, teammate)
    return cost


def geofencing(
    cell: AxialCoord,
    position: AxialCoord,
    grid: hexgrid.HexGrid,
) -> float:
    """Score a cell by how close it is to the rim.

    The score is the cell's signed rim distance, so cells nearer the rim
    score higher and the lowest-scoring neighbour is the one farthest
    inside. The score is scaled by the sigmoid of the robot's own rim
    distance: near zero deep in the arena, 0.5 on the rim. The pull inward
    is therefore felt only in the last few rings.

    pyswarming's geofencing points the robot straight inward with the same
    sigmoid as its strength.
    """
    strength = _sigmoid(rim_signed_distance(position, grid))
    return strength * rim_signed_distance(cell, grid)


def area_coverage(
    cell: AxialCoord,
    position: AxialCoord,
    teammates: list[AxialCoord],
    alpha: float,
    grid: hexgrid.HexGrid,
) -> float:
    """Score a candidate cell by adding up repulsion and geofencing costs.

    The same sum as pyswarming's area_coverage, in cost form.
    """
    return repulsion(cell, teammates, alpha) + geofencing(cell, position, grid)

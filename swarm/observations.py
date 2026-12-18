import enum
import functools
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from swarm import hexgrid

type ChannelArray = npt.NDArray[np.float32]
# One observation per robot, in swarm order.
type ObservationsArray = Sequence[Observation]

VECTOR_WIDTH = 52


class Channel(enum.IntEnum):
    """Channels of one robot's observation of the grid."""

    # Cells this robot knows have been searched.
    SEARCHED = 0
    # The robot's own cell.
    SELF = 1
    # Cells of teammates in view or in contact.
    TEAMMATES = 2
    # Nearness to the target, if known. The target's cell holds the view radius
    # plus one and each step away drops the value by one, down to zero. All
    # values are zero when the target isn't known.
    TARGET = 3
    # Known teammates' cells from the previous step.
    CAME_FROM = 4
    # Known teammates' declared goal cells.
    HEADING = 5
    # Cells inside the arena; zero beyond the rim.
    IN_BOUNDS = 6
    TERRITORY = 7


class Observation:
    """A robot's knowledge of the grid, as a stack of channels."""

    def __init__(
        self, channels: ChannelArray, vector: ChannelArray | None = None
    ) -> None:
        self._channels = channels
        if vector is None:
            vector = np.zeros(VECTOR_WIDTH, dtype=np.float32)
        self._vector = vector

    def to_array(self) -> ChannelArray:
        return self._channels

    def to_vector(self) -> ChannelArray:
        return self._vector

    def channel(self, channel: Channel) -> ChannelArray:
        return self._channels[channel]

    def own_location(self) -> hexgrid.AxialCoord:
        q, r = np.argwhere(self._channels[Channel.SELF])[0]
        return (int(q), int(r))

    def cells_in_channel(self, channel: Channel) -> list[hexgrid.AxialCoord]:
        cells = []
        for q, r in np.argwhere(self._channels[channel]):
            cells.append((int(q), int(r)))
        return cells


def blank(size: int) -> Observation:
    return Observation(
        np.zeros((len(Channel), size, size), dtype=np.float32),
        np.zeros(VECTOR_WIDTH, dtype=np.float32),
    )


class Knowledge:
    """A robot's knowledge of the world."""

    def __init__(
        self,
        grid: hexgrid.HexGrid,
        view_radius: int,
        observation: Observation,
    ) -> None:
        self.grid = grid
        self.view_radius = view_radius
        self.observation = observation

    @functools.cached_property
    def position(self) -> hexgrid.AxialCoord:
        return self.observation.own_location()

    @functools.cached_property
    def teammates(self) -> list[hexgrid.AxialCoord]:
        """Reported location of teammates."""
        return self.observation.cells_in_channel(Channel.TEAMMATES)

    @functools.cached_property
    def headings(self) -> list[hexgrid.AxialCoord]:
        return self.observation.cells_in_channel(Channel.HEADING)

    @functools.cached_property
    def searched(self) -> ChannelArray:
        return self.observation.channel(Channel.SEARCHED)

    @functools.cached_property
    def known_target(self) -> hexgrid.AxialCoord | None:
        """The target's reported position."""
        field = self.observation.channel(Channel.TARGET)
        if not field.any():
            return None
        q, r = np.unravel_index(int(field.argmax()), field.shape)
        return (int(q), int(r))

    def teammates_in_view(self) -> list[hexgrid.AxialCoord]:
        """Position of teammates that can be seen directly by the robot."""
        in_view = []
        for cell in self.teammates:
            if hexgrid.distance(self.position, cell) <= self.view_radius:
                in_view.append(cell)
        return in_view

    def seen_target(self) -> hexgrid.AxialCoord | None:
        """The target's position, as seen directly by the robot."""
        target = self.known_target
        if not target:
            return None
        if hexgrid.distance(self.position, target) <= self.view_radius:
            return target
        return None

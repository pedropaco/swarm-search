"""Simulation settings."""

import dataclasses
import json
from typing import Any, Self

from swarm import shared


@dataclasses.dataclass
class WorldConfig:
    # Number of hex rings around the center cell.
    grid_radius: int = 20
    # Fewest robots an episode may start with.
    min_robots: int = 6
    # Most robots an episode may start with.
    max_robots: int = 8
    # How many cells away each robot can see.
    view_radius: int = 2
    # How many cells away two robots can talk to each other.
    communication_range: int = 2
    # What robots in contact share with each other.
    sharing_mode: shared.SharingMode = shared.SharingMode.INTENT
    # Steps before an episode ends without a catch.
    step_limit: int = 400
    # How the target behaves during an episode.
    target_mode: shared.TargetMode = shared.TargetMode.STATIC
    # A moving target takes one step every this many world steps.
    target_move_every: int = 2
    # Reward the catching robot receives on the step the target is caught.
    catch_reward: float = 3.0
    sighting_reward: float = 0.1
    closing_reward: float = 0.2
    stall_penalty: float = 0.05
    idle_penalty: float = 0.1
    # Reward a robot receives per cell it searches for the first time.
    coverage_reward: float = 0.01
    # Amount subtracted from every robot's reward on every step.
    step_penalty: float = 0.0

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> Self:
        fields: dict[str, Any] = json.loads(text)
        fields["sharing_mode"] = shared.SharingMode(fields["sharing_mode"])
        fields["target_mode"] = shared.TargetMode(fields["target_mode"])
        return cls(**fields)

"""Train the DQN agent on the swarm search environment."""

import argparse
import collections
import csv
import dataclasses
import datetime
import json
import pathlib
import time
from collections.abc import Sequence
from typing import cast

import numpy as np
import torch

from swarm import dqn, hexgrid, observations, shared, world, world_config

TRAINING_SEED_START = 0
TRAINING_SEED_COUNT = 10_000
COMM_RANGES = shared.COMM_RANGES
PROGRESS_EVERY = 50
LOG_COLUMNS: tuple[str, ...] = (
    "episode",
    "communication_range",
    "sharing_mode",
    "num_robots",
    "episode_return",
    "caught",
    "steps",
    "epsilon",
    "loss",
    "world_steps",
    "max_target_distance",
)


@dataclasses.dataclass
class CurriculumSettings:
    stages: Sequence[int]
    thresholds: Sequence[float]
    max_episodes: int | None = None
    window: int = 50
    step_factor: int = 5


class _Curriculum:
    """A schedule that starts the target near the robots and moves it out.

    Each stage sets a maximum distance between the target and the nearest
    robot. The schedule moves to the next stage once the catch rate over the
    most recent episodes reaches the stage's threshold, or once the stage has
    run for settings.max_episodes. A catch only counts if it took at most
    settings.step_factor steps per cell of the stage's distance.

    After the last stage, the target can spawn anywhere.
    """

    def __init__(self, settings: CurriculumSettings) -> None:
        self._stages = list(settings.stages)
        self._thresholds = list(settings.thresholds)
        self._max_episodes = settings.max_episodes
        self._step_factor = settings.step_factor
        self._window = settings.window
        self._stage = 0
        self._stage_episodes = 0
        self._recent: collections.deque[bool] = collections.deque(
            maxlen=settings.window
        )

    def max_target_distance(self) -> int | None:
        """Return how far from the nearest robot the target may spawn."""
        if self._stage < len(self._stages):
            return self._stages[self._stage]
        return None

    def record(self, caught: bool, steps: int) -> None:
        """Record an episode's outcome and move on if the stage is finished."""
        max_distance = self.max_target_distance()
        if max_distance is None:
            return
        budget = self._step_factor * max_distance
        self._recent.append(caught and steps <= budget)
        self._stage_episodes += 1
        if self._is_capped() or self._is_passed():
            self._stage += 1
            self._stage_episodes = 0
            self._recent.clear()

    def _is_capped(self) -> bool:
        if self._max_episodes is None:
            return False
        return self._stage_episodes >= self._max_episodes

    def _is_passed(self) -> bool:
        if len(self._recent) < self._window:
            return False
        return bool(np.mean(self._recent) >= self._thresholds[self._stage])


@dataclasses.dataclass
class TrainingSettings:
    episodes: int = 5_000
    num_robots: int | None = None
    seed: int = 0
    ranges: Sequence[int] = COMM_RANGES
    modes: Sequence[shared.SharingMode] = tuple(shared.SharingMode)
    grid_radius: int = world_config.WorldConfig().grid_radius
    device: str = "cpu"
    agent: dqn.AgentConfig = dataclasses.field(default_factory=dqn.AgentConfig)
    curriculum: CurriculumSettings | None = None
    progress_every: int = PROGRESS_EVERY
    vector_width: int = 0


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5_000)
    parser.add_argument("--epsilon-decay-steps", type=int, default=500_000)
    parser.add_argument("--no-double", action="store_true")
    parser.add_argument("--vector", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--curriculum", default="")
    parser.add_argument("--curriculum-threshold", default="0.8")
    parser.add_argument("--curriculum-max-episodes", type=int, default=None)
    return parser.parse_args()


def _stage_thresholds(text: str, stage_count: int) -> list[float]:
    values = [float(value) for value in text.split(",")]
    if len(values) == 1:
        return values * stage_count
    if len(values) != stage_count:
        raise ValueError(
            f"{len(values)} thresholds for {stage_count} curriculum stages"
        )
    return values


def _settings(arguments: argparse.Namespace) -> TrainingSettings:
    agent = dqn.AgentConfig(
        epsilon_decay_steps=arguments.epsilon_decay_steps,
        double_dqn=not arguments.no_double,
    )
    curriculum = None
    if arguments.curriculum:
        stages = [int(value) for value in arguments.curriculum.split(",")]
        curriculum = CurriculumSettings(
            stages=stages,
            thresholds=_stage_thresholds(
                arguments.curriculum_threshold, len(stages)
            ),
            max_episodes=arguments.curriculum_max_episodes,
        )
    return TrainingSettings(
        episodes=arguments.episodes,
        seed=arguments.seed,
        device=arguments.device,
        agent=agent,
        curriculum=curriculum,
        vector_width=observations.VECTOR_WIDTH if arguments.vector else 0,
    )


def _write_config(settings: TrainingSettings, out: pathlib.Path) -> None:
    record = dataclasses.asdict(settings)
    record["modes"] = [str(mode) for mode in settings.modes]
    record["date"] = datetime.datetime.now().isoformat(timespec="seconds")
    (out / "config.json").write_text(json.dumps(record, indent=2))


def _run_episode(
    agent: dqn.Agent,
    settings: TrainingSettings,
    grid: hexgrid.HexGrid,
    episode: int,
    rng: np.random.Generator,
    max_target_distance: int | None,
) -> dict[str, object]:
    config = world_config.WorldConfig(
        grid_radius=settings.grid_radius,
        communication_range=int(rng.choice(settings.ranges)),
        sharing_mode=settings.modes[int(rng.integers(len(settings.modes)))],
    )
    sim = world.World(config, grid)
    seed = TRAINING_SEED_START + episode % TRAINING_SEED_COUNT
    views = sim.start(
        seed,
        num_robots=settings.num_robots,
        max_target_distance=max_target_distance,
    )
    episode_return = 0.0
    losses = []
    while True:
        actions = agent.act(views, rng)
        moves = [dqn.ACTIONS[action] for action in actions]
        next_views, rewards, done, info = sim.step(moves)
        agent.observe(views, actions, rewards, next_views, info.caught)
        episode_return += float(rewards.sum())
        if agent.should_train():
            losses.append(agent.train_step(rng))
        views = next_views
        if done:
            break
    return {
        "episode": episode,
        "communication_range": config.communication_range,
        "sharing_mode": str(config.sharing_mode),
        "num_robots": sim.num_robots,
        "episode_return": round(episode_return, 4),
        "caught": info.caught,
        "steps": info.step,
        "epsilon": round(agent.epsilon(), 4),
        "loss": round(float(np.mean(losses)), 6) if losses else "",
        "world_steps": agent.world_steps,
        "max_target_distance": (
            "" if max_target_distance is None else max_target_distance
        ),
    }


def _progress_line(
    block: Sequence[dict[str, object]], episode: int, elapsed: float
) -> str:
    caught = [bool(record["caught"]) for record in block]
    steps = [
        float(cast(int, record["steps"]))
        for record in block
        if record["caught"]
    ]
    losses = [
        float(cast(float, record["loss"]))
        for record in block
        if record["loss"] != ""
    ]
    epsilon = float(cast(float, block[-1]["epsilon"]))
    return (
        f"episode {episode:>5}  caught {np.mean(caught):4.0%}  "
        f"steps {_mean(steps):5.1f}  loss {_mean(losses):.4f}  "
        f"eps {epsilon:.3f}  {elapsed:4.0f}s"
    )


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def train(settings: TrainingSettings, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write_config(settings, out)
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    grid = hexgrid.HexGrid(settings.grid_radius)
    agent = dqn.Agent(
        settings.agent,
        grid.size,
        torch.device(settings.device),
        settings.vector_width,
    )
    curriculum = None
    if settings.curriculum:
        curriculum = _Curriculum(settings.curriculum)
    with (out / "log.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        started = time.perf_counter()
        block: list[dict[str, object]] = []
        for episode in range(settings.episodes):
            max_target_distance = None
            if curriculum:
                max_target_distance = curriculum.max_target_distance()
            record = _run_episode(
                agent, settings, grid, episode, rng, max_target_distance
            )
            if curriculum:
                curriculum.record(
                    bool(record["caught"]), cast(int, record["steps"])
                )
            writer.writerow(record)
            handle.flush()
            block.append(record)
            if (episode + 1) % settings.progress_every == 0:
                elapsed = time.perf_counter() - started
                print(_progress_line(block, episode + 1, elapsed), flush=True)
                block.clear()
    torch.save(agent.online_network.state_dict(), out / "final.pt")


def main() -> None:
    torch.set_num_threads(1)
    arguments = _parse_arguments()
    settings = _settings(arguments)
    train(settings, arguments.out)


if __name__ == "__main__":
    main()

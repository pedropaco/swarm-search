"""Deep Q-learning for swarm search.

QNetwork is the DQN, Agent trains it, ReplayBuffer feeds it, and DQNPolicy
plays a trained one as a Strategy.
"""

import dataclasses
import pathlib
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch
from torch import nn

from swarm import hexgrid, observations

ACTIONS = tuple(hexgrid.Move)
OBSERVATION_CHANNELS = len(observations.Channel)
_VECTOR_HIDDEN = 32


class _HexConv2d(nn.Module):
    """A convolution that mixes a cell with only its six hex neighbours.

    A 3 x 3 window holds a cell and its eight square neighbours, but only six
    of them are hex neighbours. The two corners at (-1, -1) and (+1, +1) in
    axial offsets are two hex steps away, so every kernel zeros them.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        mask = torch.ones(3, 3)
        mask[0, 0] = 0.0
        mask[2, 2] = 0.0
        self.hex_mask: torch.Tensor
        self.register_buffer("hex_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv.weight * self.hex_mask
        return nn.functional.conv2d(x, weight, self.conv.bias, 1, 1)


class QNetwork(nn.Module):
    """Map one robot's observation to a Q-value per move.

    The input is the observation's channel stack, one channel per
    `observations.Channel`, over the axial (q, r) array of the arena.
    Tensor shapes below are (batch, channels, height, width) for
    the default grid radius of 20, which gives a 41 x 41 array:

        input   (B,  7, 41, 41)
        conv1   (B, 32, 41, 41)  3 x 3 hex-masked, stride 1
        conv2   (B, 64, 21, 21)  3 x 3, stride 2
        conv3   (B, 64, 11, 11)  3 x 3, stride 2
        pool    (B, 64,  5,  5)  3 x 3 average pool, stride 2
        flatten (B, 1600)
        fc1     (B, 256)
        fc2     (B, 7)           one Q-value per `hexgrid.Move`

    Args:
        size: Side of the square axial array, 2 * radius + 1.
    """

    def __init__(self, size: int, vector_width: int = 0) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _HexConv2d(OBSERVATION_CHANNELS, 32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(3, stride=2),
            nn.Flatten(),
        )

        # Measure width by passing a zero tensor through the stack,
        # so a different grid radius changes the first linear layer to match.
        with torch.no_grad():
            probe = torch.zeros(1, OBSERVATION_CHANNELS, size, size)
            width = self.features(probe).shape[1]

        self.vector_features = nn.Sequential()
        if vector_width:
            self.vector_features = nn.Sequential(
                nn.Linear(vector_width, _VECTOR_HIDDEN),
                nn.ReLU(),
            )
            width += _VECTOR_HIDDEN

        self.head = nn.Sequential(
            # 64 maps x 5 x 5 = 1600 features in at radius 20, 256 hidden units.
            nn.Linear(width, 256),
            nn.ReLU(),
            # One output per move, including staying put.
            nn.Linear(256, len(ACTIONS)),
        )

    def forward(self, x: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        """Return Q-values of shape (batch, 7) for a (B, 7, H, W) input."""
        features = self.features(x)
        if self.vector_features:
            features = torch.cat((features, self.vector_features(vector)), 1)
        return self.head(features)


@dataclasses.dataclass
class Batch:
    """Past moves drawn from the ReplayBuffer for one training step."""

    # Row i of every field is the same move.
    # The views the moves were picked from.
    observations: torch.Tensor
    vectors: torch.Tensor
    # The moves picked, as indices into ACTIONS.
    actions: torch.Tensor
    # What each move earned.
    rewards: torch.Tensor
    # The views after those moves.
    next_observations: torch.Tensor
    next_vectors: torch.Tensor
    # 1.0 for rows where the episode ended, so nothing bootstraps past them.
    dones: torch.Tensor

    def to(self, device: torch.device) -> Self:
        return type(self)(
            observations=self.observations.to(device),
            vectors=self.vectors.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            next_observations=self.next_observations.to(device),
            next_vectors=self.next_vectors.to(device),
            dones=self.dones.to(device),
        )


class ReplayBuffer:
    """The agent's memory of past moves, which training samples from.

    Rows are overwritten oldest-first once capacity is reached. A batch only
    draws from rows already written, and can draw the same row twice.

    Args:
        capacity: How many moves to keep.
        size: Side of the square axial array, 2 * radius + 1.
    """

    def __init__(self, capacity: int, size: int) -> None:
        shape = (capacity, OBSERVATION_CHANNELS, size, size)
        self._observations = np.zeros(shape, dtype=np.uint8)
        self._next_observations = np.zeros(shape, dtype=np.uint8)
        vector_shape = (capacity, observations.VECTOR_WIDTH)
        self._vectors = np.zeros(vector_shape, dtype=np.float32)
        self._next_vectors = np.zeros(vector_shape, dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)
        self._capacity = capacity
        self._next = 0
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def push(
        self,
        observation: observations.ChannelArray,
        vector: observations.ChannelArray,
        action: int,
        reward: float,
        next_observation: observations.ChannelArray,
        next_vector: observations.ChannelArray,
        done: bool,
    ) -> None:
        index = self._next
        self._observations[index] = observation
        self._next_observations[index] = next_observation
        self._vectors[index] = vector
        self._next_vectors[index] = next_vector
        self._actions[index] = action
        self._rewards[index] = reward
        self._dones[index] = done
        self._next = (index + 1) % self._capacity
        self._count = min(self._count + 1, self._capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Batch:
        indices = rng.integers(self._count, size=batch_size)
        return Batch(
            observations=torch.from_numpy(
                self._observations[indices].astype(np.float32)
            ),
            vectors=torch.from_numpy(self._vectors[indices]),
            actions=torch.from_numpy(self._actions[indices]),
            rewards=torch.from_numpy(self._rewards[indices]),
            next_observations=torch.from_numpy(
                self._next_observations[indices].astype(np.float32)
            ),
            next_vectors=torch.from_numpy(self._next_vectors[indices]),
            dones=torch.from_numpy(self._dones[indices]),
        )


@dataclasses.dataclass
class AgentConfig:
    gamma: float = 0.99
    learning_rate: float = 1e-4
    batch_size: int = 64
    buffer_size: int = 100_000
    train_every: int = 4
    target_update_every: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 500_000
    gradient_clip: float = 10.0
    double_dqn: bool = True


class Agent:
    """The DQN under training, plus the memory and exploration that train it.

    Every robot is scored by the same online network. The target network is
    a snapshot of it, refreshed every target_update_every updates, and is
    where the next-step value in the training target comes from.

    Attributes:
        config: The hyperparameters this agent was built with.
        device: Where the networks and batches live.
        online_network: The network being trained. It chooses the robots'
            moves, except where epsilon overrides it at random.
        target_network: The snapshot that values the next step. Kept in eval
            mode and never handed to the optimizer.
        optimizer: Adam over the online network's parameters.
        buffer: The past moves available to train on.
        world_steps: How many world steps have been observed.
        updates: How many gradient steps have run.
    """

    def __init__(
        self,
        config: AgentConfig,
        size: int,
        device: torch.device | None = None,
        vector_width: int = 0,
    ) -> None:
        self.config = config
        self.device = device or torch.device("cpu")
        self.online_network = QNetwork(size, vector_width).to(self.device)
        self.target_network = QNetwork(size, vector_width).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), lr=config.learning_rate
        )
        self.buffer = ReplayBuffer(config.buffer_size, size)
        self.world_steps = 0
        self.updates = 0

    def epsilon(self) -> float:
        fraction = min(self.world_steps / self.config.epsilon_decay_steps, 1.0)
        start, end = self.config.epsilon_start, self.config.epsilon_end
        return start + fraction * (end - start)

    def act(
        self,
        views: observations.ObservationsArray,
        rng: np.random.Generator,
    ) -> list[int]:
        stacked = np.stack([view.to_array() for view in views])
        vectors = np.stack([view.to_vector() for view in views])
        with torch.no_grad():
            q_values = self.online_network(
                torch.from_numpy(stacked).to(self.device),
                torch.from_numpy(vectors).to(self.device),
            )
        greedy = q_values.argmax(dim=1).tolist()
        epsilon = self.epsilon()
        chosen = []
        for action in greedy:
            if rng.random() < epsilon:
                chosen.append(int(rng.integers(len(ACTIONS))))
            else:
                chosen.append(int(action))
        return chosen

    def observe(
        self,
        views: observations.ObservationsArray,
        actions: Sequence[int],
        rewards: np.ndarray,
        next_views: observations.ObservationsArray,
        done: bool,
    ) -> None:
        for index, view in enumerate(views):
            self.buffer.push(
                view.to_array(),
                view.to_vector(),
                actions[index],
                float(rewards[index]),
                next_views[index].to_array(),
                next_views[index].to_vector(),
                done,
            )
        self.world_steps += 1

    def should_train(self) -> bool:
        if len(self.buffer) < self.config.batch_size:
            return False
        return self.world_steps % self.config.train_every == 0

    def train_step(self, rng: np.random.Generator) -> float:
        batch = self.buffer.sample(self.config.batch_size, rng).to(self.device)
        q_values = self.online_network(batch.observations, batch.vectors)
        chosen = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self._next_q(batch.next_observations, batch.next_vectors)
            expected = batch.rewards + self.config.gamma * next_q * (
                1.0 - batch.dones
            )
        loss = nn.functional.smooth_l1_loss(chosen, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.online_network.parameters(), self.config.gradient_clip
        )
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_update_every == 0:
            self.target_network.load_state_dict(
                self.online_network.state_dict()
            )
        return float(loss.item())

    def _next_q(
        self, next_observations: torch.Tensor, next_vectors: torch.Tensor
    ) -> torch.Tensor:
        """Value each next observation for the training target.

        Double DQN has the online network pick the best next move and the
        target network value it. Plain DQN lets the target network do both.

        Returns:
            One value per row of next_observations.
        """
        target_q = self.target_network(next_observations, next_vectors)
        if not self.config.double_dqn:
            return target_q.max(dim=1).values
        best = self.online_network(next_observations, next_vectors).argmax(
            dim=1, keepdim=True
        )
        return target_q.gather(1, best).squeeze(1)


class DQNPolicy:
    """A Strategy that asks a trained QNetwork which way to move.

    Args:
        weights_path: A QNetwork state dict.
        size: Side of the square axial array, 2 * radius + 1.
    """

    name = "dqn"

    def __init__(self, weights_path: pathlib.Path, size: int) -> None:
        state = torch.load(
            weights_path, weights_only=True, map_location=torch.device("cpu")
        )
        branch = state.get("vector_features.0.weight")
        vector_width = 0 if branch is None else int(branch.shape[1])
        self.network = QNetwork(size, vector_width)
        self.network.load_state_dict(state)
        self.network.eval()

    def decide(
        self, observation: observations.Observation, rng: np.random.Generator
    ) -> hexgrid.Move:
        """Where to go?"""
        array = observation.to_array()[np.newaxis]
        vector = observation.to_vector()[np.newaxis]
        with torch.no_grad():
            q_values = self.network(
                torch.from_numpy(array), torch.from_numpy(vector)
            )
        return ACTIONS[int(q_values.argmax())]

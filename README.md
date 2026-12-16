# Swarm Search: Simulate Robots Finding Targets

Peter Pak, CSCI E-89 Deep Learning, Fall 2026, final project, Topic 55.

A swarm of 6–8 simulated robots searches a hexagonal arena for one
hidden target. Each robot sees a few cells around itself and shares what
it has searched with teammates inside its communication range. The
project compares three rule-based search strategies with a Deep
Q-Network trained on the same task, and measures how much sharing helps
each of them. Everything is simulated, and there is no external dataset.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```
uv sync
uv run jupyter notebook
```

Open `notebooks/SwarmSearch_PakPeter.ipynb` and choose Restart & Run
All. The notebook loads the saved weights and the saved evaluation
results, renders the animations, and in section 4 trains a small model
live on a reduced arena, which takes about two minutes on an
Apple-silicon Mac and several times longer on CPU. The whole run takes
about three minutes on the Mac. This command exports it to HTML.

```
uv run jupyter nbconvert --to html notebooks/SwarmSearch_PakPeter.ipynb
```

These commands run the tests and the linters.

```
uv run pytest
uv run ruff check .
uv run pyright
```

## Reproducing the results

Training takes about 24 minutes on an Apple-silicon GPU and several hours on
a CPU. Leave out `--device mps` to use the CPU.

```
uv run python runners/train_dqn.py --episodes 5000 --seed 2 --device mps --epsilon-decay-steps 150000 --curriculum 2,3,5,8,12 --curriculum-max-episodes 200 --curriculum-threshold 0.8,0.5,0.5,0.5,0.5 --out working/dqn
```

This writes `final.pt`, `log.csv` and `config.json` into `working/dqn/`. The
files `weights/dqn.pt` and `results/train_log.csv` are the `final.pt` and
`log.csv` of this run. Double DQN is the default, and `--no-double` trains
the plain variant.

Evaluation takes about 2.5 minutes with 16 workers on an M-series Mac.

```
uv run python runners/run_matrix.py --weights weights/dqn.pt --target-mode static,moving --out results/eval.csv --sample data/sample_episodes.csv
```

This runs every strategy for 200 episodes on test seeds 30,000 to 30,199,
at every communication range in both sharing modes, with a static and
a moving target, and writes the results CSV and 20 episodes of robot
positions. `--workers` defaults to the CPU count. `--ranges`, `--modes`,
`--episodes` and `--seed-start` narrow the matrix for a quick check.

Training episodes use seeds 0 to 4,999. Tuning choices were checked on seeds
10,000 to 10,199 and 20,000 to 20,049. The test seeds 30,000 to 30,199 were
used only for the final evaluation. A seed
fixes the swarm size, the robots' starting cells and the target's cell.

## Design

The arena is a hexagon of radius 20 made of hex cells, 1,261 in all, with
no obstacles. Each episode has 6 to 8 robots and one hidden target placed
outside every robot's starting view. On each step the robots move one at a
time in a random order, each to one of six neighboring cells, or stay where
they are. Two robots never share a cell. A robot sees every cell within two
steps. The episode ends when a robot steps onto the target, or after 400
steps. In the moving target version, used only for evaluation, the target
takes a random step every second turn.

### Sharing

Robots within communication range of each other are in contact, and any
chain of robots in contact forms a group that shares in the same step. The
ranges tested are 0, 1, 2, 3, 5, 10 and 40 cells. Range 0 means no sharing
and range 40 covers the whole arena.

There are two sharing modes. In `intent` mode, robots share their
positions, the cells they came from and the cells they are heading to. In
`maps` mode they also share the cells they have searched. Merged maps stay
with a robot after its group splits. Target sightings are passed on only
when the target moves.

### Strategies

| Strategy | How a robot moves | Uses shared information |
|---|---|---|
| Random walk | To a random neighboring cell | No |
| Spacing | Away from teammates in view and away from the rim | No |
| Nearest unsearched | Toward the closest cell not on its map, skipping cells a teammate is heading for | Yes |
| DQN | The move its network scores highest | Yes |

The first three step toward the target once they see it themselves. The DQN
has to learn that from its rewards. The spacing strategy adapts the
`area_coverage` behavior of
[pyswarming](https://github.com/mrsonandrade/pyswarming) to the hex grid.
The code is in `swarm/behaviors.py`.

### The network

The learned strategy is a Double DQN in PyTorch. Every robot runs the same
small convolutional network on its own observation, a stack of seven
41 × 41 channels. They hold the searched cells the robot knows about, its
own position, known teammates, the target, where teammates came from, where
they are heading, and the shape of the arena. The target channel is 3 at
the target's cell and drops by one with each step away from it.

Each training episode draws a random communication range and sharing mode.
A curriculum first places the target within 2 cells of a robot, then
within 3, 5, 8 and 12, and then anywhere.

| Event | Reward |
|---|---|
| Catching the target | +3.0 |
| Seeing the target for the first time | +0.1 |
| Each cell new to the robot's own map | +0.01 |
| Each step closer to a known target | +0.2 |
| Each step away from a known target | −0.2 |
| Ending a step at the same distance from a known target | −0.05 |
| Ending a step on the same cell | −0.1 |

Each robot is rewarded only for what it saw or did itself. There is no
penalty per step, because a discount factor of 0.99 already makes an early
catch worth more than a late one.

## Layout

- `swarm/` – the package: `hexgrid` (axial coordinates, distances, the arena mask), `world_config` and `shared` (settings, communication ranges, sharing and target modes), `world` (the environment: views, searched maps, groups and sharing, rewards), `observations` (the per-robot channels and what a robot knows), `behaviors` (the pyswarming behaviors on the hex grid) and `strategies` (the three rule-based strategies), `dqn` (network, replay buffer, Double DQN agent and the greedy policy), `sim_runner` (episode loop and CSV writing)
- `nblib/` – notebook helpers: `animate` (frame recording and GIFs) and `charts` (the figures and the results table)
- `runners/` – `train_dqn.py` (training), `run_matrix.py` (the evaluation matrix), `render_demo.py` (one episode as a GIF, for checking the renderer)
- `tests/` – unit tests
- `notebooks/` – the submitted notebook
- `weights/` – `dqn.pt`, the trained network
- `results/` – `eval.csv` (the evaluation matrix) and `train_log.csv` (one row per training episode)
- `data/` – `sample_episodes.csv`, robot and target positions for 20 nearest-unsearched episodes
- `visualizations/` – the figures and animations the notebook writes

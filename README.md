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

## Addendum: a second input to the network

The tag `v1.1-multi-input-network` gives the Q-network a feature vector
alongside the channel stack. Everything above this section describes the
submitted version, which the tag `v1.0-final` still holds unchanged.

### What was added

Each robot's observation now carries 24 scalar features as well as its
seven 41 × 41 channels:

| Count | Features |
|---|---|
| 6 | the target: whether it is known, its offset in q and r, its distance, and the cosine and sine of its bearing |
| 3 | the robot's own position in the arena and how much room it has before the rim |
| 12 | the three nearest known teammates: whether the slot is filled, the offset in q and r, and the distance |
| 2 | how many teammates the robot knows of, and how many are in view |
| 1 | the elapsed fraction of the step limit |

They pass through a 32-unit hidden layer and are concatenated with the
1,600 flattened convolution features, so the shared head takes 1,632
inputs instead of 1,600. Offsets and distances are divided by the arena's
width and positions by its radius, keeping every feature within about ±1.
Bearings come from converting the axial offset to planar coordinates
first, because the axial basis vectors are 60° apart and `(dq, dr)` is
not a direction.

The channel stack already holds most of this, but spatially: the
convolution stack has a composite stride of 8 and a receptive field of
17 × 17 cells, so the head had to recover the target's direction and
distance from a heavily downsampled map. The vector hands them over
directly. The elapsed fraction of the step limit is the one feature that
appears nowhere in the channels.

### Training with it

`--vector` turns the branch on. It is off by default, which leaves the
architecture identical to `v1.0-final`, so `weights/dqn.pt` still loads.
With the branch off, the vector is still built and passed in, and ignored.
The run below is the submitted training command with the flag added, and
takes about 25 minutes on an Apple-silicon GPU.

```
uv run python runners/train_dqn.py --vector --episodes 5000 --seed 2 --device mps --epsilon-decay-steps 150000 --curriculum 2,3,5,8,12 --curriculum-max-episodes 200 --curriculum-threshold 0.8,0.5,0.5,0.5,0.5 --out working/vector
```

### Results

Both arms were scored by `run_matrix.py` on the same test seeds as the
submission, 30,000 to 30,199, across all seven communication ranges in
both sharing modes with a static and a moving target: 5,600 episodes per
arm. The baseline arm is `weights/dqn.pt` itself, and its numbers
reproduce `results/eval.csv` to six decimals, which is what confirms the
two runs are comparable.

| Range | Sharing | Baseline | Vector | Change |
|---|---|---|---|---|
| 0 | intent | 97.50% | 98.75% | +1.25 |
| 0 | maps | 97.50% | 98.75% | +1.25 |
| 1 | intent | 97.50% | 98.75% | +1.25 |
| 1 | maps | 95.25% | 98.00% | +2.75 |
| 2 | intent | 98.00% | 98.75% | +0.75 |
| 2 | maps | 92.50% | 97.75% | +5.25 |
| 3 | intent | 96.75% | 98.75% | +2.00 |
| 3 | maps | 92.50% | 95.00% | +2.50 |
| 5 | intent | 97.25% | 98.50% | +1.25 |
| 5 | maps | 87.00% | 96.25% | +9.25 |
| 10 | intent | 98.50% | 99.50% | +1.00 |
| 10 | maps | 87.75% | 96.75% | +9.00 |
| 40 | intent | 98.75% | 99.50% | +0.75 |
| 40 | maps | 87.25% | 99.25% | +12.00 |
| **all** | | **94.57%** | **98.16%** | **+3.59** |

Nearly all of the gain is in the shared-map cells, which is exactly where
the submitted model was weakest: at range 40 with maps shared it went from
87.25% to 99.25%. The intent cells, already near 98%, move by about a
point. Repeating the training on seeds 1 and 3 gives 98.04% and 98.09%
overall, so the result is not one lucky initialisation.

Two things the branch does not fix. Episodes that end in a catch take
longer — 50.3 steps against the baseline's 40.9, and 44.2 and 54.9 for the
other two seeds, so the slowdown is clear in direction and poorly
determined in size. And `nearest_unsearched`, the best rule-based
strategy, still catches the target more often than either arm, 99.9% of
the time.

These numbers come from the same test seeds the submission reserved for
its final evaluation, and the decision to try a feature vector was made
after seeing the submitted model's weakness on them, so they measure the
change rather than estimating fresh held-out performance.

### Added files

- `results/matrix_ab.csv` – the A/B above, 11,200 episodes. Same columns as `results/eval.csv` plus `arm`, which is `baseline` for `weights/dqn.pt` and `vector` for the branch trained on seed 2.
- `results/matrix_vector_seeds.csv` – the same matrix for the branch trained on seeds 1 and 3, 11,200 episodes, with `arm` as `vector_seed1` and `vector_seed3`.

The trained vector weights themselves are not in the repository.
`weights/dqn.pt` and `results/eval.csv` are still the submission's, and
describe the network without the branch.

## Addendum: the nearest unsearched cell

The tag `v1.2-frontier_seeker` adds six features to the vector introduced
by `v1.1-multi-input-network`, pointing each robot at the nearest cell it
does not know to have been searched. The vector is 30 features wide
instead of 24; nothing else about the network changes.

### What was added

| Count | Features |
|---|---|
| 6 | the nearest unsearched cell: whether one exists, its offset in q and r, its distance, and the cosine and sine of its bearing |

Normalisation follows the rest of the vector: offsets and the distance are
divided by the arena's width, and the bearing comes from the planar form of
the axial offset. The present flag is zero when the robot believes the
whole arena has been searched, which leaves the other five features at zero
and so contributes nothing to any pre-activation.

Several cells are usually tied for nearest, and the offset and bearing are
taken from their centroid rather than from an arbitrary one of them. Taking
the first in array order would bake in a bias toward low q and low r. The
centroid is uninformative early in an episode, when unsearched cells ring
the robot and the tie cancels to a zero bearing, and sharp late in one,
when a single pocket is left and the arc spanning it is narrow.

The channel stack already holds this. `Channel.SEARCHED` is exactly the
map the feature is derived from, so nothing new is being observed — the
difference is that the nearest-cell reduction is computed outside the
network rather than being left to the convolution stack, whose composite
stride of 8 and 17 × 17 receptive field make it an awkward thing to read
off a 41 × 41 map.

### Training with it

The command is the one from the previous addendum with a different output
directory, and takes about 21 minutes on an Apple-silicon GPU.

```
uv run python runners/train_dqn.py --vector --episodes 5000 --seed 2 --device mps --epsilon-decay-steps 150000 --curriculum 2,3,5,8,12 --curriculum-max-episodes 200 --curriculum-threshold 0.8,0.5,0.5,0.5,0.5 --out working/frontier
```

With `--vector` off the vector is still built and still ignored, so
`weights/dqn.pt` loads against this version unchanged.

### Results

Scored by `run_matrix.py` on the same test seeds as the submission, 30,000
to 30,199, across all seven communication ranges in both sharing modes with
a static and a moving target: 5,600 episodes per arm. The comparison arm is
the seed-2 vector branch of `v1.1-multi-input-network`, read from
`results/matrix_ab.csv`.

| Range | Sharing | Vector | Frontier | Change |
|---|---|---|---|---|
| 0 | intent | 98.75% | 99.50% | +0.75 |
| 0 | maps | 98.75% | 99.50% | +0.75 |
| 1 | intent | 98.75% | 99.50% | +0.75 |
| 1 | maps | 98.00% | 99.75% | +1.75 |
| 2 | intent | 98.75% | 99.50% | +0.75 |
| 2 | maps | 97.75% | 99.50% | +1.75 |
| 3 | intent | 98.75% | 99.75% | +1.00 |
| 3 | maps | 95.00% | 99.75% | +4.75 |
| 5 | intent | 98.50% | 99.75% | +1.25 |
| 5 | maps | 96.25% | 99.25% | +3.00 |
| 10 | intent | 99.50% | 100.00% | +0.50 |
| 10 | maps | 96.75% | 99.75% | +3.00 |
| 40 | intent | 99.50% | 100.00% | +0.50 |
| 40 | maps | 99.25% | 99.50% | +0.25 |
| **all** | | **98.16%** | **99.64%** | **+1.48** |

Misses fall from 103 episodes to 20, and the two arms fail on disjoint
sets: no episode is missed by both. Split by target mode, the gain is
almost entirely in the static-target runs.

| Target | Sharing | Vector | Frontier | Change |
|---|---|---|---|---|
| static | maps | 96.00% | 99.64% | +3.64 |
| static | intent | 98.00% | 99.79% | +1.79 |
| moving | maps | 98.79% | 99.50% | +0.71 |
| moving | intent | 99.86% | 99.64% | -0.21 |

That split is what the feature predicts. A moving target eventually walks
into somebody's view whatever the swarm does, so knowing where nobody has
looked is worth little; against a static target it is the only thing that
finds it.

Episodes both arms catch take 48.4 steps against 50.2, over the 5,477 such
episodes, so the slowdown reported in the previous addendum narrows but
does not close: the submitted model's 40.9 steps is still faster than
either. The 20 remaining misses are all step-limit timeouts at 95.4% mean
coverage, the same failure as before and about five times rarer.

`nearest_unsearched` still catches the target more often than any of the
three network arms, 99.93% against 99.64%, and its margin is entirely in
the tail: 4 timeouts against 20, and 19 episodes over 200 steps against
151. The rule sweeps systematically and the network does not.

### Added files

- `results/matrix_frontier30.csv` – the frontier arm above, 5,600 episodes. Same columns as `results/eval.csv` plus `arm`, which is `frontier30`.

As with the previous addendum, the trained weights are not in the
repository, and `weights/dqn.pt` and `results/eval.csv` remain the
submission's.

## Addendum: the nearest cell this robot is closest to

The tag `v1.3-homesteader` adds six features to the vector of
`v1.2-frontier_seeker`, pointing each robot at the nearest unsearched cell
that it is closer to than every teammate it knows about. The vector is 36
features wide instead of 30; nothing else about the network changes.

### What was added

| Count | Features |
|---|---|
| 6 | the nearest unsearched cell this robot is strictly closer to than every known teammate: whether one exists, its offset in q and r, its distance, and the cosine and sine of its bearing |

Normalisation and the centroid rule are those of the previous addendum.
The cells a robot is closest to form its region of the Voronoi partition
of the unsearched area among the robots it knows about, the partition
that coverage control uses to divide a region among sensors (Cortés,
Martínez, Karatas and Bullo, *Coverage control for mobile sensing
networks*, IEEE Transactions on Robotics and Automation, 2004). The
hand-coded `nearest_unsearched` rule divides the work the same way, but
through declared headings rather than distances.

A cell two robots are equally close to belongs to neither. Measured on
random rollouts with eight robots, that leaves about 9% of the team's
unsearched cells unclaimed at communication range 40 and almost none at
range 10 or below, because at short range a robot knows so few teammates
that nearly every cell is claimed by two or more of them whichever way
ties are broken. A robot that knows no teammates owns every unsearched
cell, and the six features repeat the six frontier features.

### Training with it

The command is the one from the previous addenda with a different output
directory, and takes about 22 minutes on an Apple-silicon GPU.

```
uv run python runners/train_dqn.py --vector --episodes 5000 --seed 2 --device mps --epsilon-decay-steps 150000 --curriculum 2,3,5,8,12 --curriculum-max-episodes 200 --curriculum-threshold 0.8,0.5,0.5,0.5,0.5 --out working/homesteader
```

With `--vector` off the vector is still built and still ignored, so
`weights/dqn.pt` loads against this version unchanged.

### Results

Scored by `run_matrix.py` on the same 5,600 episodes per arm as the
previous addendum. The comparison arm is the frontier arm of
`v1.2-frontier_seeker`, read from `results/matrix_frontier30.csv`.

| Range | Sharing | Frontier | Homesteader | Change |
|---|---|---|---|---|
| 0 | intent | 99.50% | 100.00% | +0.50 |
| 0 | maps | 99.50% | 100.00% | +0.50 |
| 1 | intent | 99.50% | 100.00% | +0.50 |
| 1 | maps | 99.75% | 100.00% | +0.25 |
| 2 | intent | 99.50% | 100.00% | +0.50 |
| 2 | maps | 99.50% | 100.00% | +0.50 |
| 3 | intent | 99.75% | 100.00% | +0.25 |
| 3 | maps | 99.75% | 99.50% | -0.25 |
| 5 | intent | 99.75% | 100.00% | +0.25 |
| 5 | maps | 99.25% | 100.00% | +0.75 |
| 10 | intent | 100.00% | 100.00% | 0.00 |
| 10 | maps | 99.75% | 99.75% | 0.00 |
| 40 | intent | 100.00% | 100.00% | 0.00 |
| 40 | maps | 99.50% | 99.25% | -0.25 |
| **all** | | **99.64%** | **99.89%** | **+0.25** |

Misses fall from 20 episodes to 6, again on disjoint sets. All six are
step-limit timeouts against a moving target in which the swarm had seen
the whole arena; no static-target episode is missed.

| Target | Sharing | Frontier | Homesteader | Change |
|---|---|---|---|---|
| static | maps | 99.64% | 100.00% | +0.36 |
| static | intent | 99.79% | 100.00% | +0.21 |
| moving | maps | 99.50% | 99.57% | +0.07 |
| moving | intent | 99.64% | 100.00% | +0.36 |

The larger change is in speed. Episodes both arms catch take 41.4 steps
against 49.1, over the 5,574 such episodes: 44.4 against 53.9 with a
static target and 38.4 against 44.4 with a moving one. The tail shortens
with it, from 151 caught episodes over 200 steps to 60, and the 99th
percentile from 254 steps to 201.

The gain does not behave like de-confliction. It is between 7.0 and 8.3
steps at every communication range, including range 0, where a robot
knows no teammates and the six new features carry nothing the frontier
features did not. If the features worked by dividing the arena among
robots in contact, the gain would be absent at range 0 and largest at
range 40. With one training seed per arm, the difference is consistent
with this training run simply having converged to a better policy, and
a second seed per arm would be needed to separate the two.

Against `nearest_unsearched` the network is, for the first time, ahead
somewhere. The rule still catches more often, 99.93% against 99.89%,
and is faster on average, 39.0 steps against 41.4 over the 5,590
episodes both catch; but the network is faster in 54% of those episodes,
with a median difference of two steps, and is ahead at ranges 10 and 40
(by 1.7 and 3.7 steps) and with eight robots (by 4.2), while behind at
ranges 0 to 3 (by 4.3 to 6.6) and with six or seven. The rule's
remaining margin is the tail: 19 caught episodes over 200 steps against
60, and 4 timeouts against 6.

### Added files

- `results/matrix_homesteader36.csv` – the homesteader arm above, 5,600 episodes. Same columns as `results/eval.csv` plus `arm`, which is `homesteader36`.

As with the previous addenda, the trained weights are not in the
repository, and `weights/dqn.pt` and `results/eval.csv` remain the
submission's.

# The DQN by version

Diagrams of the network, its inputs and its training signal for each
version. Every version keeps the same convolution tower, head, Double
DQN loop and training recipe; each section shows what changed.

- [v1.0-final (baseline)](#v10-final-baseline)
- [v1.1 vector24](#v11-vector24)
- [v1.2 frontier30](#v12-frontier30)
- [v1.3 homesteader36](#v13-homesteader36)
- [v1.4 explorer](#v14-explorer)
- [v1.5 patrolman](#v15-patrolman)

## v1.0-final (baseline)

### Network

```mermaid
flowchart TD
    subgraph OBS["Observation: one robot, 7 x 41 x 41"]
        C0[SEARCHED]
        C1[SELF]
        C2[TEAMMATES]
        C3[TARGET]
        C4[CAME_FROM]
        C5[HEADING]
        C6[IN_BOUNDS]
    end

    OBS --> IN["input (B, 7, 41, 41)"]

    subgraph QNET["QNetwork"]
        IN --> CONV1["conv1: hex-masked 3x3, stride 1<br/>(B, 32, 41, 41)"]
        CONV1 --> R1[ReLU]
        R1 --> CONV2["conv2: 3x3, stride 2<br/>(B, 64, 21, 21)"]
        CONV2 --> R2[ReLU]
        R2 --> CONV3["conv3: 3x3, stride 2<br/>(B, 64, 11, 11)"]
        CONV3 --> R3[ReLU]
        R3 --> POOL["avg pool 3x3, stride 2<br/>(B, 64, 5, 5)"]
        POOL --> FLAT["flatten (B, 1600)"]
        FLAT --> FC1["fc1: 1600 to 256"]
        FC1 --> R4[ReLU]
        R4 --> FC2["fc2: 256 to 7"]
    end

    FC2 --> Q["Q-values, one per hexgrid.Move<br/>6 directions + stay"]
    Q --> EPS{"epsilon-greedy<br/>1.0 to 0.05 over 150k steps"}
    EPS -->|explore| RAND[random move]
    EPS -->|exploit| ARGMAX[argmax move]
```

The first convolution zeros the two corners of its 3 x 3 kernel that are
not hex neighbours in axial coordinates, so it is a six-neighbour
stencil.

### Training loop

```mermaid
flowchart LR
    CUR["Curriculum: target within<br/>2, 3, 5, 8, 12 cells, then anywhere"] --> W
    W[World step<br/>6 to 8 robots, range and<br/>sharing mode drawn per episode] -->|obs, action, reward, next obs, done| RB[(Replay buffer<br/>100,000 transitions)]
    RB -->|batch of 64 every 4 world steps| ON[Online QNetwork]
    ON -->|argmax next action| TG[Target QNetwork]
    TG -->|value of that action| Y["target = r + 0.99 * Q_target<br/>(0 when caught)"]
    ON -->|Q of taken action| L[Huber loss]
    Y --> L
    L -->|Adam 1e-4, grad clip 10| ON
    ON -.->|copy weights every 1,000 updates| TG
```

Double DQN: the online network picks the next action and the target
network values it. 5,000 episodes.

### Reward

```mermaid
flowchart LR
    V[Robot's own view] -->|new cells on its own map x 0.01| R((reward))
    T[Target first seen] -->|+0.1| R
    D[Step closer / away<br/>from a known target] -->|+0.2 / -0.2| R
    S[Same distance to a known target] -->|-0.05| R
    I[Ends the step where it started] -->|-0.1| R
    K[Steps onto the target] -->|+3.0| R
```

## v1.1 vector24

A second input beside the channel stack: a 24-wide feature vector,
encoded by a small branch and concatenated with the convolution
features before the head.

```mermaid
flowchart TD
    CH["channels (B, 7, 41, 41)"] --> TOWER["conv tower, unchanged<br/>(B, 1600)"]
    subgraph VEC["feature vector (B, 24)"]
        V0["0-5 target: offset, distance, bearing"]
        V1["6-8 self: position, room to the rim"]
        V2["9-22 teammates: 7 slots of offset and heading"]
        V3["23 elapsed share of the step limit"]
    end
    VEC --> VB["vector branch: Linear 24 to 32, ReLU"]
    TOWER --> CAT["concat (B, 1632)"]
    VB --> CAT
    CAT --> FC1["fc1: 1632 to 256, ReLU"]
    FC1 --> FC2["fc2: 256 to 7"]
```

## v1.2 frontier30

Six more slots: the nearest cell the robot does not know to be
searched, in the same offset, distance and bearing layout as the target
slots.

```mermaid
flowchart TD
    subgraph VEC["feature vector (B, 30)"]
        V0["0-23 as v1.1"]
        V1["24-29 nearest unsearched cell:<br/>offset, distance, bearing"]
    end
    VEC --> VB["vector branch: Linear 30 to 32, ReLU"]
    CH["channels (B, 7, 41, 41)"] --> TOWER["conv tower (B, 1600)"]
    TOWER --> CAT["concat (B, 1632)"]
    VB --> CAT
    CAT --> HEAD["head: 256, then 7"]
```

## v1.3 homesteader36

Six more slots: the nearest unsearched cell this robot is strictly
closer to than any teammate it knows about.

```mermaid
flowchart TD
    subgraph VEC["feature vector (B, 36)"]
        V0["0-29 as v1.2"]
        V1["30-35 nearest unsearched cell<br/>this robot is closest to:<br/>offset, distance, bearing"]
    end
    VEC --> VB["vector branch: Linear 36 to 32, ReLU"]
    CH["channels (B, 7, 41, 41)"] --> TOWER["conv tower (B, 1600)"]
    TOWER --> CAT["concat (B, 1632)"]
    VB --> CAT
    CAT --> HEAD["head: 256, then 7"]
```

## v1.4 explorer

Same network and inputs as v1.3. Only the coverage term of the reward
changes: a robot is paid for cells no robot on the team had seen before
this step, a cell several robots see at once being split evenly between
them.

```mermaid
flowchart LR
    TM[(Team map:<br/>cells any robot has seen)] --> U["unseen cells in this robot's view"]
    VW["viewers per cell this step"] --> SPLIT["credit = unseen / viewers"]
    U --> SPLIT
    SPLIT -->|sum x 0.01| R((coverage reward))
    N["everything else as v1.0"] --> R
```

## v1.5 patrolman

Built on v1.3. Pie-slice territories: the arena is cut into N equal
angular slices from the origin for N robots. Claims travel with the
maps, and a robot that learns a higher-index teammate holds its slice
yields to the slice of the nearest unsearched unclaimed cell.

```mermaid
flowchart TD
    subgraph CH["channels (B, 8, 41, 41)"]
        C0["0-6 as v1.0"]
        C7["7 TERRITORY: cells of the claimed slice"]
    end
    subgraph VEC["feature vector (B, 52)"]
        V0["0-35 as v1.3"]
        V1["36-43 one per slice:<br/>+1 mine, -1 known taken, 0 free"]
        V2["44-45 own slice bisector: cos, sin"]
        V3["46-51 nearest unsearched cell inside<br/>the own slice: offset, distance, bearing"]
    end
    CH --> TOWER["conv tower, 8 input channels<br/>(B, 1600)"]
    VEC --> VB["vector branch: Linear 52 to 32, ReLU"]
    TOWER --> CAT["concat (B, 1632)"]
    VB --> CAT
    CAT --> HEAD["head: 256, then 7"]
```

```mermaid
flowchart LR
    V["new cells on the robot's own map"] --> IN["inside own slice: x 2.0"]
    V --> OUT["outside: x 1.0"]
    IN -->|x 0.01| R((coverage reward))
    OUT -->|x 0.01| R
```

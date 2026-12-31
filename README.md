# Teaching Humanoid Robots to Stand, Walk and Follow Footsteps with Reinforcement Learning

Three neural-network controllers for simulated humanoid robots, trained from scratch with
**PPO** in the **MuJoCo** physics simulator. No motion capture or hand-written gait: each
robot learns by trial and error from a reward function.

> **Credit.** This is a replication and study of
> [rohanpsingh/LearningHumanoidWalking](https://github.com/rohanpsingh/LearningHumanoidWalking)
> by Rohan P. Singh and co-authors. The training framework, environments and reward design are
> theirs (BSD 2-Clause, see [LICENSE.md](LICENSE.md)). Added here: the trained policies, the
> measurements, the videos and charts, [`scripts/showcase.py`](scripts/showcase.py),
> [`scripts/make_plots.py`](scripts/make_plots.py) and this write-up. The original README is in
> [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

| Stand (Unitree H1) | Walk forward (JVRC-1) | Turn in place (JVRC-1) | Curved footsteps (JVRC-1) |
|:---:|:---:|:---:|:---:|
| ![H1 standing](docs/media/stand_h1.gif) | ![JVRC walking forward](docs/media/walk_forward.gif) | ![JVRC turning](docs/media/walk_turn.gif) | ![JVRC following curved footsteps](docs/media/step_curved.gif) |
| [video](docs/media/stand_h1.mp4) | [video](docs/media/walk_forward.mp4) | [video](docs/media/walk_turn.mp4) | [video](docs/media/step_curved.mp4) |

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Concepts](#concepts-used) ·
[Training](#training) · [Run it yourself](#run-it-yourself) · [Code layout](#code-layout) · [Citation](#citation)

## Results

Each skill was tested for 20 episodes of 10 seconds with the command held fixed. Speeds are
averaged after the first 2 seconds. Raw numbers are in [docs/results](docs/results).

| Skill | Stayed up | Measured behaviour |
|---|:---:|---|
| H1: stand, with small random pushes | 20/20 | Ends 0.05 m from the start |
| JVRC: stand | 20/20 | Ends 0.04 m from the start |
| JVRC: walk forward at 0.15 m/s | 20/20 | Walks at 0.09 m/s |
| JVRC: walk forward at 0.30 m/s | 20/20 | Walks at 0.13 m/s |
| JVRC: walk forward at 0.40 m/s | 20/20 | Walks at 0.14 m/s |
| JVRC: turn at 0.40 rad/s | 20/20 | Turns at 0.13 rad/s |
| JVRC: curved footsteps | 20/20 | Reaches 9.3 of 11.8 planned steps on average |
| JVRC: sideways footsteps | 20/20 | Reaches 12.2 steps |
| JVRC: backward footsteps | 20/20 | Reaches 12.7 steps |
| JVRC: 10 cm stairs up | 18/20 | **Stalls** after 3.4 steps, where the stairs begin |
| JVRC: 10 cm stairs down | 0/20 | **Falls** after 4.2 steps |

Sideways, backward and stair plans have 18-19 steps, more than the robot gets through in
10 seconds even on flat ground.

### What works, and what doesn't

**Balance is solid.** In these tests, no episode on flat ground ended in a fall.

**Walking is slower than commanded.** Asking for more speed barely helps above 0.15 m/s:

<img src="docs/media/speed_tracking.png" alt="Measured speed against commanded speed: 0.09 m/s at 0.15, 0.13 at 0.30 and 0.14 at 0.40" width="480">

A likely reason is the reward. Speed tracking is worth at most 0.15 per step, and its curve is
gentle: walking at 0.13 m/s when asked for 0.30 still earns about 75% of it. A steeper curve or
a larger weight is the first thing to try.

**Stairs are not solved.** Going up, the robot stops at the first riser. Going down, it falls.
The original authors do show stair climbing with this method, so this is a limit of this
training run, not of the approach.

| Stairs up: stalls | Stairs down: falls | Sideways | Backward |
|:---:|:---:|:---:|:---:|
| ![Robot stalling at the first stair](docs/media/step_stairs_up.gif) | ![Robot falling on descending stairs](docs/media/step_stairs_down.gif) | ![Robot stepping sideways](docs/media/step_lateral.gif) | ![Robot stepping backward](docs/media/step_backward.gif) |
| [video](docs/media/step_stairs_up.mp4) | [video](docs/media/step_stairs_down.mp4) | [video](docs/media/step_lateral.mp4) | [video](docs/media/step_backward.mp4) |

Spheres mark the planned footsteps; the red one is the current target.

## How it works

The policy runs 40 times per second. It doesn't output motor torques. It outputs small changes
to a slightly crouched standing pose, and a PD controller turns those into torques 1,000 times
per second.

```mermaid
flowchart LR
    C["Command<br/>mode + speed, or next 2 footsteps"] --> O
    K["Gait clock<br/>sin, cos"] --> O
    S["Robot state<br/>tilt, turn rate, joints"] --> O["Observation"]
    O --> P["Policy network<br/>2 x 256, 40 Hz"]
    P --> A["Joint targets<br/>smoothed + standing pose"]
    A --> D["PD controller<br/>1000 Hz"]
    D -->|torque| M["MuJoCo physics"]
    M --> S
    M --> R["Reward"]
    R -.->|training only| T["PPO update"]
    T -.-> P
```

**What the JVRC policy sees** (37 numbers when walking, 39 when following footsteps):

| Input | Size |
|---|:---:|
| Body roll and pitch | 2 |
| Body angular velocity | 3 |
| Leg joint positions | 12 |
| Leg joint velocities | 12 |
| Gait clock (sine, cosine) | 2 |
| Walking: mode (stand / turn / forward) and target speeds | 3 + 3 |
| Footsteps: x, y, z and heading of the next two targets | 8 |

It is never told its own position or forward speed. The output is 12 joint targets, 6 per leg.
The H1 policy controls 10 leg joints, also sees joint torques, and needs no clock or command.

## Concepts used

### 1. Reinforcement learning and PPO

The robot (the *agent*) sees an observation, takes an action and gets a reward. Training looks
for the policy that collects the most reward over time, with later rewards discounted by
$\gamma = 0.99$.

**Proximal Policy Optimization** improves the policy in small, safe steps. With
$r_t$ the probability of an action under the new policy divided by that under the old one:

$$L^{\text{clip}} = \mathbb{E}\left[\min\left(r_t A_t,\ \text{clip}(r_t,\ 1-\epsilon,\ 1+\epsilon)\ A_t\right)\right], \qquad \epsilon = 0.2$$

The clipping removes any benefit from moving far from the old policy in one update, so one bad
batch can't ruin a gait that already works. Code: [`rl/algos/ppo.py`](rl/algos/ppo.py)

### 2. Actor, critic and advantage

Two networks are trained together, each with two hidden layers of 256 units:

- The **actor** picks actions. It outputs the mean of a Gaussian; during training, noise with
  a fixed standard deviation of 0.223 is added so the robot explores.
- The **critic** predicts how much reward will follow from the current state.

The **advantage** $A_t$ says how much better things went than the critic expected. It is computed
with Generalized Advantage Estimation, where $\lambda = 0.95$ trades noise against bias:

$$\delta_t = R_t + \gamma V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma \lambda A_{t+1}$$

Code: [`rl/storage/rollout_storage.py`](rl/storage/rollout_storage.py)

### 3. The gait clock

A reward for moving forward alone tends to produce shuffling or hopping. A periodic clock tells
the robot *when* each foot should be in the air, but not *how* to move it. One cycle lasts
2.2 seconds: each foot swings for 0.75 s, with 0.35 s on both feet in between.

![Gait clock: when one foot swings, its target force is -1 and its target speed +1; the other foot is the opposite](docs/media/gait_clock.png)

The reward is high when a foot's force and speed match the clock's sign. The policy sees the same
clock as $\sin$ and $\cos$, so the end of one cycle joins smoothly to the start of the next.
Code: `create_phase_reward` in [`tasks/rewards.py`](tasks/rewards.py)

### 4. Reward design

Most terms have the form $\exp(-k \cdot \text{error})$, which is 1 when perfect and fades towards 0.
For walking, the weights add up to 1:

| Term | Weight | Encourages |
|---|:---:|---|
| Foot force matches clock | 0.225 | Weight on the correct foot |
| Foot speed matches clock | 0.225 | Lifting the correct foot |
| Forward / sideways speed | 0.150 | Following the speed command |
| Turning speed | 0.150 | Following the turn command |
| Body height | 0.050 | Hips near 0.80 m |
| Body acceleration | 0.050 | Smooth motion |
| Head above hips | 0.050 | Upright torso |
| Posture | 0.050 | Staying near the standing pose |
| Torque change | 0.025 | Gentle motor use |
| Action change | 0.025 | No jitter |

An episode ends early if the robot falls or its body parts collide. Since every further step
earns more reward, staying upright is learned first.

The footstep task shifts the balance: 0.45 of the weight goes to hitting footstep targets, and
less for the clock.

### 5. PD control

The policy's output $a$ is added to the standing pose, and each joint acts like a spring and damper:

$$\tau = K_p\,(q_{\text{target}} - q) - K_d\,\dot{q}$$

This makes learning easier than direct torque control, because an untrained policy
already stays near a sensible pose. Each target is also averaged with the previous action to
reduce jerks. Code: [`robots/robot_base.py`](robots/robot_base.py)

### 6. Left-right symmetry

A humanoid is symmetric, so mirroring what it sees should mirror what it does. An extra loss,
weighted 0.4, enforces this for JVRC:

$$L^{\text{mirror}} = \left\lVert \pi(s) - \text{mirror}\left(\pi(\text{mirror}(s))\right) \right\rVert^2$$

It discourages limping. Code: [`rl/envs/wrappers.py`](rl/envs/wrappers.py)

### 7. Curriculum learning

Stairs start flat. Between iterations 3,000 and 11,000 the step height grows to 10 cm, so the
robot learns to walk before it learns to climb. Code: `reset` in
[`tasks/stepping_task.py`](tasks/stepping_task.py)

### 8. Domain randomization

The H1 is trained with sensor noise, small pushes and randomly varied physical properties. A
policy that copes with many slightly different robots relies less on the exact simulator, which
matters for moving to real hardware. The JVRC runs here use the default settings, without it.
Code: [`envs/common/domain_randomization.py`](envs/common/domain_randomization.py)

### 9. Parallel simulation

[Ray](https://www.ray.io/) runs 8-10 copies of the simulator on separate CPU cores. They collect
experience together, then the networks are updated on the GPU.

## Training

![Evaluation reward and episode length over 20,000 iterations for the three runs](docs/media/training_curves.png)

| | H1 standing | JVRC walking | JVRC footsteps |
|---|:---:|:---:|:---:|
| Iterations | 20,000 | 20,000 | 20,000 |
| Simulation steps (approx.) | 64 million | 80 million | 80 million |
| Training time | 7.3 h | 10.3 h | 19.4 h |
| Parallel simulators | 8 | 10 | 10 |
| Best evaluation reward | 387 | 339 | 175 |
| Best iteration | 18,499 | 11,399 | 16,499 |

Rewards can't be compared between columns, because each task has its own reward.

- **Standing and walking learn quickly.** Most of the gain comes in the first 1,000 iterations.
- **The footstep run dips between 3,000 and 11,000**, exactly while the stairs are getting taller.
  Episode length recovers afterwards, but the stairs are never mastered.

Shared settings: learning rate 3e-4, minibatch 64, 3 epochs per update, episodes of up to 400
steps (10 s), gradient clipping at 0.5. [`pretrained/`](pretrained) holds the best checkpoint of
each run.

## Run it yourself

Needs Linux, Python 3.10+ and [uv](https://docs.astral.sh/uv/). A GPU helps training but isn't
needed to run the trained policies.

```bash
git clone --recurse-submodules https://github.com/Deniston-Antony/Humanoid-Mujoco.git
cd Humanoid-Mujoco
uv sync
```

**Watch a trained policy** in the MuJoCo viewer. Commands are picked at random, so the robot may
stand or turn instead of walking:

```bash
uv run run_experiment.py eval --path pretrained/jvrc_walk/actor.pt --ep-len 30
```

Swap in `pretrained/h1/actor.pt` or `pretrained/jvrc_step/actor.pt` for the other two. Checkpoints
are Python pickles, so only load ones from people you trust.

<img src="docs/media/mujoco_viewer.png" alt="The JVRC robot in the MuJoCo viewer" width="600">

**Test one skill** with a fixed command and record a video:

```bash
MUJOCO_GL=egl uv run python scripts/showcase.py walk_forward \
    --actor pretrained/jvrc_walk/actor.pt --video walk.mp4
```

Other skills: `stand_h1`, `walk_stand`, `walk_turn`, `walk_forward_slow`, `walk_forward_fast`,
`step_curved`, `step_lateral`, `step_backward`, `step_stairs_up`, `step_stairs_down`.

**Train from scratch:**

```bash
RAY_ADDRESS= uv run run_experiment.py train --env jvrc_walk --logdir experiments/jvrc_walk \
    --num_procs 10 --lr 3e-4
```

**Run the tests:** `uv run pytest`

## Code layout

```
envs/        Robots and simulation: H1, JVRC, cartpole
tasks/       What to learn: standing, walking, footsteps, and the reward functions
rl/          PPO, actor and critic networks, parallel workers
robots/      PD control and the simulation loop
models/      Robot models (git submodules)
pretrained/  Trained policies
scripts/     showcase.py (measure and film), make_plots.py (charts)
docs/        Videos, charts, raw results, original README
```

## Citation

The methods come from these papers. Please cite them, not this repository:

- Singh et al., [Learning Bipedal Walking On Planned Footsteps For Humanoid Robots](https://arxiv.org/abs/2207.12644), Humanoids 2022
- Singh et al., [Learning Bipedal Walking for Humanoids with Current Feedback](https://arxiv.org/abs/2303.03724), IEEE Access 2023
- Singh et al., [Robust Humanoid Walking on Compliant and Uneven Terrain with Deep Reinforcement Learning](https://ieeexplore.ieee.org/abstract/document/10769793), Humanoids 2024

BibTeX entries are in the [original README](docs/UPSTREAM_README.md#citation). The clock-based
rewards were first proposed by the Oregon State University Dynamic Robotics Laboratory for the
Cassie robot. PPO: [Schulman et al., 2017](https://arxiv.org/abs/1707.06347).
GAE: [Schulman et al., 2015](https://arxiv.org/abs/1506.02438).

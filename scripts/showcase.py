"""Evaluate and film the trained policies with the command held fixed.

The normal `eval` command samples random commands, which makes it hard to judge a
single skill. This script pins the command (e.g. "walk forward at 0.3 m/s"), measures
how well the policy does over many episodes, and records a real-time video.

Run from the repository root:
    MUJOCO_GL=egl uv run python scripts/showcase.py walk_forward --actor pretrained/jvrc_walk/actor.pt
"""

import argparse
import json
import random
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.h1 import H1Env  # noqa: E402
from envs.jvrc import JvrcStepEnv, JvrcWalkEnv  # noqa: E402
from tasks import stepping_task, walking_task  # noqa: E402

W, S = walking_task.WalkModes, stepping_task.WalkModes

# name: (environment, mode, [yaw rate rad/s, forward m/s, lateral m/s] or stair direction)
SCENARIOS = {
    "stand_h1": (H1Env, None, None),
    "walk_stand": (JvrcWalkEnv, W.STANDING, [0.0, 0.0, 0.0]),
    "walk_turn": (JvrcWalkEnv, W.INPLACE, [0.4, 0.0, 0.0]),
    "walk_forward_slow": (JvrcWalkEnv, W.FORWARD, [0.0, 0.15, 0.0]),
    "walk_forward": (JvrcWalkEnv, W.FORWARD, [0.0, 0.3, 0.0]),
    "walk_forward_fast": (JvrcWalkEnv, W.FORWARD, [0.0, 0.4, 0.0]),
    "step_stairs_up": (JvrcStepEnv, S.FORWARD, 1),
    "step_stairs_down": (JvrcStepEnv, S.FORWARD, -1),
    "step_curved": (JvrcStepEnv, S.CURVED, None),
    "step_lateral": (JvrcStepEnv, S.LATERAL, None),
    "step_backward": (JvrcStepEnv, S.BACKWARD, None),
}


def reset(env, mode, command):
    """Reset until the requested mode comes up (stepping), or pin it directly (walking)."""
    obs = env.reset()
    if isinstance(env, JvrcWalkEnv):
        env.task.mode, env.task.mode_ref = mode, np.array(command)
        env.observation_history.clear()
        return env.get_obs()
    if isinstance(env, JvrcStepEnv):
        while env.task.mode != mode or (command and np.sign(env.task.sequence[-1][2]) != command):
            obs = env.reset()
    return obs


def draw_footsteps(env, scene):
    """Mark planned footsteps: red = current target, green = the others."""
    for i, step in enumerate(env.task.sequence):
        color = [0.9, 0.2, 0.2, 1] if i == env.task.t1 else [0.2, 0.8, 0.4, 1]
        geom = scene.geoms[scene.ngeom]
        size, pos = np.array([0.04, 0.04, 0.04]), np.array(step[:3], dtype=float)
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, size, pos, np.eye(3).flatten(), np.array(color))
        scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--video", type=Path, help="film the first episode to this mp4")
    parser.add_argument("--json", type=Path, help="write the measurements here")
    args = parser.parse_args()

    env_cls, mode, command = SCENARIOS[args.scenario]
    torch.set_num_threads(1)
    policy = torch.load(args.actor, map_location="cpu", weights_only=False).eval()
    policy.stds = policy.stds.cpu()
    policy.obs_mean, policy.obs_std = policy.obs_mean.cpu(), policy.obs_std.cpu()

    env = env_cls()
    if env_cls is JvrcWalkEnv:
        # The task switches command at random; undo that after every step.
        original_step = env.task.step

        def pinned_step():
            original_step()
            env.task.mode, env.task.mode_ref = mode, np.array(command)

        env.task.step = pinned_step

    dt = env.cfg.control_dt
    n_steps = round(args.seconds / dt)
    root = env.model.body(env.task._root_body_name if hasattr(env.task, "_root_body_name") else "pelvis").id
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 3.5, -15, 130

    survived, speeds, yaw_rates, drifts, targets, n_targets = [], [], [], [], [], []
    writer = imageio.get_writer(args.video, fps=round(1 / dt)) if args.video else None
    renderer = mujoco.Renderer(env.model, 480, 640) if args.video else None
    for episode in range(args.episodes):
        np.random.seed(episode)
        random.seed(episode)
        obs = reset(env, mode, command)
        start = env.data.xpos[root].copy()
        speed, yaw, done = [], [], False
        for t in range(n_steps):
            with torch.no_grad():
                action = policy(torch.tensor(obs, dtype=torch.float32), deterministic=True).numpy()
            obs, _, done, _ = env.step(action.copy())
            if t * dt >= 2:  # skip the start-up transient
                rot = env.data.xmat[root].reshape(3, 3)
                heading = np.arctan2(rot[1, 0], rot[0, 0])
                vx, vy = env.data.qvel[:2]
                speed.append(vx * np.cos(heading) + vy * np.sin(heading))
                yaw.append(env.data.qvel[5])
            if writer and episode == 0:
                camera.lookat = env.data.xpos[root] - np.array([0, 0, 0.1])
                if env_cls is JvrcStepEnv and mode != S.FORWARD:
                    # On flat ground the step boxes are level with the floor and flicker.
                    for i in range(20):
                        env.model.geom(f"box{i + 1:02d}").rgba[3] = 0
                renderer.update_scene(env.data, camera)
                if env_cls is JvrcStepEnv:
                    draw_footsteps(env, renderer.scene)
                writer.append_data(renderer.render())
            if done:
                break
        survived.append(not done)
        drifts.append(float(np.linalg.norm(env.data.xpos[root][:2] - start[:2])))
        if speed:
            speeds.append(float(np.mean(speed)))
            yaw_rates.append(float(np.mean(yaw)))
        if env_cls is JvrcStepEnv:
            targets.append(int(env.task.t1))
            n_targets.append(len(env.task.sequence) - 1)
    if writer:
        writer.close()

    result = {
        "scenario": args.scenario,
        "episodes": args.episodes,
        "seconds": args.seconds,
        "survived": int(sum(survived)),
        "mean_forward_speed": round(float(np.mean(speeds)), 3) if speeds else None,
        "mean_yaw_rate": round(float(np.mean(yaw_rates)), 3) if yaw_rates else None,
        "mean_displacement": round(float(np.mean(drifts)), 3),
        "mean_footsteps_reached": round(float(np.mean(targets)), 1) if targets else None,
        "mean_footsteps_planned": round(float(np.mean(n_targets)), 1) if n_targets else None,
    }
    print(json.dumps(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

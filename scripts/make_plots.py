"""Draw the README charts from the logged training metrics and showcase measurements.

    uv run --with matplotlib python scripts/make_plots.py

If `experiments/` exists, the TensorBoard logs are first exported to
docs/results/training_curves.csv; otherwise the committed CSV is used.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tasks.rewards import create_phase_reward  # noqa: E402

RESULTS, MEDIA = ROOT / "docs/results", ROOT / "docs/media"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
RUNS = {"h1": "H1 standing", "jvrc_walk": "JVRC walking", "jvrc_step": "JVRC footsteps"}

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def export_curves(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = []
    for run in RUNS:
        for event_file in sorted(ROOT.glob(f"experiments/{run}_train/*/events*")):
            log = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
            log.Reload()
            reward = log.Scalars("Eval/mean_reward")
            length = log.Scalars("Eval/mean_episode_length")
            rows += [[run, r.step, round(r.value, 3), round(n.value, 3)] for r, n in zip(reward, length, strict=True)]
    if rows:
        with open(path, "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(
                [["run", "iteration", "eval_reward", "eval_episode_length"], *rows]
            )


def training_curves(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True, sharey="row")
    for col, (run, title) in enumerate(RUNS.items()):
        data = [r for r in rows if r["run"] == run]
        x = np.array([int(r["iteration"]) for r in data]) / 1000
        for row, key in enumerate(["eval_reward", "eval_episode_length"]):
            y = np.array([float(r[key]) for r in data])
            axes[row, col].plot(x, y, color=BLUE, lw=1.6)
            axes[row, col].set_ylim(0, 420)
            if row == 0:
                best = int(y.argmax())
                print(run, "best eval reward", y[best], "at iteration", data[best]["iteration"])
                axes[row, col].plot(x[best], y[best], "o", ms=8, color=BLUE, mec="white", mew=2)
                axes[row, col].annotate(
                    f"best {y[best]:.0f}", (x[best], y[best]), (0, 8), textcoords="offset points", ha="center"
                )
        axes[0, col].set_title(title, loc="left", fontweight="bold")
        axes[1, col].set_xlabel("Training iteration (thousands)")
    axes[0, 0].set_ylabel("Evaluation reward")
    axes[1, 0].set_ylabel("Episode length (max 400)")
    fig.tight_layout()
    fig.savefig(MEDIA / "training_curves.png", dpi=150)


def gait_clock():
    swing, stance, freq = 0.75, 0.35, 40
    right, left = create_phase_reward(swing, stance, 0.1, "grounded", freq)
    t = np.linspace(0, 2 * (swing + stance), 500)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
    panels = [(0, "Foot force: +1 = should carry weight"), (1, "Foot speed: +1 = should be moving")]
    for ax, (k, title) in zip(axes, panels, strict=True):
        ax.plot(t, right[k](t * freq), color=BLUE, lw=2, label="Right foot")
        ax.plot(t, left[k](t * freq), color=ORANGE, lw=2, ls="--", label="Left foot")
        ax.set_title(title, loc="left")
        ax.set_yticks([-1, 0, 1])
        ax.set_ylim(-1.25, 1.25)
    names = ["Right foot swings", "Both down", "Left foot swings", "Both down"]
    edges = np.cumsum([0, swing, stance, swing, stance])
    for name, a, b in zip(names, edges[:-1], edges[1:], strict=True):
        axes[0].text((a + b) / 2, 1.95, name, ha="center", color=MUTED)
        for ax in axes:
            ax.axvline(b, color=MUTED, lw=0.8, ls=":")
    axes[1].set_xlabel("Time in one gait cycle (s)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(MEDIA / "gait_clock.png", dpi=150, bbox_inches="tight")


def speed_tracking():
    names = {"walk_stand": 0.0, "walk_forward_slow": 0.15, "walk_forward": 0.3, "walk_forward_fast": 0.4}
    x = list(names.values())
    y = [json.loads((RESULTS / f"{n}.json").read_text())["mean_forward_speed"] for n in names]
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.plot([0, 0.42], [0, 0.42], color=MUTED, lw=1.2, ls="--")
    ax.text(0.27, 0.32, "perfect tracking", color=MUTED, ha="right")
    ax.plot(x, y, "-o", color=BLUE, lw=2, ms=8, mec="white", mew=2)
    for a, b in zip(x, y, strict=True):
        ax.annotate(f"{b:.2f}", (a, b), (0, -18 if a else 10), textcoords="offset points", ha="center")
    ax.set_xlabel("Commanded forward speed (m/s)")
    ax.set_ylabel("Measured forward speed (m/s)")
    ax.set_xlim(-0.02, 0.44)
    ax.set_ylim(-0.02, 0.44)
    fig.tight_layout()
    fig.savefig(MEDIA / "speed_tracking.png", dpi=150)


if __name__ == "__main__":
    curves = RESULTS / "training_curves.csv"
    export_curves(curves)
    training_curves(curves)
    gait_clock()
    speed_tracking()

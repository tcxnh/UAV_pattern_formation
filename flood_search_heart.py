"""
3D Flood Search Simulation — Heart Formation
============================================
Demonstrates a swarm of agents using a flood-search algorithm to
autonomously fill a 3D heart shape.  Coordination is purely local:
each agent only knows about neighbours within its communication range.
No central planner assigns positions — the heart emerges from repulsion
rules interacting with the heart-shaped boundary.

Algorithm (two phases per tick):
  1. Rank Update  – each agent sets its rank = min(neighbour ranks) + 1
  2. Flood Search – move away from superior (lower-rank neighbour) or from
                    same-rank peers; stop when nothing is in vision range.

Usage:
    python flood_search_heart.py                # interactive animation
    python flood_search_heart.py output.gif     # save as GIF (needs pillow)
    python flood_search_heart.py output.mp4     # save as MP4 (needs ffmpeg)
"""
from __future__ import annotations

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 – registers 3-D projection
import matplotlib.cm as cm


# ══════════════════════════════════════════════════════════════════════════════
# Simulation parameters
# ══════════════════════════════════════════════════════════════════════════════

NUM_AGENTS      = 500    # total agents to deploy
COMM_RANGE      = 0.90     # communication range  (rank update + neighbour list)
VISION_RANGE    = 0.60     # movement decision range  (must be < COMM_RANGE)
SPEED           = 0.05     # movement step per simulation tick
DEPLOY_INTERVAL = 3        # deploy one new agent every N ticks
MAX_STEPS       = 2000     # total simulation steps to run
HEART_SCALE     = 2.0      # scales the heart volume (physical units)
RECORD_EVERY    = 5        # record a snapshot every N steps → one animation frame
ANIM_MS         = 40       # ms between animation frames  (~25 fps)
SURFACE_RES     = 36       # grid resolution for heart surface sampling

# Entrance point — inside the narrow tip at the bottom of the heart
ENTRANCE = np.array([0.0, 0.0, -1.80])

_rng = np.random.default_rng(42)   # fixed seed for reproducible spread patterns

INF_RANK = 9_999    # sentinel rank for agents not yet connected to the chain

# Boundary-check perturbation budget per blocked move
_N_TANG = 24    # tangential slide attempts
_N_RAND = 12    # pure random fallback attempts
_N_CAND = _N_TANG + _N_RAND


# ══════════════════════════════════════════════════════════════════════════════
# 3-D Heart Shape
# ══════════════════════════════════════════════════════════════════════════════
#
#  Implicit equation  f(x,y,z) ≤ 0  defines the interior:
#
#    f = (x² + (9/4)y² + z² − 1)³  −  x²·z³  −  (9/80)·y²·z³
#
#  Orientation: tip at −z (entrance), two lobes at +z (top).
#  All coordinates are normalised by HEART_SCALE before evaluating f,
#  so the physical heart spans roughly:
#    x ∈ [−3, 3],  y ∈ [−1.3, 1.3],  z ∈ [−2.0, 2.4]   (for HEART_SCALE = 2)

_HS = HEART_SCALE    # local alias used in hot-path functions


def _heart_f_scalar(x: float, y: float, z: float) -> float:
    xs, ys, zs = x / _HS, y / _HS, z / _HS
    return (xs**2 + 2.25*ys**2 + zs**2 - 1)**3 - xs**2*zs**3 - 0.1125*ys**2*zs**3


def is_inside_heart(x: float, y: float, z: float) -> bool:
    """Scalar boundary test — used for spawn-point validation."""
    return bool(_heart_f_scalar(x, y, z) <= 0)


def inside_array(pts: np.ndarray) -> np.ndarray:
    """
    Vectorised boundary test for an (n, 3) array of positions.
    Returns a boolean array of length n.  10-30× faster than calling
    is_inside_heart in a Python loop.
    """
    xs, ys, zs = pts[:, 0] / _HS, pts[:, 1] / _HS, pts[:, 2] / _HS
    val = (xs**2 + 2.25*ys**2 + zs**2 - 1)**3 - xs**2*zs**3 - 0.1125*ys**2*zs**3
    return val <= 0


def heart_surface(resolution: int = SURFACE_RES) -> tuple:
    """
    Sample grid points that lie on (or very near) the heart surface.
    Returns (x_arr, y_arr, z_arr) for use as a reference wireframe.
    """
    lim = _HS * 1.65
    xs = np.linspace(-lim,        lim,        resolution)
    ys = np.linspace(-lim * 0.65, lim * 0.65, max(int(resolution * 0.65), 5))
    zs = np.linspace(-lim,        lim * 1.15, resolution)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    val  = _heart_f_scalar(xx, yy, zz)
    mask = np.abs(val) < 0.09       # thin shell around the surface
    return xx[mask], yy[mask], zz[mask]


# ══════════════════════════════════════════════════════════════════════════════
# Simulation  (fully vectorised hot-paths)
# ══════════════════════════════════════════════════════════════════════════════


class Simulation:
    """
    Manages the swarm using flat NumPy arrays for speed.

    Arrays (all length NUM_AGENTS, first `n` entries are active):
        pos      : (N, 3) float  — current positions
        rank     : (N,)   int    — hop-count from entrance (0 = entrance)
        superior : (N,)   int    — index of the lowest-rank visible neighbour
    """

    def __init__(self) -> None:
        N = NUM_AGENTS
        self.pos      = np.zeros((N, 3),    dtype=float)
        self.rank     = np.full (N,          INF_RANK,  dtype=int)
        self.superior = np.full (N,          -1,        dtype=int)
        self.step     = 0
        self.n        = 0        # number of active agents

        self._deploy(entrance=True)    # agent-0 = permanent entrance agent

    # ── Deployment ────────────────────────────────────────────────────────────

    def _deploy(self, entrance: bool = False) -> None:
        i = self.n
        if entrance:
            self.pos[i]      = ENTRANCE
            self.rank[i]     = 0
            self.superior[i] = 0
        else:
            # Spawn near entrance; reject positions outside the heart
            for _ in range(300):
                p = ENTRANCE + _rng.standard_normal(3) * 0.10
                if is_inside_heart(*p):
                    break
            else:
                p = ENTRANCE.copy()
            self.pos[i]      = p
            self.rank[i]     = INF_RANK
            self.superior[i] = -1
        self.n += 1

    # ── Per-tick logic ────────────────────────────────────────────────────────

    def tick(self) -> None:
        """One full simulation step: deploy → rank update → movement."""
        self.step += 1
        if self.step % DEPLOY_INTERVAL == 0 and self.n < NUM_AGENTS:
            self._deploy()

        n   = self.n
        pos = self.pos[:n]              # live view (n, 3)

        # ── Pairwise distance matrix  (vectorised, computed once per tick) ───
        diff = pos[:, None, :] - pos[None, :, :]     # (n, n, 3)
        dist = np.sqrt((diff ** 2).sum(axis=-1))     # (n, n)

        # ── Synchronous rank update ──────────────────────────────────────────
        # Use LAST tick's ranks so propagation is one hop per tick.
        prev_rank = self.rank[:n].copy()

        in_comm = (dist > 0) & (dist <= COMM_RANGE)   # (n, n) bool

        for i in range(1, n):
            nb_mask = in_comm[i]
            if not nb_mask.any():
                continue
            nb_idx   = np.nonzero(nb_mask)[0]
            nb_ranks = prev_rank[nb_idx]
            best_j   = nb_ranks.argmin()
            candidate = nb_ranks[best_j] + 1
            if candidate < self.rank[i]:
                self.rank[i]     = candidate
                self.superior[i] = nb_idx[best_j]

        # ── Flood search movement ────────────────────────────────────────────
        # Pre-compute boolean masks once; use inside_array for batch checks.
        in_vis = (dist > 1e-9) & (dist < VISION_RANGE)   # (n, n) bool
        rank_n = self.rank[:n]
        sup_n  = self.superior[:n]

        for i in range(1, n):
            if rank_n[i] >= INF_RANK:
                continue

            direction = None

            # Priority 1 – superior
            sup_i = sup_n[i]
            if 0 <= sup_i < n and in_vis[i, sup_i]:
                d = dist[i, sup_i]
                direction = (pos[i] - pos[sup_i]) / d

            # Priority 2 – nearest same-rank peer
            if direction is None:
                same_vis = in_vis[i].copy()
                same_vis &= (rank_n == rank_n[i])
                same_vis[i] = False
                if same_vis.any():
                    vis_d = np.where(same_vis, dist[i], np.inf)
                    j = vis_d.argmin()
                    d = dist[i, j]
                    direction = (pos[i] - pos[j]) / d

            # Priority 3 – stop (direction stays None)
            if direction is not None:
                self._try_move(i, direction)

    def _try_move(self, i: int, direction: np.ndarray) -> None:
        """
        Attempt to move agent i one SPEED-step in `direction`.
        Uses batch vectorised boundary checks to avoid Python loops.
        """
        cand0 = self.pos[i] + direction * SPEED
        if is_inside_heart(*cand0):
            self.pos[i] = cand0
            return

        # ── Generate all alternative candidates at once ────────────────────
        pert = _rng.standard_normal((_N_CAND, 3))        # (36, 3)

        # First _N_TANG: orthogonalise to direction (tangential slide)
        dots = pert[:_N_TANG] @ direction                 # (_N_TANG,)
        pert[:_N_TANG] -= dots[:, None] * direction       # remove parallel part
        nrm = np.linalg.norm(pert, axis=1, keepdims=True)
        pert /= np.where(nrm < 1e-9, 1.0, nrm)

        alts = np.empty((_N_CAND, 3))
        alts[:_N_TANG] = direction + 0.7 * pert[:_N_TANG]    # tangential
        alts[_N_TANG:] = pert[_N_TANG:]                       # pure random

        alts /= np.linalg.norm(alts, axis=1, keepdims=True)

        cands  = self.pos[i] + alts * SPEED     # (_N_CAND, 3)
        inside = inside_array(cands)            # (_N_CAND,) bool  — vectorised!

        valid = np.nonzero(inside)[0]
        if len(valid):
            self.pos[i] = cands[valid[0]]

    # ── Run ───────────────────────────────────────────────────────────────────

    def run(self, n_steps: int = MAX_STEPS,
            record_every: int = RECORD_EVERY) -> list:
        """
        Run the simulation and return a list of snapshots.
        Each snapshot: (positions n×3, ranks n, agent_count).
        """
        history: list = []
        for s in range(1, n_steps + 1):
            self.tick()

            if s % record_every == 0:
                n     = self.n
                pos   = self.pos[:n].copy()
                ranks = self.rank[:n].astype(float)
                ranks[ranks >= INF_RANK] = np.nan    # not-yet-ranked → NaN
                history.append((pos, ranks, n))

            # Console progress bar
            if s % 50 == 0 or s == n_steps:
                n      = self.n
                filled = n * 30 // NUM_AGENTS
                bar    = "█" * filled + "░" * (30 - filled)
                print(
                    f"\r  step {s:4d}/{n_steps}  [{bar}]  "
                    f"{n:3d}/{NUM_AGENTS} agents",
                    end="", flush=True,
                )
        print()
        return history


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════════════════════════════════════

_BG = "#0c0c1e"    # deep-space background colour


def build_animation(
    history:   list,
    surf:      tuple,
    save_path: str | None = None,
) -> animation.FuncAnimation:
    """
    Animate the recorded simulation history.

    • Heart boundary  — faint translucent red point-cloud
    • Agents          — coloured spheres, gradient by rank (plasma colourmap)
    • View rotates slowly for 3-D effect
    """
    sx, sy, sz = surf

    # Determine global rank range for a consistent colour scale
    all_ranks = np.concatenate([r[~np.isnan(r)] for _, r, _ in history])
    vmax = int(np.nanmax(all_ranks)) if len(all_ranks) else 1

    fig = plt.figure(figsize=(13, 9), facecolor=_BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(_BG)

    # ── Static elements ───────────────────────────────────────────────────────

    # Heart surface boundary (transparent red point-cloud)
    ax.scatter(sx, sy, sz, c="#cc2222", alpha=0.05, s=0.8,
               depthshade=False, zorder=1)

    # Entrance marker
    ax.scatter(*ENTRANCE, c="#00ff88", s=110, marker="*", zorder=10,
               depthshade=False, label="Entrance  (rank 0)")

    # ── Dynamic agent scatter ─────────────────────────────────────────────────
    pos0, r0, _ = history[0]
    c0   = np.nan_to_num(r0, nan=0.0)
    scat = ax.scatter(
        pos0[:, 0], pos0[:, 1], pos0[:, 2],
        c=c0, cmap="plasma", vmin=0, vmax=vmax,
        s=22, depthshade=True, zorder=5,
    )

    # Colour-bar
    sm = cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02, aspect=25)
    cb.set_label("Rank  (hops from entrance)", color="white", fontsize=10)
    cb.ax.yaxis.set_tick_params(color="white", labelsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    # ── Axis style ────────────────────────────────────────────────────────────
    lim = _HS * 1.75
    ax.set_xlim(-lim,        lim        )
    ax.set_ylim(-lim * 0.65, lim * 0.65 )
    ax.set_zlim(-lim,        lim * 1.15 )
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#1e1e3a")
    ax.tick_params(colors="#667799", labelsize=7)
    ax.set_xlabel("X", color="#667799", labelpad=8)
    ax.set_ylabel("Y", color="#667799", labelpad=8)
    ax.set_zlabel("Z", color="#667799", labelpad=8)
    ax.grid(False)
    ax.view_init(elev=22, azim=-60)
    ax.legend(loc="upper left", framealpha=0.3,
              facecolor="#1e1e3a", edgecolor="none",
              labelcolor="white", fontsize=9)

    title = ax.set_title("", color="white", fontsize=12, pad=-28)
    fig.tight_layout(pad=1.5)

    # ── Update function ───────────────────────────────────────────────────────

    def update(frame: int) -> tuple:
        pos, ranks, n_agents = history[frame]
        colors = np.nan_to_num(ranks, nan=0.0)

        scat._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        scat.set_array(colors)

        # Slow camera rotation — reveals 3-D structure
        ax.view_init(elev=22, azim=-60 + frame * 0.30)

        step = frame * RECORD_EVERY
        pct  = n_agents / NUM_AGENTS * 100
        title.set_text(
            f"3D Flood Search  ·  Heart Formation\n"
            f"Step {step:4d}  |  Agents {n_agents}/{NUM_AGENTS}  ({pct:.0f}% deployed)"
        )
        return scat, title

    ani = animation.FuncAnimation(
        fig, update,
        frames=len(history),
        interval=ANIM_MS,
        blit=False,
        repeat=True,
    )

    if save_path:
        print(f"\nSaving to {save_path!r} …", flush=True)
        if save_path.lower().endswith(".gif"):
            ani.save(save_path, writer="pillow", fps=25, dpi=100)
        else:
            ani.save(save_path, writer="ffmpeg", fps=25, dpi=120,
                     extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p"])
        print("Saved.")
    else:
        plt.show()

    return ani


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    save_path = sys.argv[1] if len(sys.argv) > 1 else None

    sep = "━" * 58
    print(sep)
    print("  3D Flood Search — Heart Formation Simulation")
    print(sep)
    print(f"  Agents:           {NUM_AGENTS}")
    print(f"  Comm range:       {COMM_RANGE}")
    print(f"  Vision range:     {VISION_RANGE}")
    print(f"  Speed:            {SPEED}")
    print(f"  Deploy interval:  every {DEPLOY_INTERVAL} steps")
    print(f"  Max steps:        {MAX_STEPS}")
    print(f"  Heart scale:      {HEART_SCALE}")
    print()

    print("Sampling heart surface …")
    surf = heart_surface()
    print(f"  {len(surf[0]):,} surface points")

    print("\nRunning simulation …")
    sim     = Simulation()
    history = sim.run(MAX_STEPS, RECORD_EVERY)
    print(f"  {len(history)} frames captured")

    print("\nRendering animation …")
    build_animation(history, surf, save_path)


if __name__ == "__main__":
    main()

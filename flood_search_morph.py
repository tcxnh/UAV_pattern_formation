"""
3D Flood Search Simulation — Shape Morph
=========================================
Extends the heart flood-search simulation with a three-phase morph that lets
the swarm transition to a new shape without returning to the entrance.

Morph phases (per simulation tick):
  0 – Normal flood:     standard flood-search inside current boundary
  1 – Propagating:      new boundary ID spreads along rank chain (1 hop/tick)
  2 – Contracting:      agents outside new boundary move toward their superior
  3 – Re-flood:         standard flood-search resumes inside new boundary

Predefined shapes  (boundary ID → name):
  0 – Heart   (original)
  1 – Sphere
  2 – Star    (5-pointed rotational extrusion)
  3 – WHU     (Westlake University logo: semicircular arch on top + W below)

Usage:
    python flood_search_morph.py                # interactive animation
    python flood_search_morph.py output.mp4     # save as MP4  (needs ffmpeg)
    python flood_search_morph.py output.gif     # save as GIF  (needs pillow)
"""
from __future__ import annotations

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – registers 3-D projection
import matplotlib.cm as cm


# ══════════════════════════════════════════════════════════════════════════════
# Simulation parameters
# ══════════════════════════════════════════════════════════════════════════════

NUM_AGENTS      = 400
COMM_RANGE      = 0.90
VISION_RANGE    = 0.60
SPEED           = 0.05
DEPLOY_INTERVAL = 3
HEART_SCALE     = 2.0
RECORD_EVERY    = 5
ANIM_MS         = 40
SURFACE_RES     = 32
MAX_STEPS       = 8000

# Entrance inside the centre bar of the WHU logo (valid for all four shapes)
ENTRANCE = np.array([0.0, 0.0, 0.0])

_rng    = np.random.default_rng(42)
INF_RANK = 9_999

_N_TANG = 24     # tangential slide candidates
_N_RAND = 12     # pure random fallback candidates
_N_CAND = _N_TANG + _N_RAND

_HS = HEART_SCALE    # short alias used in hot-path functions

# Morph schedule: list of (trigger_step, new_boundary_id) pairs
MORPH_SCHEDULE: list[tuple[int, int]] = [
    (2000, 0),   # WHU   → Heart
    (4000, 1),   # Heart → Sphere
    (6000, 2),   # Sphere → Star
]


# ══════════════════════════════════════════════════════════════════════════════
# Boundary IDs
# ══════════════════════════════════════════════════════════════════════════════

BID_HEART  = 0
BID_SPHERE = 1
BID_STAR   = 2
BID_WHU    = 3
N_SHAPES   = 4

BOUNDARY_NAMES  = {0: "Heart", 1: "Sphere", 2: "Star", 3: "WHU"}
BOUNDARY_COLORS = {0: "#cc2222", 1: "#2266dd", 2: "#22cc77", 3: "#1a4fa0"}


# ══════════════════════════════════════════════════════════════════════════════
# Shape implicit / membership functions
# ══════════════════════════════════════════════════════════════════════════════
#
# Convention: inside_*(pts) accepts an (n, 3) array and returns a boolean (n,).
# All shapes are designed to contain ENTRANCE = [0, 0, -1.8] for HEART_SCALE=2:
#   Heart  – by construction
#   Sphere – radius = _HS = 2.0 → dist(ENTRANCE) = 1.8 < 2.0 ✓
#   Star   – (r/r_star)² + (z/height)² ≤ 1, height = _HS = 2.0,
#            at ENTRANCE r=0 → 0 + (1.8/2)² = 0.81 ≤ 1 ✓


def inside_heart_array(pts: np.ndarray) -> np.ndarray:
    """Vectorised heart membership: f(x,y,z) ≤ 0."""
    xs, ys, zs = pts[:, 0] / _HS, pts[:, 1] / _HS, pts[:, 2] / _HS
    v = (xs**2 + 2.25 * ys**2 + zs**2 - 1)**3 - xs**2 * zs**3 - 0.1125 * ys**2 * zs**3
    return v <= 0.0


def inside_sphere_array(pts: np.ndarray) -> np.ndarray:
    """Vectorised sphere membership: x²+y²+z² ≤ _HS²."""
    return (pts ** 2).sum(axis=1) <= _HS ** 2


def inside_star_array(pts: np.ndarray) -> np.ndarray:
    """
    Vectorised 5-pointed star membership.
    Radial star cross-section extruded along z:
        (r / r_star(θ))² + (z / _HS)² ≤ 1
    where r_star(θ) = _HS · (0.7 + 0.3·cos(5θ))
    giving outer radius = _HS, inner radius = 0.4·_HS.
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r      = np.sqrt(x ** 2 + y ** 2)
    theta  = np.arctan2(y, x)
    r_star = _HS * (0.7 + 0.3 * np.cos(5.0 * theta))
    with np.errstate(invalid="ignore", divide="ignore"):
        rn = np.where(r_star > 1e-9, r / r_star, 0.0)
    return rn ** 2 + (z / _HS) ** 2 <= 1.0


def inside_whu_array(pts: np.ndarray) -> np.ndarray:
    """
    Wuhan University (武汉大学) logo implicit function — 3-D slab.

    The logo profile in the x-z plane (coordinates normalised by _HS) has
    two clearly separated parts:

      TOP  — one dome arch (wide shallow arc, zn ≥ 1.00)
             Realised as an annular sector of a very large circle whose
             centre is far below (zn = −1.5), so only the topmost sliver
             appears above zn = 1.00 and reads as a gentle rainbow arch.

                 xn ∈ [−0.88, +0.88],  zn ∈ [1.00, 1.26]

      BOTTOM — W shape (two interlocked U-horseshoes, zn ≤ 0.90)
             Three vertical bars (left / centre / right) form the upward
             legs of the W.  Two lower semicircular thick rings connect
             adjacent bar pairs at zn = cz = −0.10, creating the open
             hollows that give the logo its characteristic look.

                 bars: xn ∈ {[-1.00,-0.72], [-0.15,+0.15], [+0.72,+1.00]}
                       zn ∈ [cz, 0.90]
                 horseshoes: centres at xn = ±0.44, radius band [0.28, 0.57]
                             zn ≤ cz  (lower semicircles only)

    The centre bar is extended downward to zn = −1.01 (≈ z = −2.02) so
    ENTRANCE = [0, 0, −1.8] (zn = −0.9) is always inside the shape.  ✓

    The centre bar is also extended upward to zn = 1.02 so it overlaps
    the arch base, keeping the overall shape connected for flood-fill.

    All xz coordinates are normalised by _HS before the geometry tests.
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    xn = x / _HS
    zn = z / _HS

    in_slab = np.abs(y) <= 0.25 * _HS

    # ── TOP: dome arch — wide shallow arc (zn ≥ 1.00) ────────────────
    # Circle centred at (xn=0, zn=−1.5); only the top sliver is kept.
    # At xn=0: visible from zn=1.00 (inner circle) to zn=1.26 (outer).
    # At xn=±0.88: both circles nearly coincide → arch tapers to edges.
    r2_arch  = xn ** 2 + (zn + 1.50) ** 2
    top_arch = (
        (r2_arch >= 2.50 ** 2) & (r2_arch <= 2.76 ** 2)
        & (zn >= 1.00)
        & (np.abs(xn) <= 0.88)
    )

    # ── BOTTOM: W shape — two U-horseshoes + three vertical bars ──────
    cz = -0.10   # zn where bars bottom out and horseshoe curves begin

    # Three upward legs of the W (left / centre / right bars).
    # Centre bar reaches down to zn = −1.01 to include ENTRANCE at zn = −0.9,
    # and up to zn = 1.02 to touch the arch base (connectivity for flood-fill).
    left_bar   = (xn >= -1.00) & (xn <= -0.72) & (zn >= cz)    & (zn <= 0.90)
    right_bar  = (xn >=  0.72) & (xn <=  1.00) & (zn >= cz)    & (zn <= 0.90)
    center_bar = (xn >= -0.15) & (xn <=  0.15) & (zn >= -1.01) & (zn <= 1.02)

    # Left horseshoe: lower semicircle of an annular ring.
    # Centre at (xn=−0.44, zn=cz).  Outer radius 0.57 reaches outer
    # edge of left bar; inner radius 0.28 defines the U hollow.
    r2_l   = (xn + 0.44) ** 2 + (zn - cz) ** 2
    left_u  = (r2_l >= 0.28 ** 2) & (r2_l <= 0.57 ** 2) & (zn <= cz)

    # Right horseshoe (mirror).
    r2_r    = (xn - 0.44) ** 2 + (zn - cz) ** 2
    right_u = (r2_r >= 0.28 ** 2) & (r2_r <= 0.57 ** 2) & (zn <= cz)

    double_u = left_bar | center_bar | right_bar | left_u | right_u

    return in_slab & (top_arch | double_u)


def inside_for_bid(pts: np.ndarray, bid: int) -> np.ndarray:
    """Dispatch to the correct vectorised membership function for `bid`."""
    if bid == BID_HEART:
        return inside_heart_array(pts)
    if bid == BID_SPHERE:
        return inside_sphere_array(pts)
    if bid == BID_STAR:
        return inside_star_array(pts)
    return inside_whu_array(pts)


def inside_mixed(pts: np.ndarray, bids: np.ndarray) -> np.ndarray:
    """
    Per-agent boundary test when agents may carry different boundary IDs.
    Uses at most N_SHAPES Python iterations; each group is fully vectorised.
    """
    result = np.zeros(len(pts), dtype=bool)
    for bid in range(N_SHAPES):
        mask = bids == bid
        if mask.any():
            result[mask] = inside_for_bid(pts[mask], bid)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Surface sampling  (for visualisation wireframes)
# ══════════════════════════════════════════════════════════════════════════════


def sample_surface(bid: int, resolution: int = SURFACE_RES) -> tuple:
    """Return (x, y, z) arrays of surface points for the given shape."""
    lim = _HS * 1.7

    if bid == BID_HEART:
        xs = np.linspace(-lim,        lim,        resolution)
        ys = np.linspace(-lim * 0.65, lim * 0.65, max(int(resolution * 0.65), 5))
        zs = np.linspace(-lim,        lim * 1.15, resolution)
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        xn, yn, zn = xx / _HS, yy / _HS, zz / _HS
        v = (xn**2 + 2.25*yn**2 + zn**2 - 1)**3 - xn**2*zn**3 - 0.1125*yn**2*zn**3
        m = np.abs(v) < 0.09
        return xx[m], yy[m], zz[m]

    if bid == BID_SPHERE:
        u  = np.linspace(0, 2 * np.pi, resolution * 2)
        v  = np.linspace(0, np.pi,     resolution)
        uu, vv = np.meshgrid(u, v)
        sx = _HS * np.sin(vv) * np.cos(uu)
        sy = _HS * np.sin(vv) * np.sin(uu)
        sz = _HS * np.cos(vv)
        return sx.ravel(), sy.ravel(), sz.ravel()

    if bid == BID_STAR:
        z_v = np.linspace(-_HS, _HS, resolution)
        t_v = np.linspace(0, 2 * np.pi, resolution * 4)
        zv, tv = np.meshgrid(z_v, t_v)
        r_st = _HS * (0.7 + 0.3 * np.cos(5.0 * tv))
        rr   = r_st * np.sqrt(np.maximum(0.0, 1.0 - (zv / _HS) ** 2))
        return (rr * np.cos(tv)).ravel(), (rr * np.sin(tv)).ravel(), zv.ravel()

    # BID_WHU — sample the front and back faces of the logo slab
    res2 = resolution * 2
    xs = np.linspace(-_HS * 1.15, _HS * 1.15, res2)
    zs = np.linspace(-_HS * 1.05, _HS * 1.40, res2)
    xx, zz = np.meshgrid(xs, zs)
    flat_x = xx.ravel()
    flat_z = zz.ravel()
    y_front = np.full(flat_x.size,  0.249 * _HS)
    y_back  = np.full(flat_x.size, -0.249 * _HS)
    pts_f   = np.column_stack([flat_x, y_front, flat_z])
    pts_b   = np.column_stack([flat_x, y_back,  flat_z])
    mf      = inside_whu_array(pts_f)
    mb      = inside_whu_array(pts_b)
    return (
        np.concatenate([flat_x[mf],  flat_x[mb]]),
        np.concatenate([y_front[mf], y_back[mb]]),
        np.concatenate([flat_z[mf],  flat_z[mb]]),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Simulation
# ══════════════════════════════════════════════════════════════════════════════


class Simulation:
    """
    Swarm simulation with vectorised hot-paths and three-phase morph.

    Flat NumPy arrays (first `n` entries are active agents):
        pos       : (N, 3) float  – positions
        rank      : (N,)   int    – hop-count from entrance (0 = entrance)
        superior  : (N,)   int    – index of lowest-rank visible neighbour
        agent_bid : (N,)   int    – boundary ID currently used by each agent

    Global morph state:
        morph_phase : int  – 0=normal  1=propagating  2=contracting  3=re-flood
        target_bid  : int  – boundary being morphed toward
    """

    def __init__(self) -> None:
        N = NUM_AGENTS
        self.pos       = np.zeros((N, 3), dtype=float)
        self.rank      = np.full(N, INF_RANK, dtype=int)
        self.superior  = np.full(N, -1,       dtype=int)
        self.agent_bid = np.full(N, BID_WHU,   dtype=int)   # all start on BID_WHU
        self.step      = 0
        self.n         = 0

        self.morph_phase: int = 0
        self.target_bid:  int = BID_WHU

        self._deploy(entrance=True)    # agent-0 = permanent entrance marker

    # ── Deployment ────────────────────────────────────────────────────────────

    def _deploy(self, entrance: bool = False) -> None:
        i = self.n
        if entrance:
            self.pos[i]      = ENTRANCE
            self.rank[i]     = 0
            self.superior[i] = 0
            self.agent_bid[i] = BID_WHU
        else:
            # Spawn near entrance inside the *current target* boundary
            for _ in range(300):
                p = ENTRANCE + _rng.standard_normal(3) * 0.10
                if inside_for_bid(p[None], self.target_bid)[0]:
                    break
            else:
                p = ENTRANCE.copy()
            self.pos[i]       = p
            self.rank[i]      = INF_RANK
            self.superior[i]  = -1
            self.agent_bid[i] = self.target_bid
        self.n += 1

    # ── Morph API ─────────────────────────────────────────────────────────────

    def morph_to(self, new_bid: int) -> None:
        """
        Inject a new boundary at the entrance and start Phase 1 (propagation).
        The entrance agent immediately adopts the new boundary; its subordinates
        will adopt it one hop per tick as the propagation front advances.
        """
        if new_bid == self.target_bid and self.morph_phase == 0:
            return
        self.target_bid      = new_bid
        self.morph_phase     = 1
        self.agent_bid[0]    = new_bid    # entrance leads the wave
        print(
            f"\n  [step {self.step}] Morph → {BOUNDARY_NAMES[new_bid]}  "
            f"(Phase 1: propagating boundary)"
        )

    # ── Main tick ─────────────────────────────────────────────────────────────

    def tick(self) -> None:
        """One full simulation step: [deploy] → rank update → phase movement."""
        self.step += 1

        # Deploy new agents only during normal / re-flood phases
        if (self.morph_phase in (0, 3)
                and self.step % DEPLOY_INTERVAL == 0
                and self.n < NUM_AGENTS):
            self._deploy()

        n      = self.n
        pos    = self.pos[:n]           # live view (n, 3)
        bids_n = self.agent_bid[:n]     # live view (n,) — updated in-place by phase 1

        # ── Pairwise distance matrix (computed once per tick) ─────────────────
        diff = pos[:, None, :] - pos[None, :, :]    # (n, n, 3)
        dist = np.sqrt((diff ** 2).sum(axis=-1))    # (n, n)

        # ── Synchronous rank update ───────────────────────────────────────────
        # Use previous tick's ranks so propagation is exactly one hop per tick.
        prev_rank = self.rank[:n].copy()
        in_comm   = (dist > 0) & (dist <= COMM_RANGE)   # (n, n) bool

        for i in range(1, n):
            nb = in_comm[i]
            if not nb.any():
                continue
            idx       = np.nonzero(nb)[0]
            nr        = prev_rank[idx]
            best      = nr.argmin()
            candidate = nr[best] + 1
            if candidate < self.rank[i]:
                self.rank[i]     = candidate
                self.superior[i] = idx[best]

        rank_n = self.rank[:n]
        sup_n  = self.superior[:n]
        in_vis = (dist > 1e-9) & (dist < VISION_RANGE)   # (n, n) bool

        # ── Phase dispatch ────────────────────────────────────────────────────
        if self.morph_phase == 1:
            # Propagate boundary first; then let agents keep flood-moving so
            # the swarm doesn't freeze while the wave travels.
            self._phase1_propagate(n, sup_n)
            self._flood_move(n, pos, dist, rank_n, sup_n, in_vis, bids_n)

        elif self.morph_phase == 2:
            self._phase2_contract(n, pos, sup_n, bids_n)

        else:   # phase 0 (normal) or phase 3 (re-flood) — identical movement
            self._flood_move(n, pos, dist, rank_n, sup_n, in_vis, bids_n)

    # ── Phase 1: boundary propagation ─────────────────────────────────────────

    def _phase1_propagate(self, n: int, sup_n: np.ndarray) -> None:
        """
        Synchronously propagate target_bid one hop along the rank chain.
        Agent i adopts the new boundary iff its superior already has it.
        Uses purely vectorised reads/writes — no Python loop over agents.
        """
        tid   = self.target_bid
        bids  = self.agent_bid[:n]       # live view
        has_t = bids == tid              # (n,) bool

        # For each agent, check whether its superior already carries target_bid.
        # Agents with invalid superior (-1) get False (they wait).
        valid_sup = (sup_n >= 0) & (sup_n < n)
        sup_has_t = np.zeros(n, dtype=bool)
        sup_has_t[valid_sup] = has_t[sup_n[valid_sup]]

        # Adopt: superior has it AND I don't yet.
        # np.where computes rhs fully before writing → synchronous update.
        adopt = sup_has_t & ~has_t
        self.agent_bid[:n] = np.where(adopt, tid, bids)

        # Transition: all active agents carry the new boundary?
        if np.all(self.agent_bid[:n] == tid):
            self.morph_phase = 2
            print(
                f"  [step {self.step}] Phase 2: contracting → {BOUNDARY_NAMES[tid]}"
            )

    # ── Phase 2: contraction ──────────────────────────────────────────────────

    def _phase2_contract(
        self,
        n:     int,
        pos:   np.ndarray,
        sup_n: np.ndarray,
        bids:  np.ndarray,
    ) -> None:
        """
        Agents outside the new boundary move one SPEED step toward their
        superior.  No old-boundary constraint applies — agents are free to
        cross out of the old shape.  Agents already inside the new shape wait.
        """
        in_new   = inside_mixed(pos, bids)   # (n,) — all bids == target_bid now
        outside  = ~in_new
        outside[0] = False                   # entrance is always fixed

        out_idx = np.nonzero(outside)[0]
        for i in out_idx:
            sup_i = int(sup_n[i])
            if 0 <= sup_i < n:
                diff = self.pos[sup_i] - self.pos[i]
                d    = np.linalg.norm(diff)
                if d > 1e-9:
                    self.pos[i] += diff / d * SPEED
                    continue
            # Fallback: no valid superior → head straight toward entrance
            diff = ENTRANCE - self.pos[i]
            d    = np.linalg.norm(diff)
            if d > 1e-9:
                self.pos[i] += diff / d * SPEED

        # Transition: ≥ 99 % of agents inside new boundary → re-flood
        in_new_after = inside_mixed(self.pos[:n], self.agent_bid[:n])
        if np.mean(in_new_after) >= 0.99:
            self.morph_phase = 3
            print(
                f"  [step {self.step}] Phase 3: re-flooding {BOUNDARY_NAMES[self.target_bid]}"
            )

    # ── Flood movement (phases 0 and 3) ───────────────────────────────────────

    def _flood_move(
        self,
        n:      int,
        pos:    np.ndarray,
        dist:   np.ndarray,
        rank_n: np.ndarray,
        sup_n:  np.ndarray,
        in_vis: np.ndarray,
        bids:   np.ndarray,
    ) -> None:
        """
        Standard flood-search movement: repel from superior, then same-rank
        peers, otherwise stand still.  Uses agent's own boundary ID.
        """
        for i in range(1, n):
            if rank_n[i] >= INF_RANK:
                continue

            direction = None
            sup_i     = int(sup_n[i])

            # Priority 1 – move away from superior
            if 0 <= sup_i < n and in_vis[i, sup_i]:
                direction = (pos[i] - pos[sup_i]) / dist[i, sup_i]

            # Priority 2 – move away from nearest same-rank peer
            if direction is None:
                sv = in_vis[i] & (rank_n == rank_n[i])
                sv[i] = False
                if sv.any():
                    j         = np.where(sv, dist[i], np.inf).argmin()
                    direction = (pos[i] - pos[j]) / dist[i, j]

            # Priority 3 – stop
            if direction is not None:
                self._try_move(i, direction, int(bids[i]))

    # ── Boundary-safe movement ────────────────────────────────────────────────

    def _try_move(self, i: int, direction: np.ndarray, bid: int) -> None:
        """
        Attempt to move agent i one SPEED step in `direction` while staying
        inside boundary `bid`.  Falls back to tangential slide then random
        perturbation if the direct move exits the boundary.
        """
        cand0 = self.pos[i] + direction * SPEED
        if inside_for_bid(cand0[None], bid)[0]:
            self.pos[i] = cand0
            return

        # Generate all alternative candidates in one vectorised batch
        pert  = _rng.standard_normal((_N_CAND, 3))

        # First _N_TANG: orthogonalise to direction (tangential slide)
        dots  = pert[:_N_TANG] @ direction
        pert[:_N_TANG] -= dots[:, None] * direction
        nrm   = np.linalg.norm(pert, axis=1, keepdims=True)
        pert /= np.where(nrm < 1e-9, 1.0, nrm)

        alts            = np.empty((_N_CAND, 3))
        alts[:_N_TANG]  = direction + 0.7 * pert[:_N_TANG]   # tangential bias
        alts[_N_TANG:]  = pert[_N_TANG:]                      # pure random
        alts /= np.linalg.norm(alts, axis=1, keepdims=True)

        cands  = self.pos[i] + alts * SPEED
        inside = inside_for_bid(cands, bid)
        valid  = np.nonzero(inside)[0]
        if len(valid):
            self.pos[i] = cands[valid[0]]

    # ── Run ───────────────────────────────────────────────────────────────────

    def run(
        self,
        n_steps:        int               = MAX_STEPS,
        record_every:   int               = RECORD_EVERY,
        morph_schedule: list | None       = None,
    ) -> list:
        """
        Run the simulation and return a list of snapshots.
        Each snapshot: (pos n×3, ranks n, agent_bids n, morph_phase, target_bid, n).
        """
        schedule = dict(morph_schedule or MORPH_SCHEDULE)
        history: list = []

        for s in range(1, n_steps + 1):
            if s in schedule:
                self.morph_to(schedule[s])

            self.tick()

            if s % record_every == 0:
                n     = self.n
                pos   = self.pos[:n].copy()
                rnks  = self.rank[:n].astype(float)
                rnks[rnks >= INF_RANK] = np.nan
                bids  = self.agent_bid[:n].copy()
                history.append(
                    (pos, rnks, bids, self.morph_phase, self.target_bid, n)
                )

            if s % 50 == 0 or s == n_steps:
                filled = self.n * 30 // NUM_AGENTS
                bar    = "█" * filled + "░" * (30 - filled)
                ph_lbl = ["Normal", "Propagating", "Contracting", "Re-flood"][self.morph_phase]
                print(
                    f"\r  step {s:4d}/{n_steps}  [{bar}]  "
                    f"{self.n:3d}/{NUM_AGENTS} agents  [{ph_lbl:12s}]",
                    end="", flush=True,
                )

        print()
        return history


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════════════════════════════════════

_BG          = "#0c0c1e"
_PHASE_LABEL = ["Normal Flood", "Propagating Boundary", "Contracting", "Re-Flood"]


def build_animation(
    history:   list,
    surfaces:  dict,              # {bid: (x, y, z)} pre-sampled surface points
    save_path: str | None = None,
) -> animation.FuncAnimation:
    """
    Animate the swarm morph.

    Colours:
      • Agent scatter  — plasma gradient by rank (consistent across all frames)
      • Shape surface  — faint point-cloud; only the *current target* shape is
                         visible; switches shape when morph is triggered

    During Phase 1 (propagation) agents that have already received the new
    boundary ID are shown in a brighter tint so the propagation wave is visible.
    """
    # ── Global rank range for consistent colour scale ──────────────────────
    all_ranks = np.concatenate([r[~np.isnan(r)] for _, r, *_ in history])
    vmax = int(np.nanmax(all_ranks)) if len(all_ranks) else 1

    fig = plt.figure(figsize=(14, 9), facecolor=_BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(_BG)

    # ── Surface scatters — one per shape, toggled by visibility ────────────
    surf_scats: dict[int, object] = {}
    for bid, (sx, sy, sz) in surfaces.items():
        sc = ax.scatter(
            sx, sy, sz,
            c=BOUNDARY_COLORS[bid], alpha=0.06, s=0.6,
            depthshade=False, zorder=1,
        )
        sc.set_visible(bid == BID_WHU)    # start showing WHU
        surf_scats[bid] = sc

    # ── Entrance marker ────────────────────────────────────────────────────
    ax.scatter(
        *ENTRANCE, c="#00ff88", s=120, marker="*",
        zorder=10, depthshade=False, label="Entrance  (rank 0)",
    )

    # ── Agent scatter ──────────────────────────────────────────────────────
    pos0, r0, *_ = history[0]
    c0   = np.nan_to_num(r0, nan=0.0)
    scat = ax.scatter(
        pos0[:, 0], pos0[:, 1], pos0[:, 2],
        c=c0, cmap="plasma", vmin=0, vmax=vmax,
        s=22, depthshade=True, zorder=5,
    )


    # ── Axis style ─────────────────────────────────────────────────────────
    lim = _HS * 1.75
    ax.set_xlim(-lim,        lim        )
    ax.set_ylim(-lim * 0.65, lim * 0.65)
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
    ax.legend(
        loc="upper left", framealpha=0.3,
        facecolor="#1e1e3a", edgecolor="none",
        labelcolor="white", fontsize=9,
    )

    title = ax.set_title("", color="white", fontsize=12, pad=-28)
    fig.tight_layout(pad=1.5)

    # ── Update function ────────────────────────────────────────────────────

    def update(frame: int) -> tuple:
        pos, ranks, bids, mph, tbid, n_agents = history[frame]

        # ── Agent colours ─────────────────────────────────────────────────
        # Phases 0/3: colour by rank (plasma).
        # Phase  1  : blend rank with bid propagation wave.
        #             agents that already carry new bid are shifted up in value,
        #             making the wavefront bright against the old-bid agents.
        # Phase  2  : colour by whether inside new boundary (green=yes, red=no).
        if mph == 2:
            # Binary inside/outside; map to a 0-1 scale for the plasma cmap
            in_new  = inside_for_bid(pos, tbid).astype(float)
            colors  = in_new * vmax          # inside → vmax (bright), outside → 0
        elif mph == 1:
            has_new = (bids == tbid).astype(float)
            colors  = np.nan_to_num(ranks, nan=0.0) + has_new * (vmax * 0.6)
        else:
            colors  = np.nan_to_num(ranks, nan=0.0)

        scat._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        scat.set_array(colors)

        # ── Surface visibility — show only current target shape ────────────
        for bid, sc in surf_scats.items():
            sc.set_visible(bid == tbid)

        # ── Camera rotation ───────────────────────────────────────────────
        ax.view_init(elev=22, azim=-60 + frame * 0.25)

        # ── Title ─────────────────────────────────────────────────────────
        step  = frame * RECORD_EVERY
        pct   = n_agents / NUM_AGENTS * 100
        title.set_text(
            f"3D Flood Search  ·  Shape Morph\n"
            f"Step {step:4d}  |  {n_agents}/{NUM_AGENTS} agents ({pct:.0f}%)"
            f"  |  Shape: {BOUNDARY_NAMES[tbid]}  |  {_PHASE_LABEL[mph]}"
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

    sep = "━" * 62
    print(sep)
    print("  3D Flood Search — Shape Morph Simulation")
    print(sep)
    print(f"  Agents:           {NUM_AGENTS}")
    print(f"  Comm range:       {COMM_RANGE}")
    print(f"  Vision range:     {VISION_RANGE}")
    print(f"  Speed:            {SPEED}")
    print(f"  Deploy interval:  every {DEPLOY_INTERVAL} steps")
    print(f"  Max steps:        {MAX_STEPS}")
    print(f"  Heart scale:      {HEART_SCALE}")
    print(f"  Morph schedule:")
    for step, bid in MORPH_SCHEDULE:
        print(f"    step {step:4d}  →  {BOUNDARY_NAMES[bid]}")
    print()

    print("Sampling shape surfaces …")
    surfaces: dict = {}
    for bid in range(N_SHAPES):
        sx, sy, sz   = sample_surface(bid)
        surfaces[bid] = (sx, sy, sz)
        print(f"  {BOUNDARY_NAMES[bid]:8s}: {len(sx):,} surface points")

    print("\nRunning simulation …")
    sim     = Simulation()
    history = sim.run(MAX_STEPS, RECORD_EVERY)
    print(f"  {len(history)} frames captured")

    print("\nRendering animation …")
    build_animation(history, surfaces, save_path)


if __name__ == "__main__":
    main()

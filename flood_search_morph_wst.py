"""
3D Flood Search Simulation — Shape Morph  (Westlake University edition)
========================================================================
Sphere → WHU logo transition using a *dual-entrance* flood strategy.

The Westlake University (西湖大学) logo consists of two topologically
disconnected regions:
  • TOP  – a wide shallow arch (rainbow arc)
  • BOT  – a W shape (two U-horseshoes + three vertical bars)

A single-entrance flood fill cannot reliably reach both regions because
there is no continuous path between them.  The solution is to plant TWO
rank-0 entrance agents simultaneously when morphing to WHU:

  ENTRANCE_BOT = [0, 0,  0.0]  – centre of the W (also inside the sphere)
  ENTRANCE_TOP = [0, 0,  2.1]  – inside the arch (top of the sphere)

Morph phases (per simulation tick):
  0 – Normal flood:     standard flood-search inside current boundary
  1 – Propagating:      new boundary ID spreads along rank chain (1 hop/tick)
  2 – Contracting:      agents outside new boundary move toward nearest entrance
  3 – Re-flood:         flood-search resumes from BOTH entrances simultaneously

Predefined shapes  (boundary ID → name):
  0 – Sphere  (starting shape)
  1 – WHU     (Westlake University logo: arch on top + W below)

Default schedule:  Sphere  →  WHU  (dual-entrance transition at step 2000)

Usage:
    python flood_search_morph_wst.py                # interactive animation
    python flood_search_morph_wst.py output.mp4     # save as MP4  (needs ffmpeg)
    python flood_search_morph_wst.py output.gif     # save as GIF  (needs pillow)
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

NUM_AGENTS      = 1000         # dense fill for sphere (r=3) and WHU logo
COMM_RANGE      = 0.90
VISION_RANGE    = 0.60
SPEED           = 0.05
DEPLOY_INTERVAL = 3
HEART_SCALE     = 2.0          # controls WHU logo geometry only
SPHERE_RADIUS   = 3.0          # sphere is larger than the WHU logo
RECORD_EVERY    = 5
ANIM_MS         = 40
SURFACE_RES     = 32
MAX_STEPS       = 8000

# ── Entrance points ──────────────────────────────────────────────────────────
#
# SPHERE phase  (agent-0, permanent):
#   ENTRANCE_BOT = sphere bottom — flood rises visually from bottom to top
#
# WHU phase  (deployed at morph time):
#   WHU_BOT_POS  = [0, 0, 0] inside W centre bar — new BOT rank-0 root
#   ENTRANCE_TOP = [0, 0, 2.45] inside arch     — TOP rank-0 root
#
# When morphing to WHU, agent-0 (sphere bottom) retires from BFS and
# WHU_BOT_POS becomes the new BOT root, ensuring contraction leads INTO
# the W region rather than down toward the sphere bottom (outside WHU).
ENTRANCE_BOT = np.array([0.0, 0.0, -SPHERE_RADIUS])   # very bottom of sphere
# WHU_BOT_POS: deepest symmetric inside point of WHU (x=0 axis).
# At x=0 the two horseshoes (centres xn=±0.44, r_out=0.57) overlap.
# Deepest z on x=0:  zn = cz − √(r_out²−xn_hs²) = −0.15 − √(0.3249−0.1936) = −0.512
# Use 90 % of that depth to stay clearly inside the ring:  zn ≈ −0.476 → z ≈ −0.95
WHU_BOT_POS  = np.array([0.0, 0.0, -0.95])             # very bottom of WHU W shape ✓
ENTRANCE_TOP = np.array([0.0, 0.0,  2.45])             # inside WHU arch ✓
ENTRANCE     = ENTRANCE_BOT                             # backward-compat alias

# Boundary IDs that require a second (top) entrance during morph
DUAL_ENTRANCE_BIDS: frozenset[int] = frozenset({1})   # BID_WHU = 1

_rng    = np.random.default_rng(42)
INF_RANK = 9_999

_N_TANG = 24     # tangential slide candidates
_N_RAND = 12     # pure random fallback candidates
_N_CAND = _N_TANG + _N_RAND

_HS = HEART_SCALE    # short alias used in hot-path functions

# Morph schedule: list of (trigger_step, new_boundary_id) pairs
# BID_WHU = 1 uses the dual-entrance mechanism automatically.
MORPH_SCHEDULE: list[tuple[int, int]] = [
    (4000, 1),   # Sphere → WHU  (dual-entrance: arch + W filled simultaneously)
]


# ══════════════════════════════════════════════════════════════════════════════
# Boundary IDs
# ══════════════════════════════════════════════════════════════════════════════

BID_SPHERE = 0
BID_WHU    = 1
N_SHAPES   = 2

BOUNDARY_NAMES  = {0: "Sphere", 1: "WHU"}
BOUNDARY_COLORS = {0: "#2266dd", 1: "#1a4fa0"}


# ══════════════════════════════════════════════════════════════════════════════
# Shape implicit / membership functions
# ══════════════════════════════════════════════════════════════════════════════
#
# Convention: inside_*(pts) accepts an (n, 3) array and returns a boolean (n,).
#   Sphere – radius = _HS = 2.0 → ENTRANCE_BOT at origin is inside ✓
#   WHU    – centre bar contains ENTRANCE_BOT; arch contains ENTRANCE_TOP ✓


def inside_sphere_array(pts: np.ndarray) -> np.ndarray:
    """Vectorised sphere membership: x²+y²+z² ≤ SPHERE_RADIUS²."""
    return (pts ** 2).sum(axis=1) <= SPHERE_RADIUS ** 2


def inside_whu_array(pts: np.ndarray) -> np.ndarray:
    """
    Westlake University (西湖大学) logo implicit function — 3-D slab.

    Profile in the x-z plane (coordinates normalised by _HS):

      TOP  — rainbow arch (wide shallow annular arc)
             Large circle centred at (xn=0, zn=−1.5).
             Inner radius 2.70 → arch bottom at zn=1.20 (at xn=0).
             Outer radius 3.00 → arch top  at zn=1.50 (at xn=0).
             Clipped to zn ≥ 1.20 and |xn| ≤ 0.88.
             ENTRANCE_TOP = [0, 0, 2.45] (zn=1.225) is inside.  ✓

      BOTTOM — W shape (two U-horseshoes + three vertical bars)
             Bars top at zn = 0.75.  Gap to arch ≈ 0.45 (0.9 real units).
             Horseshoe centres at xn = ±0.44, level cz = −0.15.
             Centre bar runs only from cz to 0.75 — does NOT pierce below the W.
             ENTRANCE_BOT = [0, 0, 0] (zn=0) is inside centre bar.  ✓

    All coordinates normalised by _HS before geometry tests.
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    xn = x / _HS
    zn = z / _HS

    in_slab = np.abs(y) <= 0.25 * _HS

    # ── TOP: rainbow arch ─────────────────────────────────────────────
    # Annular sector of a large circle centred far below.
    # r_in=2.70 → inner edge; r_out=3.00 → outer edge.
    # The zn ≥ 1.20 clip creates the flat bottom of the arch.
    r2_arch = xn ** 2 + (zn + 1.50) ** 2
    top_arch = (
        (r2_arch >= 2.70 ** 2) & (r2_arch <= 3.00 ** 2)
        & (zn >= 1.20)
        & (np.abs(xn) <= 0.88)
    )

    # ── BOTTOM: W shape ───────────────────────────────────────────────
    cz = -0.15   # zn level of horseshoe centres (bottom of vertical bars)

    # Three vertical bars — all flush with the same top (zn=0.75).
    # Centre bar is NOT extended below cz; no deep anchor needed since
    # ENTRANCE_BOT is at zn=0, which is well inside [cz, 0.75].
    left_bar   = (xn >= -1.00) & (xn <= -0.72) & (zn >= cz) & (zn <= 0.75)
    right_bar  = (xn >=  0.72) & (xn <=  1.00) & (zn >= cz) & (zn <= 0.75)
    center_bar = (xn >= -0.15) & (xn <=  0.15) & (zn >= cz) & (zn <= 0.75)

    # Left horseshoe: lower semicircle of an annular ring.
    # Centre at (xn=−0.44, zn=cz).  Outer radius 0.57 aligns with bar
    # outer edges; inner radius 0.28 defines the U hollow.
    r2_l  = (xn + 0.44) ** 2 + (zn - cz) ** 2
    left_u = (r2_l >= 0.28 ** 2) & (r2_l <= 0.57 ** 2) & (zn <= cz)

    # Right horseshoe (mirror).
    r2_r   = (xn - 0.44) ** 2 + (zn - cz) ** 2
    right_u = (r2_r >= 0.28 ** 2) & (r2_r <= 0.57 ** 2) & (zn <= cz)

    double_u = left_bar | center_bar | right_bar | left_u | right_u

    return in_slab & (top_arch | double_u)


def inside_for_bid(pts: np.ndarray, bid: int) -> np.ndarray:
    """Dispatch to the correct vectorised membership function for `bid`."""
    if bid == BID_SPHERE:
        return inside_sphere_array(pts)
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
    if bid == BID_SPHERE:
        u  = np.linspace(0, 2 * np.pi, resolution * 2)
        v  = np.linspace(0, np.pi,     resolution)
        uu, vv = np.meshgrid(u, v)
        sx = SPHERE_RADIUS * np.sin(vv) * np.cos(uu)
        sy = SPHERE_RADIUS * np.sin(vv) * np.sin(uu)
        sz = SPHERE_RADIUS * np.cos(vv)
        return sx.ravel(), sy.ravel(), sz.ravel()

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
        # +3: slots reserved for WHU_BOT entrance, ENTRANCE_TOP, and safety buffer
        N = NUM_AGENTS + 3
        self.pos       = np.zeros((N, 3), dtype=float)
        self.agent_bid = np.full(N, BID_SPHERE, dtype=int)   # start as sphere
        self.step      = 0
        self.n         = 0

        self.morph_phase: int = 0
        self.target_bid:  int = BID_SPHERE

        # ── Dual-rank arrays ──────────────────────────────────────────────────
        # rank_bot / sup_bot  — BFS from agent-0  (ENTRANCE_BOT)
        # rank_top / sup_top  — BFS from _top_ent_idx (ENTRANCE_TOP)
        # rank / superior     — merged view: min(rank_bot, rank_top) + its sup
        self.rank_bot  = np.full(N, INF_RANK, dtype=int)
        self.rank_top  = np.full(N, INF_RANK, dtype=int)
        self.sup_bot   = np.full(N, -1,       dtype=int)
        self.sup_top   = np.full(N, -1,       dtype=int)
        self.rank      = np.full(N, INF_RANK, dtype=int)   # merged
        self.superior  = np.full(N, -1,       dtype=int)   # merged

        # Index of extra entrance agents; -1 = not yet deployed
        self._top_ent_idx: int = -1   # ENTRANCE_TOP  (arch)
        self._whu_bot_idx: int = -1   # WHU_BOT_POS   (W centre bar)
        # After WHU contracting finishes, agent-0 (sphere bottom) is removed so
        # re-flood cannot route through it — only WHU_BOT + ENTRANCE_TOP remain.
        self._sphere_entrance_removed: bool = False

        self._deploy(entrance=True)    # agent-0 = sphere bottom (deleted at WHU reflood)

    # ── Deployment ────────────────────────────────────────────────────────────

    def _deploy(self, entrance: bool = False) -> None:
        i = self.n
        if entrance:
            self.pos[i]       = ENTRANCE_BOT
            self.rank_bot[i]  = 0;  self.sup_bot[i] = 0
            self.rank_top[i]  = INF_RANK;  self.sup_top[i] = -1
            self.rank[i]      = 0;  self.superior[i] = 0
            self.agent_bid[i] = self.target_bid
        else:
            # For dual-entrance targets alternate spawning near the two WHU roots
            # (W centre bar and arch) — NOT near the sphere-bottom entrance.
            if self.target_bid in DUAL_ENTRANCE_BIDS and self._top_ent_idx >= 0:
                ent = ENTRANCE_TOP if (self.n % 2 == 0) else WHU_BOT_POS
            else:
                ent = ENTRANCE_BOT

            for _ in range(300):
                p = ent + _rng.standard_normal(3) * 0.10
                if inside_for_bid(p[None], self.target_bid)[0]:
                    break
            else:
                p = ent.copy()
            self.pos[i]       = p
            self.rank_bot[i]  = INF_RANK;  self.sup_bot[i] = -1
            self.rank_top[i]  = INF_RANK;  self.sup_top[i] = -1
            self.rank[i]      = INF_RANK;  self.superior[i] = -1
            self.agent_bid[i] = self.target_bid
        self.n += 1

    def _deploy_entrance_top(self) -> None:
        """
        Plant a permanent rank-0 agent at ENTRANCE_TOP.
        Called once when morphing to a dual-entrance target (BID_WHU).
        The agent is self-superior (like agent-0) so its rank never changes.
        """
        if self._top_ent_idx >= 0:
            return          # already deployed
        if self.n >= len(self.pos):
            # This would silently disable the dual-entrance mechanism — raise loudly.
            raise RuntimeError(
                f"Agent array full (n={self.n}) — cannot deploy top entrance. "
                "Increase NUM_AGENTS buffer in __init__."
            )
        # Wipe all sphere-phase TOP ranks (should already be INF_RANK, but
        # a clean reset guarantees re-flood always starts from ENTRANCE_TOP only).
        self.rank_top[:self.n] = INF_RANK
        self.sup_top[:self.n]  = -1

        i = self.n
        self.pos[i]       = ENTRANCE_TOP
        self.rank_bot[i]  = INF_RANK;  self.sup_bot[i] = -1
        self.rank_top[i]  = 0;         self.sup_top[i] = i   # self-root
        self.rank[i]      = 0;         self.superior[i] = i
        self.agent_bid[i] = self.target_bid
        self._top_ent_idx = i
        self.n += 1
        print(f"  [step {self.step}] Top entrance deployed at {ENTRANCE_TOP} (agent {i})")

    def _deploy_whu_bot(self) -> None:
        """
        Plant a permanent rank-0 BOT agent at WHU_BOT_POS (bottom of WHU W shape).
        Called once when morphing to BID_WHU.

        Critical side-effect — FULL RANK_BOT RESET:
          All existing rank_bot / sup_bot values (accumulated during the sphere
          flood phase) are wiped to INF_RANK / -1 before the new root is set.
          This is necessary because sphere-phase ranks persist in the arrays and
          would otherwise keep routing agents toward the sphere-bottom entrance
          (agent-0 at z = -SPHERE_RADIUS) during the WHU re-flood, instead of
          toward WHU_BOT_POS and ENTRANCE_TOP.

          After the reset the BOT BFS restarts cleanly from WHU_BOT_POS so that
          every re-flood hop leads agents into the W region of the logo.
        """
        if self._whu_bot_idx >= 0:
            return
        if self.n >= len(self.pos):
            raise RuntimeError(
                f"Agent array full (n={self.n}) — cannot deploy WHU bot entrance."
            )

        # ── Wipe all sphere-phase BOT ranks so the new BFS starts clean ──────
        # rank_top is already all-INF_RANK (ENTRANCE_TOP not deployed yet),
        # so the merged rank/superior will also reset automatically next tick.
        self.rank_bot[:self.n] = INF_RANK
        self.sup_bot[:self.n]  = -1

        # ── Deploy the new rank-0 BOT root inside WHU ─────────────────────────
        i = self.n
        self.pos[i]       = WHU_BOT_POS
        self.rank_bot[i]  = 0;  self.sup_bot[i] = i    # self-root
        self.rank_top[i]  = INF_RANK;  self.sup_top[i] = -1
        self.rank[i]      = 0;  self.superior[i] = i
        self.agent_bid[i] = self.target_bid
        self._whu_bot_idx = i
        self.n += 1
        print(f"  [step {self.step}] WHU-bot entrance deployed at {WHU_BOT_POS} "
              f"(agent {i}) — rank_bot fully reset")

    def _remove_sphere_entrance_agent(self) -> None:
        """
        Physically delete agent index 0 (sphere-bottom entrance) by compacting
        the active prefix [0 .. n-1] left by one slot.  All indices > 0 shift down.

        Must run *after* contracting completes and *before* re-flood rank rebuild,
        so no superior chain can ever point at the removed sphere entrance again.
        """
        if self._sphere_entrance_removed or self.n <= 1:
            return
        n = self.n
        # Shift agents 1 .. n-1 → 0 .. n-2
        self.pos[0 : n - 1]       = self.pos[1:n].copy()
        self.rank_bot[0 : n - 1]   = self.rank_bot[1:n].copy()
        self.rank_top[0 : n - 1]   = self.rank_top[1:n].copy()
        self.sup_bot[0 : n - 1]    = self.sup_bot[1:n].copy()
        self.sup_top[0 : n - 1]    = self.sup_top[1:n].copy()
        self.rank[0 : n - 1]       = self.rank[1:n].copy()
        self.superior[0 : n - 1]   = self.superior[1:n].copy()
        self.agent_bid[0 : n - 1]  = self.agent_bid[1:n].copy()
        self.n = n - 1
        # Fix entrance indices (they were always > 0)
        if self._whu_bot_idx > 0:
            self._whu_bot_idx -= 1
        if self._top_ent_idx > 0:
            self._top_ent_idx -= 1
        self._sphere_entrance_removed = True
        print(
            f"  [step {self.step}] Sphere entrance (old agent 0) removed; "
            f"n={self.n}  WHU_BOT@{self._whu_bot_idx}  TOP@{self._top_ent_idx}"
        )

    def _recompute_dual_ranks_until_converged(self, n: int) -> None:
        """
        Full synchronous BFS from the two WHU roots only, repeated until ranks
        stabilise.  Then merge into rank / superior for re-flood.

        This runs once right after sphere entrance removal so every agent's
        superior chain terminates at WHU_BOT_POS or ENTRANCE_TOP — never the
        deleted sphere bottom.
        """
        wb = self._whu_bot_idx
        tt = self._top_ent_idx
        if wb < 0 or tt < 0 or n < 2:
            return

        self.rank_bot[:n] = INF_RANK
        self.sup_bot[:n]  = -1
        self.rank_top[:n] = INF_RANK
        self.sup_top[:n]  = -1
        self.rank_bot[wb] = 0
        self.sup_bot[wb]  = wb
        self.rank_top[tt] = 0
        self.sup_top[tt]  = tt

        pos = self.pos[:n]
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        in_comm = (dist > 0) & (dist <= COMM_RANGE)

        max_it = max(n, 64)
        it_done = 0
        for it in range(max_it):
            it_done = it + 1
            prev_bot = self.rank_bot[:n].copy()
            prev_top = self.rank_top[:n].copy()

            for i in range(n):
                if i == wb:
                    continue
                nb = in_comm[i]
                if not nb.any():
                    continue
                idx  = np.nonzero(nb)[0]
                nr   = prev_bot[idx]
                best = nr.argmin()
                cand = int(nr[best]) + 1
                if cand < self.rank_bot[i]:
                    self.rank_bot[i] = cand
                    self.sup_bot[i]  = idx[best]

            for i in range(n):
                if i == tt:
                    continue
                nb = in_comm[i]
                if not nb.any():
                    continue
                idx  = np.nonzero(nb)[0]
                nr   = prev_top[idx]
                best = nr.argmin()
                cand = int(nr[best]) + 1
                if cand < self.rank_top[i]:
                    self.rank_top[i] = cand
                    self.sup_top[i]  = idx[best]

            if np.array_equal(prev_bot, self.rank_bot[:n]) and np.array_equal(
                prev_top, self.rank_top[:n]
            ):
                break

        use_top           = self.rank_top[:n] < self.rank_bot[:n]
        self.rank[:n]     = np.where(use_top, self.rank_top[:n], self.rank_bot[:n])
        self.superior[:n] = np.where(use_top, self.sup_top[:n],  self.sup_bot[:n])
        print(
            f"  [step {self.step}] Dual ranks rebuilt from WHU entrances only "
            f"({it_done} sweep(s), max {max_it})"
        )

    # ── Morph API ─────────────────────────────────────────────────────────────

    def morph_to(self, new_bid: int) -> None:
        """
        Inject a new boundary at the entrance and start Phase 1 (propagation).
        The entrance agent immediately adopts the new boundary; its subordinates
        will adopt it one hop per tick as the propagation front advances.

        For dual-entrance targets (e.g. BID_WHU) an additional rank-0 agent is
        planted at ENTRANCE_TOP so that the top arch and the bottom W are seeded
        simultaneously from the very first propagation step.
        """
        if new_bid == self.target_bid and self.morph_phase == 0:
            return
        self.target_bid      = new_bid
        self.morph_phase     = 1
        self.agent_bid[0]    = new_bid    # bottom entrance leads the wave
        print(
            f"\n  [step {self.step}] Morph → {BOUNDARY_NAMES[new_bid]}  "
            f"(Phase 1: propagating boundary)"
        )
        if new_bid in DUAL_ENTRANCE_BIDS:
            self._deploy_whu_bot()        # new BOT root inside W; retires sphere bottom
            self._deploy_entrance_top()   # new TOP root inside arch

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

        # ── Synchronous dual-rank update ──────────────────────────────────────
        # Two independent BFS waves run in parallel each tick:
        #   BOT BFS  – rooted at agent 0        (ENTRANCE_BOT)
        #   TOP BFS  – rooted at _top_ent_idx   (ENTRANCE_TOP, if deployed)
        # Previous-tick copies are taken together so each wave advances exactly
        # one hop per tick (synchronous / lock-step propagation).
        prev_bot = self.rank_bot[:n].copy()
        prev_top = self.rank_top[:n].copy()
        in_comm  = (dist > 0) & (dist <= COMM_RANGE)   # (n, n) bool
        top_ent  = self._top_ent_idx

        # BOT BFS — skip _whu_bot_idx (rank_bot=0 root).  Agent 0 is included
        # during the sphere phase (stays rank 0); after sphere entrance removal
        # index 0 is an ordinary agent and must participate in BFS.
        whu_bot = self._whu_bot_idx
        for i in range(n):
            if i == whu_bot:
                continue
            nb = in_comm[i]
            if not nb.any():
                continue
            idx  = np.nonzero(nb)[0]
            nr   = prev_bot[idx]
            best = nr.argmin()
            cand = int(nr[best]) + 1
            if cand < self.rank_bot[i]:
                self.rank_bot[i] = cand
                self.sup_bot[i]  = idx[best]

        # TOP BFS — skip top_ent (fixed root); only runs once deployed
        if top_ent >= 0:
            for i in range(n):
                if i == top_ent:
                    continue
                nb = in_comm[i]
                if not nb.any():
                    continue
                idx  = np.nonzero(nb)[0]
                nr   = prev_top[idx]
                best = nr.argmin()
                cand = int(nr[best]) + 1
                if cand < self.rank_top[i]:
                    self.rank_top[i] = cand
                    self.sup_top[i]  = idx[best]

        # Merge: each agent uses whichever entrance is topologically closer
        use_top           = self.rank_top[:n] < self.rank_bot[:n]
        self.rank[:n]     = np.where(use_top, self.rank_top[:n], self.rank_bot[:n])
        self.superior[:n] = np.where(use_top, self.sup_top[:n],  self.sup_bot[:n])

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
        Agents outside the new boundary move one SPEED step toward the nearest
        valid entrance.

        For dual-entrance targets (e.g. BID_WHU) each outside agent independently
        chooses between ENTRANCE_BOT and ENTRANCE_TOP based on Euclidean distance:
          • agents in the upper hemisphere move toward ENTRANCE_TOP → fill the arch
          • agents in the lower / central zone move toward ENTRANCE_BOT → fill the W

        For single-entrance targets the original superior-chain logic is used.
        """
        in_new   = inside_mixed(pos, bids)   # (n,) — all bids == target_bid now
        outside  = ~in_new
        # Pin sphere-bottom entrance (agent 0) only while it still exists
        if not self._sphere_entrance_removed:
            outside[0] = False

        dual = self.target_bid in DUAL_ENTRANCE_BIDS and self._top_ent_idx >= 0
        if dual:
            outside[self._top_ent_idx] = False   # top entrance is fixed
            if self._whu_bot_idx >= 0:
                outside[self._whu_bot_idx] = False   # WHU bot entrance is fixed

        out_idx = np.nonzero(outside)[0]

        if dual:
            # Rank-based routing: each agent follows its topologically closest
            # entrance chain (rank_bot vs rank_top) — no Euclidean guessing.
            rbot   = self.rank_bot[out_idx]   # (m,)
            rtop   = self.rank_top[out_idx]   # (m,)
            go_top = rtop < rbot              # (m,) bool

            for k, i in enumerate(out_idx):
                if go_top[k]:
                    sup_i    = int(self.sup_top[i])
                    fallback = ENTRANCE_TOP
                else:
                    sup_i    = int(self.sup_bot[i])
                    fallback = WHU_BOT_POS   # never pull toward sphere bottom
                if 0 <= sup_i < n:
                    diff = self.pos[sup_i] - self.pos[i]
                    d    = np.linalg.norm(diff)
                    if d > 1e-9:
                        self.pos[i] += diff / d * SPEED
                        continue
                # Superior not reachable yet → head directly to entrance point
                diff = fallback - self.pos[i]
                d    = np.linalg.norm(diff)
                if d > 1e-9:
                    self.pos[i] += diff / d * SPEED
        else:
            for i in out_idx:
                sup_i = int(sup_n[i])
                if 0 <= sup_i < n:
                    diff = self.pos[sup_i] - self.pos[i]
                    d    = np.linalg.norm(diff)
                    if d > 1e-9:
                        self.pos[i] += diff / d * SPEED
                        continue
                # Fallback: no valid superior → head straight to bottom entrance
                diff = ENTRANCE_BOT - self.pos[i]
                d    = np.linalg.norm(diff)
                if d > 1e-9:
                    self.pos[i] += diff / d * SPEED

        # Transition: ≥ 99 % of agents inside new boundary → re-flood
        in_new_after = inside_mixed(self.pos[:n], self.agent_bid[:n])
        if np.mean(in_new_after) >= 0.99:
            self.morph_phase = 3
            # WHU dual: delete sphere entrance, then full rank rebuild so re-flood
            # only ever traces to WHU_BOT + ENTRANCE_TOP (not z = −SPHERE_RADIUS).
            if (
                self.target_bid in DUAL_ENTRANCE_BIDS
                and self._whu_bot_idx >= 0
                and self._top_ent_idx >= 0
                and not self._sphere_entrance_removed
            ):
                self._remove_sphere_entrance_agent()
                self._recompute_dual_ranks_until_converged(self.n)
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
        sc.set_visible(bid == BID_SPHERE)    # start showing Sphere
        surf_scats[bid] = sc

    # ── Entrance markers ───────────────────────────────────────────────────
    # Sphere bottom entrance — always visible as the starting anchor
    ax.scatter(
        *ENTRANCE_BOT, c="#00ff88", s=120, marker="*",
        zorder=10, depthshade=False, label="Sphere entrance (bottom)",
    )
    # WHU bot entrance at [0,0,0] — shown only during WHU phase
    whu_bot_scat = ax.scatter(
        *WHU_BOT_POS, c="#00ff88", s=120, marker="*",
        zorder=10, depthshade=False, label="WHU entrance BOT (W bar)",
    )
    whu_bot_scat.set_visible(False)
    # WHU top entrance inside arch — shown only during WHU phase
    top_scat = ax.scatter(
        *ENTRANCE_TOP, c="#ff9900", s=120, marker="*",
        zorder=10, depthshade=False, label="WHU entrance TOP (arch)",
    )
    top_scat.set_visible(False)

    # ── Agent scatter ──────────────────────────────────────────────────────
    pos0, r0, *_ = history[0]
    c0   = np.nan_to_num(r0, nan=0.0)
    scat = ax.scatter(
        pos0[:, 0], pos0[:, 1], pos0[:, 2],
        c=c0, cmap="plasma", vmin=0, vmax=vmax,
        s=22, depthshade=True, zorder=5,
    )


    # ── Axis style ─────────────────────────────────────────────────────────
    # Sphere radius=3 sets the lateral extent; z covers [-3, ~3.5] for WHU arch.
    lim      = SPHERE_RADIUS * 1.2    # ±3.6 — sphere + a little breathing room
    zlim_bot = -SPHERE_RADIUS * 1.1   # -3.3
    zlim_top =  SPHERE_RADIUS * 1.2   # +3.6 — WHU arch top ≈ 3.0, fits here
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(zlim_bot, zlim_top)
    # Force equal x/y physical size so the sphere looks round.
    ax.set_box_aspect([1, 1, (zlim_top - zlim_bot) / (2 * lim)])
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

        # ── WHU entrance visibility — only when WHU is active ─────────────
        top_scat.set_visible(tbid == BID_WHU)
        whu_bot_scat.set_visible(tbid == BID_WHU)

        # ── Camera rotation ───────────────────────────────────────────────
        ax.view_init(elev=22, azim=-60 + frame * 0.25)

        # ── Title ─────────────────────────────────────────────────────────
        step  = frame * RECORD_EVERY
        pct   = n_agents / NUM_AGENTS * 100
        dual_note = "  |  ⬆ Dual-entrance (arch+W)" if tbid == BID_WHU else ""
        title.set_text(
            f"3D Flood Search  ·  Sphere → WHU  (Westlake University)\n"
            f"Step {step:4d}  |  {n_agents}/{NUM_AGENTS} agents ({pct:.0f}%)"
            f"  |  Shape: {BOUNDARY_NAMES[tbid]}  |  {_PHASE_LABEL[mph]}{dual_note}"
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
    print("  3D Flood Search — Sphere → WHU  (Westlake University)")
    print(sep)
    print(f"  Agents:           {NUM_AGENTS}")
    print(f"  Comm range:       {COMM_RANGE}")
    print(f"  Vision range:     {VISION_RANGE}")
    print(f"  Speed:            {SPEED}")
    print(f"  Deploy interval:  every {DEPLOY_INTERVAL} steps")
    print(f"  Max steps:        {MAX_STEPS}")
    print(f"  Scale:            {HEART_SCALE}")
    print(f"  Entrance BOT:     {ENTRANCE_BOT}  (W centre bar / sphere centre)")
    print(f"  Entrance TOP:     {ENTRANCE_TOP}  (WHU arch — deployed at morph)")
    print(f"  Morph schedule:")
    for step, bid in MORPH_SCHEDULE:
        dual_tag = "  [dual-entrance]" if bid in DUAL_ENTRANCE_BIDS else ""
        print(f"    step {step:4d}  →  {BOUNDARY_NAMES[bid]}{dual_tag}")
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

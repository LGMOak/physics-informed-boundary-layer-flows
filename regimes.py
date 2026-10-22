"""Single source of truth for how each angle was used in training (degrees).
Import this from vis.py, analysis.py and compare_with_pinn.py so the labels cannot drift apart."""
import numpy as np

ALPHA_MIN, ALPHA_MAX = -9.0, 9.0
PDE_ALPHA_STEP = 0.5                                      # PDE residual enforced on this grid over the whole range

SUPERVISED   = (-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0)     # PDE + wall-pressure data
PHYSICS_ONLY = (-4.5, -1.5, 1.5, 4.5)                     # PDE only (on the 0.5 deg grid, no wall data)
UNSEEN       = (2.25, 5.25, 6.75)                         # neither loss term; OpenFOAM used for evaluation only

TIERS  = ("supervised", "physics", "unseen")
LABEL  = {"supervised": "PDE + data", "physics": "PDE only", "unseen": "unseen"}
MARKER = {"supervised": "o", "physics": "s", "unseen": "D"}


def _in(a, group):
    return any(abs(a - g) < 1e-6 for g in group)


def on_pde_grid(a):
    k = a / PDE_ALPHA_STEP
    return abs(k - round(k)) < 1e-6


# guard against mislabelling: unseen angles must be OFF the PDE grid, the other tiers ON it
assert all(on_pde_grid(a) for a in SUPERVISED + PHYSICS_ONLY)
assert not any(on_pde_grid(a) for a in UNSEEN)
assert not set(SUPERVISED) & set(PHYSICS_ONLY)

ALL_ALPHAS = sorted(SUPERVISED + PHYSICS_ONLY + UNSEEN)


def regime(a):
    if _in(a, SUPERVISED):   return "supervised"
    if _in(a, PHYSICS_ONLY): return "physics"
    if _in(a, UNSEEN):       return "unseen"
    return "extrap" if not (ALPHA_MIN <= a <= ALPHA_MAX) else "unlisted"   # "unlisted" = labelling bug


def group_stats(per_alpha, keys, title=""):
    """per_alpha: {alpha: {key: float}}. Prints per-angle values and min/mean/max per tier.
    Returns {tier: {key: (min, mean, max, n)}}."""
    out = {}
    if title: print(f"\n{title}")
    print(f"{'tier':<12}{'n':>3}  " + "  ".join(f"{k:>25}" for k in keys))
    for tier in TIERS + ("extrap",):
        al = [a for a in sorted(per_alpha) if regime(a) == tier]
        if not al: continue
        out[tier] = {}
        cells = []
        for k in keys:
            v = np.array([per_alpha[a][k] for a in al], float)
            out[tier][k] = (v.min(), v.mean(), v.max(), len(v))
            cells.append(f"{v.min():8.4f}/{v.mean():8.4f}/{v.max():8.4f}")
        print(f"{LABEL.get(tier, tier):<12}{len(al):3d}  " + "  ".join(f"{c:>25}" for c in cells))
    print("(each cell: min / mean / max over the angles in that tier)")
    bad = [a for a in per_alpha if regime(a) == "unlisted"]
    if bad: print(f"WARNING: angles in no tier: {bad}")
    return out
"""Where the floor meets a side wall, as a ray through the vanishing point.

In one-point perspective the floor/side-wall junction is parallel to the room's
depth axis in 3D, so in the image it is a ray *through the vanishing point*.
That makes it one unknown, its angle, rather than a two-parameter line - and
the back wall's bottom corners sit on these two rays, where the junction stops
running toward the VP and turns horizontal.

Finding it as an *edge* does not work on paintings: Van Gogh paints the base of
his bedroom wall as a change of colour with no line along it, while painting
the bed in front of it with a hard black outline. So the junction is traced as
a colour step instead. Each sampled column contributes several candidate steps,
and the rays vote: furniture does not line up on a ray through the vanishing
point, so it cannot outvote the junction even when its steps are stronger.

Measured against the eleven annotated scenes (`scripts/eval_floor_rays.py`),
this locates the junction to within a few pixels on the photographs and the
synthetic room, and on about half the paintings:

    hallway            left   -2 px    right  +16 px
    hallway_auto       left   +7 px    right   +5 px
    furnished_room     left   +4 px    right   -4 px
    st_augustine       left  -55 px    right   -5 px
    arnolfini                          right  -41 px
    last_supper                        right  +78 px

and is wrong by hundreds of pixels on the rest (Las Meninas, the Night Cafe,
the School of Athens, and the side of each painting not listed), without the
confidence weight telling the two apart. It is therefore NOT wired into
`find_back_wall`: as an extra score term it trades one painting for another
(Arnolfini 0.18 -> 0.67, the Night Cafe 0.63 -> 0.30, mean IoU 0.630 -> 0.636,
i.e. nothing). See README, "Where the floor meets the wall".
"""

import numpy as np


def column_steps(lab: np.ndarray, xs, y0: int, y1: int, k: int = 6, keep: int = 6) -> np.ndarray:
    """Local colour steps down each column x in `xs`, between rows y0 and y1.

    The step at row y is the distance between the mean Lab colour of the k rows
    above it and the k rows below. Returns up to `keep` local maxima per column
    as (x, y, strength), so a column crossed by furniture still offers the real
    junction as one of its candidates.
    """
    out = []
    for x in xs:
        col = lab[y0:y1, int(x), :].astype(np.float64)
        n = len(col)
        if n < 4 * k:
            continue
        c = np.cumsum(np.vstack([np.zeros(3), col]), axis=0)
        i = np.arange(k, n - k)
        above = (c[i] - c[i - k]) / k
        below = (c[i + k] - c[i]) / k
        s = np.linalg.norm(below - above, axis=1)
        peak = (s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:])
        idx = np.nonzero(peak)[0] + 1
        if not len(idx):
            continue
        for j in idx[np.argsort(-s[idx])[:keep]]:
            out.append((x, y0 + i[j], s[j]))
    return np.array(out, float) if out else np.zeros((0, 3))


def floor_ray(lab: np.ndarray, vp, side: str, frac: float = 0.18, n_cols: int = 36,
              tol_deg: float = 1.5, min_cols: int = 5):
    """Angle at the vanishing point of the floor/<side>-wall junction.

    `side` is "left" or "right". Columns are sampled from the outer `frac` of
    the image on that side, below the vanishing point's row, since that is
    where the junction is furthest from the back wall and least likely to be
    hidden. Returns (angle in radians, weight), or (nan, 0) when no angle
    collects at least `min_cols` columns. The weight is the fraction of
    sampled columns that put a colour step on the winning ray; it says how
    *consistent* the evidence is, not whether the ray is the right one.
    """
    h, w = lab.shape[:2]
    vx, vy = vp
    if side == "left":
        x0, x1 = 2, int(min(vx - 4, frac * w))
    elif side == "right":
        x0, x1 = int(max(vx + 4, w - frac * w)), w - 2
    else:
        raise ValueError(f"side must be 'left' or 'right', not {side!r}")
    if x1 - x0 < 8 or vy >= h - 20:
        return np.nan, 0.0

    xs = np.unique(np.linspace(x0, x1 - 1, n_cols).astype(int))
    P = column_steps(lab, xs, int(vy) + 2, h - 2)
    if len(P) < min_cols:
        return np.nan, 0.0

    ang = np.arctan2(P[:, 1] - vy, P[:, 0] - vx)
    wgt = P[:, 2]
    tol = np.radians(tol_deg)
    best = (0.0, np.nan, 0)
    for a in ang:
        m = np.abs(ang - a) < tol
        # one vote per column, so a column with six steps cannot carry a ray
        cols, inv = np.unique(P[m, 0], return_inverse=True)
        if len(cols) < min_cols:
            continue
        strength = np.zeros(len(cols))
        np.maximum.at(strength, inv, wgt[m])
        if strength.sum() > best[0]:
            best = (strength.sum(), float(np.average(ang[m], weights=wgt[m])), len(cols))
    if not np.isfinite(best[1]):
        return np.nan, 0.0
    return best[1], float(best[2] / len(xs))


def corner_on_ray(vp, theta: float, y: float) -> float:
    """Where the ray at angle `theta` from `vp` crosses row `y`: the x of the
    back wall's bottom corner on that side, if its bottom edge is at `y`."""
    t = np.tan(theta)
    if abs(t) < 1e-6:
        return np.nan
    return vp[0] + (y - vp[1]) / t

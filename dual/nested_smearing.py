"""Single-level full-angle, forward-cap and locality trial densities.

Mode identifiers are independent of the final level. Archive coordinates absorb the
fixed sigma_0^4 in the three cell columns, as in the archived physical spectrum.
"""

import json
from functools import lru_cache
from pathlib import Path

from global_spectrum import R, al, au, yl, yu, s0

ARCHIVE = Path(__file__).resolve().parent / "results" / "degree_study" / "historical"


@lru_cache(None)
def columns(level):
    """(family, patch, degree1, degree2), ordered so prolongation appends zeros."""
    if not isinstance(level, int) or level < 0:
        raise ValueError("the level must be a nonnegative integer")
    out = []
    for n in range(level + 1):
        for d in range(max(0, 2 * n - 1), 2 * n + 1):
            for family in ("full_W", "cap_W"):
                out.extend((family, 0, d - 2 * j, j) for j in range(d // 2 + 1))
            for patch in range(6):
                out.extend(("panel_W", patch, d - 2 * j, j) for j in range(d // 2 + 1))
        for p in range(n + 1):
            out.append(("global_Lambda", 0, p, n - p))
            out.extend(("cell_Lambda", cell, p, n - p) for cell in range(3))
    return tuple(out)


@lru_cache(None)
def geometry():
    # Use the stored decimal geometry on both sides of the bound. The upper
    # archive has all six windows; the lower archive uses its first four.
    ref = json.loads((ARCHIVE / "upper.json").read_text())
    panels = [(c, h) for c, h, k in ref["energy_modes"] if k == 0]
    return panels, {
        k: ref[k]
        for k in ("cap_breaks", "cap_fraction", "cap_alpha_limit", "locality_cells")
    }


def archive_modes(data):
    panels, fixed = geometry()
    if any(
        data[k] != fixed[k]
        for k in ("cap_fraction", "cap_alpha_limit", "locality_cells")
    ):
        raise ValueError(
            "archived weight uses different angular or locality coordinates"
        )
    out = {}
    for (e, ell), value in zip(
        data["external_modes"], data["external_coefficients"], strict=True
    ):
        c, h, k = data["energy_modes"][e]
        patch = panels.index((c, h))
        if ell % 2 or (R(c) > R(data["cap_breaks"][0])) != (patch >= 3):
            raise ValueError("archived angular chart does not match the hierarchy")
        out["panel_W", patch, k, ell // 2] = R(value)
    for (i, j, p, q), value in zip(
        data["locality_modes"], data["local_coefficients"], strict=True
    ):
        if not (0 <= i < 3 and j == 1):
            raise ValueError("unexpected archived locality cell")
        out["cell_Lambda", i, p, q] = R(value)
    return out


def pack(level, coefficients):
    ordered = columns(level)
    extra = {key for key, value in coefficients.items() if value != 0}.difference(
        ordered
    )
    if extra:
        raise ValueError(f"{len(extra)} nonzero modes exceed level {level}")
    return [coefficients.get(key, R(0)) for key in ordered]


def mass(level, weights):
    """Signed external mass, for densities with the normalized chart measures."""
    return sum(
        (
            val
            for (kind, _, k, j), val in zip(columns(level), weights, strict=True)
            if kind.endswith("_W") and k == j == 0
        ),
        R(0),
    )


def cap_geometry(s):
    """Opening cosine and width on the physical forward cap; m=1."""
    sigma = s - R(4) / 3
    w0 = -3 * al
    if sigma < w0:
        raise ValueError("energy on full-angle branch")
    x, h = s0 / sigma, al / sigma
    den = (1 - x) ** 2 * (1 - h)
    c = (max(R(0), 1 + 3 * h) / den).sqrt()
    width = (x * (x - 2) - 4 * h + x * (2 - x) * h) / (den * (1 + c))
    return c, width


def external_density(key, s, z):
    """Column of W per physical ds dz in units m=1."""
    family, patch, k, j = key
    if family not in ("full_W", "cap_W", "panel_W"):
        raise ValueError("expected an external mode")
    s, z = R(s), R(z)
    sigma = s - R(4) / 3
    switch = -3 * al + R(4) / 3
    if s <= 4 or z < 0 or z > 1:
        return R(0)
    if family == "full_W":
        if s >= switch:
            return R(0)
        q = ((s - 4) / (switch - 4)).sqrt()
        return (2 * q - 1).jacobi_p(k, 0, 1) * z.legendre_p(2 * j) / (switch - 4)
    if family == "cap_W":
        if s <= switch:
            return R(0)
        c, width = cap_geometry(s)
        if z < c:
            return R(0)
        t = (z - c) / width
        u = -3 * al / sigma
        return (
            7
            * u**7
            / sigma
            * (2 * u - 1).jacobi_p(k, 0, 6)
            * 2
            * t
            * (2 * t - 1).jacobi_p(j, 0, 1)
            / width
        )
    panels, fixed = geometry()
    center, half = map(R, panels[patch])
    w = sigma / s0
    x = (w - center) / half
    if abs(x) >= 1:
        return R(0)
    energy = 2 * (1 - x * x).sqrt() * x.chebyshev_u(k) / (R.pi() * half * s0)
    if patch < 3:
        return energy * z.legendre_p(2 * j)
    g = (1 - 1 / w) ** 2
    alpha = w * (1 - g * z * z) / (3 + g * z * z)
    forward = w * (1 - g) / (3 + g)
    length = R(fixed["cap_fraction"]) * (R(fixed["cap_alpha_limit"]) - forward)
    t = (alpha - forward) / length
    if t < 0 or t > 1:
        return R(0)
    jac = 8 * w * g * z / ((3 + g * z * z) ** 2 * length)
    return energy * 30 * t * t * (1 - t) ** 2 * (1 - 2 * t).jacobi_p(j, 2, 2) * jac


def locality_density(key, a, y):
    """Column per da dy, including fixed archived units in the localized columns."""
    family, cell, p, q = key
    a, y = R(a), R(y)
    if not (al < a < au and yl < y < yu):
        return R(0)
    if family == "global_Lambda":
        return (
            ((2 * a - al - au) / (au - al)).legendre_p(p)
            * ((2 * y - yl - yu) / (yu - yl)).legendre_p(q)
            / ((au - al) * (yu - yl))
        )
    if family != "cell_Lambda":
        raise ValueError("expected a locality mode")
    ap, yp = geometry()[1]["locality_cells"]
    aa, ab = map(R, ap[cell : cell + 2])
    ya, yb = map(R, yp[1:3])
    alpha, Y = -a / s0, -y / s0**3
    if not (aa < alpha < ab and ya < Y < yb):
        return R(0)
    # An archived coefficient multiplies sigma_0^4 times a unit-mass
    # physical density. This cancels the coordinate Jacobian here.
    return (
        R((2 * p + 1) * (2 * q + 1)).sqrt()
        * ((aa + ab - 2 * alpha) / (ab - aa)).legendre_p(p)
        * ((ya + yb - 2 * Y) / (yb - ya)).legendre_p(q)
        / ((ab - aa) * (yb - ya))
    )

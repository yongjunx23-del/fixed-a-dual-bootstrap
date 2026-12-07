"""Large-spin real endpoint, interior tie, and joint high-energy limit for split trials."""

import argparse
import json
from math import comb, prod
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from flint import arb_mat, arb_poly
from global_spectrum import R, dec, s0, al, au, yl, yu, gauss
from endpoint_costs import polynomial
from nested_smearing import columns
from split_spectrum import SplitFields
from split_pack import put


def save(path, i, rows, meta):
    rows = [list(map(dec, row)) for row in rows]
    p = path / f"{i:05d}"
    put(p.with_suffix(".json.gz"), rows)
    np.save(p.with_suffix(".npy"), np.asarray(rows, dtype=float))
    p.with_suffix(".meta").write_text(json.dumps(meta))


def edges(level=7):
    keys = columns(level)
    rows = []
    desc = []

    def row(s):
        return [
            -s[q] if name == "global_Lambda" else R(0) for name, patch, p, q in keys
        ]

    # No compact cell reaches a_U. Enforcing all Hausdorff moments of
    # -Lambda(a_U,y) nonnegative suffices for its Stieltjes sign at all xi>y_U.
    # Multiply the h-th moment by h+1 so m_0=1 independently of h.
    for h in range(20):
        vals = [
            (
                R(prod(h - i for i in range(j))) / prod(h + i + 2 for i in range(j))
                if h >= j
                else R(0)
            )
            for j in range(level + 1)
        ]
        rows.append(row(vals))
        desc.append(("2", -2, h))
    # On h>=20 take u=1/(h+1). Clear the positive common denominator.
    # Nonnegative Bernstein coefficients on each small u interval suffice.
    t = arb_poly([0, 1])
    polys = [
        prod(1 - (i + 1) * t for i in range(j))
        * prod(1 + (i + 1) * t for i in range(j, level))
        for j in range(level + 1)
    ]
    for m in range(4):
        pp = [arb_poly([z]) if not isinstance(z, arb_poly) else z for z in polys]
        pp = [z((m + t) * (R(1) / 84)) for z in pp]
        for k in range(level + 1):
            rows.append(
                row(
                    [
                        sum(z[h] * R(comb(k, h)) / comb(level, h) for h in range(k + 1))
                        for z in pp
                    ]
                )
            )
            desc.append(("2", -4, 10 * m + k))
    # Both even-spin subsequences at the real/imaginary tie. The primary
    # cap density vanishes linearly at its lower edge, the full-angle
    # pushforward tends to zero as a square root, and localized windows
    # do not reach that boundary. Only the global Lambda has a finite trace.
    lo, hi = R(5), R(6)
    for i in range(235):
        v = (lo + hi) / 2
        if (((((27 * v - 120) * v - 114) * v + 108) * v - 81) * v + 28) * v - 4 > 0:
            hi = v
        else:
            lo = v
    sig = s0 * v
    delta = (1 - 1 / v) ** 2
    edges = []
    for a, sign in ((au, 1), (al, -1)):
        r = (sig + 3 * a) / (sig - a)
        w = 4 * (yu - yl) / sig**3
        h = (r - 1 - 4 * yl / sig**3) / w
        mom = [(h / (h - 1)).log()]
        for j in range(1, level + 1):
            mom.append(h * mom[-1] - R(1) / j)
        d = 2 * (abs(r) * abs(r - delta)).sqrt() / (4 * sig / (sig - a) ** 2)
        factor = (
            (r - 9) / (r - 1) / (sig - a) * d * abs(r / delta - 1) ** (-R(1) / 4) / w
        )
        js = [
            sum(z[k] * mom[k] for k in range(z.degree() + 1))
            for z in [polynomial(j, 0, 0, t) for j in range(level + 1)]
        ]
        edges.append(
            [
                factor * sign**p * js[q] if name == "global_Lambda" else R(0)
                for name, patch, p, q in keys
            ]
        )
    for sgn in (-1, 1):
        rows.append([a + sgn * b for a, b in zip(*edges)])
        desc.append((dec(v), -6, sgn))
    return rows, desc


def init(q, level=7, full_window_only=False):
    global F
    F = SplitFields(level, q, full_window_only=full_window_only)


def ray(item):
    path, i, k = item
    k = R(k)
    G = lambda x: (k * x).hypgeom_0f1(1)
    row = [R(0)] * len(F.keys)
    norm = G(R(14) / 3)
    for ch, ids in F.charts:
        B = arb_mat(
            [[2 * xe * G(2 - 4 * a) / norm for a, xe in batch] for batch in ch.nodes]
        )
        V = ch.en.transpose() * B * ch.angular
        for idx, (h, j) in zip(ids, ch.kj):
            row[idx] = V[h, j]
    g = G(R(2))
    gp = k * (2 * k).hypgeom_0f1(2)
    for lo, hi, _, __, fac, cell, ids in F.locs:
        for a, w in gauss(F.order):
            x = lo + (hi - lo) * a
            delta = -4 * x
            q = (
                (G(2 + delta) - g - delta * gp) / delta**2
                if delta
                else k * k * (2 * k).hypgeom_0f1(3) / 4
            )
            for idx in ids:
                _, _, p, j = F.keys[idx]
                if j == 0:
                    row[idx] += (
                        -8
                        * w
                        * fac
                        * ((2 * p + 1) ** R("0.5") if cell >= 0 else 1)
                        * (1 - 2 * a).legendre_p(p)
                        * q
                        / norm
                    )
    save(path, i + 1, [row], [("1000000000000", -8, i)])
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("order", type=int)
    p.add_argument("workers", type=int)
    a = p.parse_args()
    path = Path(a.tag)
    path.mkdir(exist_ok=True)
    if a.tag.startswith("edge-fit"):
        ks = [(R(k) / 8) ** 2 for k in range(105)] + [
            (13 + R(k) / 2) ** 2 for k in range(1, 50)
        ]
    else:
        ks = [((R(k) + R("0.37")) / 9) ** 2 for k in range(136)] + [
            (15 + R(k) / 2 + R("0.13")) ** 2 for k in range(1, 65)
        ]
    rows, meta = edges()
    save(path, 0, rows, meta)
    with Pool(a.workers, init, (a.order,)) as pool:
        for _ in pool.imap_unordered(
            ray, [(path, i, dec(k)) for i, k in enumerate(ks)]
        ):
            pass
    (path / "done").write_text(
        json.dumps(dict(kappa=list(map(dec, ks)), order=a.order))
    )

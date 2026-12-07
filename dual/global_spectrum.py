"""Physical m=1 spectral columns of the global Jacobi / Legendre witness.
All quadrature nodes, moments and output decimals are evaluated with 256-bit Arb.
A quadrature midpoint is an estimate, not an enclosure of the integration error.
"""

import argparse
import os
import json
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from flint import arb, arb_mat, ctx

ctx.prec = 256
R = arb
s0 = R(8) / 3


def modes(d):
    return [(k, n - k) for n in range(d + 1) for k in range(n + 1)]


Dc = int(os.environ.get("FIXEDA_EXTERNAL_DEGREE", 6))
Dr = int(os.environ.get("FIXEDA_LOCALITY_DEGREE", 3))
if not (0 <= Dc <= 30 and 1 <= Dr <= 24):
    raise ValueError("unsupported trial degrees")
external, local = modes(Dc), modes(Dr)
ne, nl = len(external), len(local)
nm = ne + nl


def left_edge():
    lo, hi = R(5), R(6)
    for _ in range(248):
        x = (lo + hi) / 2
        y = (((((27 * x - 120) * x - 114) * x + 108) * x - 81) * x + 28) * x - 4
        if y > 0:
            hi = x
        else:
            lo = x
    v = (lo + hi) / 2
    return (
        -s0
        * v
        * (3 * v**3 + 12 * v**2 - 7 * v + 2)
        / (9 * v**3 - 20 * v**2 + 7 * v - 2)
    )


al, au = left_edge(), R(16) / 9
yl, yu = -5 * s0**3 / 2, 2 * s0**3


def dec(x):
    if not x.is_finite():
        raise ArithmeticError("nonfinite field")
    return x.mid().str(78, radius=False)


@lru_cache(None)
def gauss(n):
    pts = [R.legendre_p_root(n, k, weight=True) for k in range(n)]
    return [((1 + x) / 2, w / 2) for x, w in reversed(pts)]


def jacobi(x, d, a, b):
    return [(2 * x - 1).jacobi_p(i, a, b) for i in range(d + 1)]


def geometry(xi, t):
    w = s0 / xi
    gamma = (1 - xi) ** 2
    top = w * (gamma - 1) / (3 + gamma)
    low = max(al, -w / 3)
    a = low + (top - low) * t
    return w, a, w**3 / (w - a)


def waves(r, d, n):
    """Return d^i P_(2i)(sqrt(r/d)), including the limit d=0."""
    prev, p = R(0), R(1)
    out = [p]
    for ell in range(2 * n):
        prev, p = p, ((2 * ell + 1) * (r if ell % 2 else 1) * p - ell * d * prev) / (
            ell + 1
        )
        if ell % 2:
            out.append(p)
    return out


def leg_coefficients(n):
    # P_(2n)(sqrt(t)), ascending powers
    import math

    return [
        R((-1) ** (n - i) * math.comb(2 * n, n - i) * math.comb(2 * n + 2 * i, 2 * n))
        / 2 ** (2 * n)
        for i in range(n + 1)
    ]


class Fields:
    def __init__(self, order, external_degree=Dc, locality_degree=Dr):
        self.external_degree = external_degree
        self.locality_degree = locality_degree
        self.external_modes = modes(external_degree)
        self.locality_modes = modes(locality_degree)
        self.nodes = []
        self.xis = []
        wm = []
        self.theta = gauss(order)
        self.ang = [
            [w * 30 * t * t * (1 - t) ** 2 * p for p in jacobi(t, external_degree, 2, 2)]
            for t, w in self.theta
        ]
        switch = s0 / (-3 * al)
        # Panels are only a quadrature device for the same 28 global coefficients.
        bounds = [R(0), switch / 4, switch, R(1)]
        for left, right in zip(bounds, bounds[1:]):
            for x, weight in gauss(order):
                xi = left + (right - left) * x
                wt = weight * (right - left)
                self.xis.append((xi, wt))
                eng = [
                    wt * 252 * xi**6 * (1 - xi) ** 2 * p for p in jacobi(xi, external_degree, 2, 6)
                ]
                for (t, _), ang in zip(self.theta, self.ang):
                    self.nodes.append(geometry(xi, t))
                    wm.append([eng[k] * ang[j] for k, j in self.external_modes])
        self.weights = arb_mat(wm)
        # Quadrature for a, analytic Gauss-exact polynomial moments in y.
        self.aa = []
        self.yy = []
        for t, w in gauss(order + 4):
            self.aa.append((al + (au - al) * t, [w * p for p in jacobi(t, locality_degree, 0, 0)]))
        for t, w in gauss(order):
            self.yy.append((yl + (yu - yl) * t, [w * p for p in jacobi(t, locality_degree, 0, 0)]))

    def spectral(self, beta, n, threshold=False):
        Dc, Dr = self.external_degree, self.locality_degree
        external, local = self.external_modes, self.locality_modes
        ne, nl = len(external), len(local)
        q = (1 - beta**2) / (1 + beta**2 / 2)
        sig = s0 / q
        delta = (1 - q) ** 2
        # ξ/(σ(ξ-q)): subtract the integrated numerator at ξ=q.
        pole_extra = R(0)
        if not threshold:
            pole_extra = (
                q
                / sig
                * ((1 - q).log() - q.log() - sum(w / (x - q) for x, w in self.xis))
            )
        contact = []
        for t, _ in self.theta:
            w, a, _ = geometry(q, t)
            if threshold:
                r = R(0)  # contact vanishes quadratically in the energy density
            else:
                r = (sig + 3 * a) / (sig - a) / delta
            contact.append(waves(r, R(1), n))
        contact_mat = arb_mat(contact).transpose() * arb_mat(self.ang)
        eng = [252 * q**6 * (1 - q) ** 2 * p for p in jacobi(q, Dc, 2, 6)]
        acol = arb_mat(
            [
                [eng[k] * contact_mat[i, j] * q / sig for k, j in external]
                for i in range(n + 1)
            ]
        )
        kernels = []
        for w, a, x in self.nodes:
            # This real expression includes the principal-value residue; pole_extra
            # supplies precisely the integrated contact subtraction on (0,1).
            kern = (
                (2 * sig - 3 * a)
                * x
                / (sig * (sig - w) * (sig**2 + sig * w + w**2 - x))
            )
            vals = waves((sig + 3 * a) / (sig - a), delta, n)
            kernels.append([kern * z for z in vals])
        ext = arb_mat(kernels).transpose() * self.weights
        a_mom = [
            [
                sum(
                    ws[p] * ((sig + 3 * a) / (sig - a)) ** i / (sig - a)
                    for a, ws in self.aa
                )
                for p in range(Dr + 1)
            ]
            for i in range(n + 1)
        ]
        y_mom = [
            [
                (
                    sum(ws[p] * (1 + 4 * y / sig**3) ** i for y, ws in self.yy)
                    if p <= i
                    else R(0)
                )
                for p in range(Dr + 1)
            ]
            for i in range(n + 1)
        ]
        # Divided differences of monomials at (r_a,u_y) and (r_a,u_y,1).
        sums = [[R(0)] * nl]
        cumul = [R(0)] * nl
        for h in range(1, n + 1):
            first = [
                sum(a_mom[i][p] * y_mom[h - 1 - i][j] for i in range(h))
                for p, j in local
            ]
            sums.append([f - 8 * c for f, c in zip(first, cumul)])
            cumul = [f + c for f, c in zip(first, cumul)]
        rows = []
        for i in range(n + 1):
            restore = R(1) if threshold else delta**i
            coeff = leg_coefficients(i)
            loc = [
                sum(coeff[h] * delta ** (i - h) * sums[h][j] for h in range(i + 1))
                / (R.pi() * sig**4 * restore)
                for j in range(nl)
            ]
            b = [
                (ext[i, j] / restore + pole_extra * eng[k] * contact_mat[i, l]) / R.pi()
                for j, (k, l) in enumerate(external)
            ]
            rows.append(([acol[i, j] for j in range(ne)] + [R(0)] * nl, b + loc))
        return rows


def prepare(order):
    global model
    model = Fields(order)


def region(k):
    return "finite" if k < 255 else "uv"


def assemble(item):
    k, lo, hi, n, order = item
    lo, hi = R(lo), R(hi)
    sums = None
    for x, w in gauss(order):
        b = lo + (hi - lo) * x
        rows = model.spectral(b, n)
        factor = (hi - lo) * w * 4 / (1 - b * b) ** 2
        if sums is None:
            sums = [[[R(0)] * nm for _ in range(2)] for i in range(n + 1)]
        for i, (a, v) in enumerate(rows):
            f = (4 * i + 1) * factor
            for dest, src in zip(sums[i], (a, v)):
                for j, u in enumerate(src):
                    dest[j] += f * u
    return [
        dict(
            region=region(k) if k >= 255 or i <= 8 else "spin",
            cell=k,
            ell=i * 2,
            a=list(map(dec, a)),
            b=list(map(dec, b)),
        )
        for i, (a, b) in enumerate(sums)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--cell-order", type=int, default=6)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    # The interior is exactly the 254 requested cells. Additional finite
    # spin/ray bands are explicitly recorded as partial-tail quadratures.
    tasks = []
    for k in range(1, 255):
        tasks.append((k, dec(R(k) / 256), dec(R(k + 1) / 256), 10, args.cell_order))
    for k in range(8):
        l = 1 - R(1) / (256 * 2**k)
        h = 1 - R(1) / (256 * 2 ** (k + 1))
        tasks.append((255 + k, dec(l), dec(h), 10, args.cell_order))
    args.output.mkdir(exist_ok=False)
    with Pool(args.workers, prepare, (args.order,)) as pool, (
        args.output / "cells.jsonl"
    ).open("w") as f:
        for rows in pool.imap(assemble, tasks):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
    model = Fields(max(args.order, 32))
    for n, name in [(18, "threshold")]:
        rows = model.spectral(R(0), n, True)
        (args.output / (name + ".json")).write_text(
            json.dumps([list(map(dec, b)) for _, b in rows])
        )
    print("assembly complete", args.order, args.cell_order, flush=True)


if __name__ == "__main__":
    main()

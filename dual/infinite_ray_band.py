"""Uniform negative-part charges on bounded impact bands, including infinitely many spins."""

import argparse
import json
from pathlib import Path
from math import factorial
from flint import arb_poly as Poly, arb_mat
from global_spectrum import R, al, au, yl, yu, s0, external, local, ne, nl, Dc, Dr, dec
from endpoint_costs import panels, max_jacobi, polynomial, ball


def degeneracy_weight(k0, k1, t0, t1, first=11):
    """Integrate (4n+1) tau d tau/(beta sigma0^2) over the physical band."""
    split = 256
    weight = R(0)
    for n in range(first, split + 1):
        u = n * (n + R(1) / 2)
        lo = max(t0, k0 / u)
        hi = min(t1, k1 / u)
        if hi > lo:
            weight += (4 * n + 1) * (hi**2 - lo**2) / 2
    # Sum_{n>N} n^-3 <= 1/(2N^2), dropping a lower energy endpoint enlarges the measure.
    if t0 == 0 or (split + 1) * (split + R(3) / 2) * t0 < k1:
        weight += (k1 * k1 - k0 * k0) * (4 + R(1) / split) / (4 * split**2)
    beta = ((1 - t1) / (1 + t1 / 2)).sqrt()
    return (weight / (beta * s0**2)).upper()


def norms_row(vals, norms, z):
    return [z.mid() * v + R(0, z.rad() * n) for v, n in zip(vals, norms)]


def moments(t0, t1, boxes, order):
    tau = ball(t0, t1)
    delta = (1 - tau) ** 2
    cut = s0 / (-3 * al)
    left = al + R(0, "1e-65")
    x = Poly([0, 1])
    ed = [cut * i / boxes for i in range(boxes)] + [
        cut + (1 - cut) * i / boxes for i in range(boxes + 1)
    ]
    xt = list(panels(ed, 252 * x**4 * (1 - x) ** 2, 2, 6))
    grid = [R(i) / boxes for i in range(boxes + 1)]
    eta = list(panels(grid, 30 * x**2 * (1 - x) ** 2, 2, 2))
    e4 = list(panels(ed, 252 * x**2 * (1 - x) ** 2, 2, 6))
    m4 = [
        s0**4 * sum(v[k] for _, _, v in e4) * sum(v[j] for _, _, v in eta)
        for k, j in external
    ]
    m2 = [
        s0**2 * sum(v[k] for _, _, v in xt) * sum(v[j] for _, _, v in eta)
        for k, j in external
    ]
    ex = arb_mat(order + 1, ne)
    # Tensor signed polynomial integrals and their L1 upper bounds from exact L2 moments.
    for i, (xi, mx, nx) in enumerate(xt):
        low = left if i < boxes else -s0 / (3 * xi)
        top = s0 * (xi - 2) / (3 + (1 - xi) ** 2)
        mid = []
        rad = []
        means = []
        norms = []
        for t, my, ny in eta:
            a = (1 - t) * low + t * top
            X = (2 - tau + 4 * (a / s0) / (1 - a * tau / s0)) / delta
            scale = s0**2 * (2 - 3 * a * tau / s0) / ((1 - a * xi / s0) * R.pi())
            pw = [scale]
            for _ in range(order):
                pw.append(pw[-1] * X)
            mid.append([z.mid() for z in pw])
            rad.append([z.rad() for z in pw])
            means.append([mx[k] * my[j] for k, j in external])
            norms.append([nx[k] * ny[j] for k, j in external])
        e = arb_mat(mid).transpose() * arb_mat(means)
        r = arb_mat(rad).transpose() * arb_mat(norms)
        for h in range(order + 1):
            for j in range(ne):
                ex[h, j] += e[h, j] + R(0, r[h, j].abs_upper())
    # Work with normalized flat Legendre moments on the two locality intervals.
    lg = list(panels(grid, Poly([1]), 0, 0, degree=Dr))
    aa = [[R(0)] * (Dr + 1) for h in range(order + 1)]
    yy = [[R(0)] * (Dr + 1) for h in range(order + 1)]
    for t, mu, nu in lg:
        a = left + (au - left) * t
        y = yl + (yu - yl) * t
        denom = 1 - a * tau / s0
        A = (2 - tau + 4 * a / (s0 * denom)) / delta
        Y = (2 - tau + 4 * y * tau**2 / s0**3) / delta
        w = 1 / denom
        z = R(1)
        for h in range(order + 1):
            for j in range(Dr + 1):
                aa[h][j] += w.mid() * mu[j] + R(0, w.rad() * nu[j])
                if j <= h:
                    yy[h][j] += z.mid() * mu[j] + R(0, z.rad() * nu[j])
            w *= A
            z *= Y
    one = (2 - tau) / delta
    out = [[ex[0, i] for i in range(ne)] + [R(0)] * nl]
    cum = [R(0)] * nl
    for h in range(1, order + 1):
        first = [sum(aa[d][p] * yy[h - 1 - d][j] for d in range(h)) for p, j in local]
        loc = [
            (tau / delta * f - 8 / delta**2 * c) / (R.pi() * s0**2)
            for f, c in zip(first, cum)
        ]
        out.append([ex[h, i] for i in range(ne)] + loc)
        cum = [f + one * c for f, c in zip(first, cum)]
    return out, m2, m4


def generate(args):
    beta = R(255) / 256
    T = (1 - beta**2) / (1 + beta**2 / 2)
    rows = []
    for band in range(args.tau):
        t0 = T * band / args.tau
        t1 = T * (band + 1) / args.tau
        t = t1 / s0
        d = (1 - t1) ** 2
        mat, m2, m4 = moments(t0, t1, args.boxes, args.order)
        for cell in range(args.bands):
            k0 = R(args.cap) * cell / args.bands
            k1 = R(args.cap) * (cell + 1) / args.bands
            coeff = [R(1)]
            for h in range(args.order):
                off = h * (h + R(1) / 2)
                # Bounds at physical lattice points only. A zero stops the series exactly.
                fac = ball(max(R(0), k0 - off * t1), max(R(0), k1 - off * t0))
                coeff.append(coeff[-1] * fac / (h + 1) ** 2)
            vals = [sum(c * r[i] for c, r in zip(coeff, mat)) for i in range(ne + nl)]
            M = R(20)
            h = args.order + 1
            geom = k1 * M / (h - 1) ** 2
            if geom >= 1:
                raise ValueError("increase the series order")
            rest = (k1 * M) ** h / factorial(h) ** 2 / (1 - geom)
            # The derivative majorants for the omitted first and second divided differences.
            drest = h * rest / M
            ddrest = h * (h - 1) * rest / (2 * M**2)
            f = (2 * (k1 * R("0.72")).sqrt()).exp()
            dx = k1 * (2 * (k1 * M).sqrt()).exp()
            for i, (p, j) in enumerate(external):
                dens = 252 * s0**7 * max_jacobi(p, 2, 6) * max_jacobi(j, 2, 2)
                tail = f * (R(5) * 2**7 / 7 + R(3) * 2**5 / 5 + 2**9 * (10 + 2 * p))
                err = (
                    3 * m4[i] * t * t * f
                    + dens * (t**5 * tail + 2**9 * 16 * s0 * t**6 * dx / d)
                    + 3 * m2[i] * rest
                ) / R.pi()
                vals[i] += R(0, err.upper())
            for i, (p, j) in enumerate(local, ne):
                er = (t1 * drest / d + 8 * ddrest / d**2) / (
                    R.pi() * s0**2 * (1 - au * t) * R((2 * p + 1) * (2 * j + 1)).sqrt()
                )
                vals[i] += R(0, er.upper())
            rows.append(
                dict(
                    k=[dec(k0), dec(k1)],
                    tau=[dec(t0), dec(t1)],
                    weight=dec(degeneracy_weight(k0, k1, t0, t1)),
                    mid=[dec(z.mid()) for z in vals],
                    rad=[dec(z.rad().upper() + R("1e-63")) for z in vals],
                )
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--cap", default="1")
    p.add_argument("--bands", type=int, default=24)
    p.add_argument("--tau", type=int, default=4)
    p.add_argument("--order", type=int, default=28)
    p.add_argument("--boxes", type=int, default=48)
    args = p.parse_args()
    args.output.write_text(json.dumps(generate(args)))

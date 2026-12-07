"""Validated tensor Gauss quadrature for the smooth external threshold kernel.

For a real panel of half-width h, a complex polydisc of radii 2h is
enclosed by two complex squares. Truncate the Taylor series in each real
coordinate at degree 2Q-1. Positivity and exactness of Gauss weights give
the tensor integration error <= 8*area*M*2^(-2Q), uniformly in energy.
"""

from flint import acb, arb_poly as Poly
from global_spectrum import Dc, Dr, ne, nl
from global_spectrum import R, gauss, external, al, s0, leg_coefficients, jacobi
from endpoint_costs import ball, max_jacobi


def complex_box(l, h):
    return acb(R((l + h) / 2, h - l), R(0, h - l))


def magnitude(z):
    return abs(z).upper()


def panels_uniform(a, b, n):
    return [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]


def external_strip(Q=24, nmax=10):
    b0 = R(1) / 256
    E = 1 - (1 - b0 * b0) / (1 + b0 * b0 / 2)
    e = ball(R(0), E)
    sig = ball(s0, s0 / (1 - E))
    cut = s0 / (-3 * al)
    aL = al + R(0, "1e-65")
    coeff = [
        [v / (9**n * leg_coefficients(n)[-1]) for v in leg_coefficients(n)]
        for n in range(nmax + 1)
    ]
    err = [[R(0) for _ in external] for _ in coeff]
    rows = [[R(0) for _ in external] for _ in coeff]

    def factors(x, t, first):
        low = aL if first else -s0 / (3 * x)
        top = s0 * (x - 2) / (3 + (1 - x) ** 2)
        a = low * (1 - t) + top * t
        den = 1 - a * x / s0
        reg = (2 * sig * x + s0) / (sig**2 * x + sig * s0 - s0 * a / den) - 3 / sig
        g = (
            ((1 - x) ** 2 * reg - x * ((1 - x) + e) / sig)
            * (252 * x**6)
            * (30 * t**2 * (1 - t) ** 2)
            / R.pi()
        )
        return g, (sig + 3 * a) / (sig - a)

    # Subdivide complex cells adaptively until the rational denominator is separated.
    queue = [
        (l, h, tl, th, first)
        for first, l, h in [(True, R(0), cut), (False, cut, R(1))]
        for tl, th in panels_uniform(R(0), R(1), 4)
    ]
    cells = []
    while queue:
        l, h, tl, th, first = queue.pop()
        X = complex_box(l, h)
        T = complex_box(tl, th)
        g, r = factors(X, T, first)
        if not g.is_finite() or not r.is_finite() or magnitude(r) > 12:
            split_t = (th - tl) > (h - l) / (h + R("0.05")) * 2
            if split_t:
                m = (th + tl) / 2
                queue.extend([(l, h, tl, m, first), (l, h, m, th, first)])
            else:
                m = (h + l) / 2
                queue.extend([(l, m, tl, th, first), (m, h, tl, th, first)])
            continue
        cells.append((l, h, tl, th, first))
        # Bound Jacobi factors by the Bernstein representation on the complex square.
        import math

        def jb(z, alpha, beta):
            u = magnitude(z)
            v = magnitude(1 - z)
            return [
                sum(
                    math.comb(k + alpha, i)
                    * math.comb(k + beta, k - i)
                    * u**i
                    * v ** (k - i)
                    for i in range(k + 1)
                )
                for k in range(Dc + 1)
            ]

        jx, jt = jb(X, 2, 6), jb(T, 2, 2)
        common = 8 * (h - l) * (th - tl) * magnitude(g) * R(2) ** (-2 * Q)
        for n in range(1, nmax + 1):
            w = sum(
                abs(z) * magnitude(r) ** i * E ** (2 * (n - i))
                for i, z in enumerate(coeff[n])
            )
            for col, (k, j) in enumerate(external):
                err[n][col] += common * w * jx[k] * jt[j]
    # Separate the real quadrature from the broad complex enclosure.
    from flint import arb_mat

    for l, h, tl, th, first in cells:
        wv = []
        basis = []
        for t0, wt in gauss(Q):
            t = tl + (th - tl) * t0
            jt = jacobi(t, Dc, 2, 2)
            for x0, wx in gauss(Q):
                x = l + (h - l) * x0
                jx = jacobi(x, Dc, 2, 6)
                g, r = factors(x, t, first)
                g *= wx * wt * (h - l) * (th - tl)
                pw = [R(1)]
                for n in range(nmax):
                    pw.append(pw[-1] * r)
                wv.append(
                    [
                        g
                        * sum(
                            z * pw[i] * e ** (2 * (n - i))
                            for i, z in enumerate(coeff[n])
                        )
                        for n in range(1, nmax + 1)
                    ]
                )
                basis.append([jx[k] * jt[j] for k, j in external])
        val = arb_mat(wv).transpose() * arb_mat(basis)
        for n in range(1, nmax + 1):
            for col in range(ne):
                rows[n][col] += val[n - 1, col]
    for n in range(1, nmax + 1):
        f = sum(abs(c) * 3**i * E ** (2 * (n - i)) for i, c in enumerate(coeff[n]))
        fp = sum(
            abs(c) * i * 3 ** (i - 1) * E ** (2 * (n - i))
            for i, c in enumerate(coeff[n])
            if i
        )
        for col, (k, j) in enumerate(external):
            extra = (
                252
                * max_jacobi(k, 2, 6)
                * max_jacobi(j, 2, 2)
                * E**2
                * ((7 + 2 * k - E.log() - (1 - E).log()) * f + 300 * fp)
                / (s0 * R.pi())
            )
            rows[n][col] += R(0, (extra + err[n][col]).upper())
    return rows


def locality_strip(nmax):
    from math import comb
    from global_spectrum import au, local
    from endpoint_costs import polynomial

    b0 = R(1) / 256
    E = 1 - (1 - b0 * b0) / (1 + b0 * b0 / 2)
    e = ball(R(0), E)
    sig = s0 / (1 - e)
    ds = sig - s0
    aL = al + R(0, "1e-65")
    width = au - aL
    x = Poly([0, 1])
    pa = [polynomial(p, 0, 0, (s0 - x - aL) * (1 / width)) for p in range(Dr + 1)]
    py = [polynomial(p, 0, 0, (1 + x) * R("0.5")) for p in range(Dr + 1)]
    d0 = s0 - au
    d1 = s0 - aL

    def integ(h):
        return (d1 / d0).log() if h == -1 else (d1 ** (h + 1) - d0 ** (h + 1)) / (h + 1)

    def moment(i, p, t):
        # integral P_p r^i / d^t at threshold.
        return (
            sum(
                pa[p][j]
                * comb(i, k)
                * (4 * s0) ** k
                * (-3) ** (i - k)
                * integ(j - k - t)
                for k in range(i + 1)
                for j in range(p + 1)
            )
            / width
        )

    am = []
    ym = []
    kap = (1 - e) ** 3
    one = e * (3 - 3 * e + e**2)
    for i in range(nmax + 1):
        row = []
        yrow = []
        # On this short strip |r|<=9, |r'|<=10 and |r''|<=25.
        d2 = 2 * R(9) ** i / d0**3
        if i:
            d2 += i * R(9) ** (i - 1) * (25 / d0 + 20 / d0**2)
        if i >= 2:
            d2 += i * (i - 1) * R(9) ** (i - 2) * 100 / d0
        for p in range(Dr + 1):
            derivative = -moment(i, p, 2)
            if i:
                derivative += 4 * i * (moment(i - 1, p, 2) - s0 * moment(i - 1, p, 3))
            row.append(
                moment(i, p, 1) + ds * derivative + R(0, (d2 * ds**2 / 2).abs_upper())
            )
            coeff = [
                (
                    sum(py[p][h] / (k + h + 1) for h in range(p + 1) if not (k + h) % 2)
                    if k >= p
                    else R(0)
                )
                for k in range(i + 1)
            ]
            yrow.append(
                sum(
                    comb(i, k) * one ** (i - k) * (9 * kap) ** k * z
                    for k, z in enumerate(coeff)
                )
            )
        am.append(row)
        ym.append(yrow)
    cum = [R(0)] * nl
    table = [[R(0)] * nl]
    out = []
    for n in range(1, nmax + 1):
        pair = [sum(am[h][p] * ym[n - 1 - h][j] for h in range(n)) for p, j in local]
        table.append([f - 8 * z for f, z in zip(pair, cum)])
        cum = [f + z for f, z in zip(pair, cum)]
        cf = leg_coefficients(n)
        out.append(
            [
                sum(v * e ** (2 * (n - h)) * table[h][j] for h, v in enumerate(cf))
                / (9**n * cf[-1] * R.pi() * sig**4)
                for j in range(nl)
            ]
        )
    return out


if __name__ == "__main__":
    import argparse, json
    from pathlib import Path
    from global_spectrum import dec

    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = json.loads(a.old.read_text())
    ext = external_strip(Q=30)
    loc = locality_strip(10)
    for n, row in enumerate(rows, 1):
        for i, v in enumerate(ext[n] + loc[n - 1]):
            old = R(row["mid"][i], row["rad"][i])
            if not old.overlaps(v):
                raise ArithmeticError(
                    "disjoint interval: independent threshold quadratures"
                )
            v = old.intersection(v)
            row["mid"][i] = dec(v.mid())
            row["rad"][i] = dec(v.rad().upper() + R("1e-68"))
    a.out.write_text(json.dumps(rows))

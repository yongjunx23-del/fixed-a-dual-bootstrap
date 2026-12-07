"""All-energy uniform enclosures of sigma^3 B for finite spin in the UV.
The bound contains the signed external and locality columns before taking
the negative part. The contact is subtracted over a symmetric energy range.
"""

import json, argparse
from math import comb, factorial
from flint import arb_poly as Poly
from global_spectrum import ne, nm
from global_spectrum import R, al, au, s0, external, local, dec
from endpoint_costs import ball, panels, max_jacobi


def partial(n, t):
    # P_(2n)(sqrt(1+t)); expansion about t=0 avoids large cancellations.
    coef = R(1)
    terms = [coef]
    for i in range(n):
        coef *= R(n - i) * (n + R(1) / 2 + i) / (i + 1) ** 2
        terms.append(coef)
    out = terms[-1]
    for v in reversed(terms[:-1]):
        out = v + t * out
    return out


def uv_rows(boxes=48, bands=8, nmax=10):
    x = Poly([0, 1])
    cut = s0 / (-3 * al)
    left = al + R(0, "1e-65")
    cuts = [cut * i / boxes for i in range(boxes)] + [
        cut + (1 - cut) * i / boxes for i in range(boxes + 1)
    ]
    xp = list(panels(cuts, 252 * x**4 * (1 - x) ** 2, 2, 6))
    fourth = list(panels(cuts, 252 * x**2 * (1 - x) ** 2, 2, 6))
    tp = list(
        panels([R(i) / boxes for i in range(boxes + 1)], 30 * x**2 * (1 - x) ** 2, 2, 2)
    )
    m4 = [
        sum(v[k] for _, _, v in fourth) * sum(v[j] for _, _, v in tp) * s0**4
        for k, j in external
    ]
    bb = R(255) / 256
    U = 4 / (1 - bb**2) - R(4) / 3
    out = []
    for band in range(bands):
        lo, hi = R(band) / (bands * U), R(band + 1) / (bands * U)
        t = ball(lo, hi)
        delta = (1 - s0 * t) ** 2
        result = [[R(0) for _ in range(nm)] for n in range(nmax + 1)]
        # Fast evaluation of analytic J=(2-3a*t)*x*F in every box.
        for ix, (xi, mx, nx) in enumerate(xp):
            low = left if ix < boxes else -s0 / (3 * xi)
            top = s0 * (xi - 2) / (3 + (1 - xi) ** 2)
            for eta, my, ny in tp:
                a = (1 - eta) * low + eta * top
                scale = s0**2 * (2 - 3 * a * t) / (1 - a * xi / s0)
                u = t * (2 * s0 - s0**2 * t + 4 * a / (1 - a * t)) / delta
                mm = [mx[k] * my[j] for k, j in external]
                nn = [nx[k] * ny[j] for k, j in external]
                for n, row in enumerate(result):
                    val = scale * partial(n, u) / R.pi()
                    mid, rad = val.mid(), val.rad()
                    for idx in range(ne):
                        row[idx] += mid * mm[idx] + R(0, rad * nn[idx])
        # Uniform bounds on wave derivatives at all external and locality
        # nodes follow from |P_ell^(k)(z)|<=P_ell^(k)(zmax), z>=0 here.
        zmax = ((1 + 3 * au * hi) / (1 - au * hi)).sqrt() / (1 - s0 * hi)
        zmin = ((1 - 42 * hi) / (1 + 14 * hi)).sqrt()
        dmin = (1 - s0 * hi) ** 2
        for n, row in enumerate(result):
            ell = 2 * n

            def derivative(k):
                return sum(
                    R(factorial(ell + h))
                    / (factorial(ell - h) * factorial(h) * factorial(h - k) * 2**h)
                    * (zmax - 1) ** (h - k)
                    for h in range(k, ell + 1)
                )

            f, p1, p2 = [derivative(j) for j in range(3)]
            d1 = p1 / (2 * dmin * zmin)
            d2 = (p2 / zmin**2 + p1 / zmin**3) / (4 * dmin**2)
            for idx, (k, j) in enumerate(external):
                den = 252 * s0**7 * max_jacobi(k, 2, 6) * max_jacobi(j, 2, 2)
                # w<sigma/2: |K sigma^3-(2-3at)x| <=3*x^2*t^2.
                # w>sigma/2: regular + far pole, moving-pole derivative,
                # and the omitted leading J, using |da/dw|<=2*s0^2/w^2
                # on the forward branch, throughout the contact interval.
                tail = f * (R(5) * 2**7 / 7 + R(3) * 2**5 / 5 + 2**9 * (10 + 2 * k))
                tail += 2**9 * 16 * s0**2 * hi**2 * d1
                err = (3 * m4[idx] * hi**2 * f + den * hi**5 * tail) / R.pi()
                row[idx] += R(0, err.upper())
            # First and confluent second differences use derivative bounds
            # d1 and d2/2. Locality is absolutely integrable even at tau=0.
            for idx, (p, j) in enumerate(local, ne):
                err = (
                    (d1 + 4 * d2)
                    * hi**2
                    / (R.pi() * (1 - au * hi) * R((2 * p + 1) * (2 * j + 1)).sqrt())
                )
                row[idx] = R(0, err.upper())
            beta_low = (1 - 4 / (1 / hi + R(4) / 3)).sqrt()
            mult = (2 * ell + 1) * (hi**2 - lo**2) / (2 * beta_low)
            absA = [
                (2 * ell + 1)
                * 252
                * s0**7
                * max_jacobi(k, 2, 6)
                * max_jacobi(j, 2, 2)
                * (hi**7 - lo**7)
                / (14 * beta_low)
                for k, j in external
            ]
            out.append(
                dict(
                    ell=ell,
                    band=band,
                    weight=dec(mult.upper()),
                    mid=[dec(v.mid()) for v in row],
                    rad=[dec(v.rad().upper() + R("1e-65")) for v in row],
                    absA=[dec(v.upper()) for v in absA],
                )
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--boxes", type=int, default=48)
    p.add_argument("--bands", type=int, default=8)
    a = p.parse_args()
    with open(a.output, "w") as f:
        json.dump(uv_rows(a.boxes, a.bands), f)

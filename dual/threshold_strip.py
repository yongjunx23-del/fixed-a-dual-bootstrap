"""Outward-rounded lower rows on the entire threshold strip (m=1).
Scale each B_(2n) by delta**n/(9**n*p_(2n)); this factor is strictly
positive on the open strip. The joint coefficient sign is imposed in the SDP.
"""

import argparse, json
from math import comb
from flint import arb_poly as Poly
from global_spectrum import Dr, nl
from global_spectrum import (
    R,
    external,
    local,
    s0,
    al,
    au,
    yl,
    yu,
    leg_coefficients,
    dec,
)
from endpoint_costs import ball, panels, max_jacobi, polynomial


def strip(N, nmax):
    nlist = range(nmax + 1)
    x = Poly([0, 1])
    b = R(1) / 256
    qmin = (1 - b * b) / (1 + b * b / 2)
    E = 1 - qmin
    sig = ball(s0, s0 / qmin)
    e = ball(R(0), E)
    cut = s0 / (-3 * al)
    left = al + R(0, "1e-65")
    cuts = [cut * i / N for i in range(N)] + [
        cut + (1 - cut) * i / N for i in range(N + 1)
    ]
    xp = list(panels(cuts, 252 * x**6, 2, 6))
    tp = list(panels([R(i) / N for i in range(N + 1)], 30 * x**2 * (1 - x) ** 2, 2, 2))
    ext = [[R(0) for kj in external] for n in nlist]
    coeff = [
        [z / (9**n * leg_coefficients(n)[-1]) for z in leg_coefficients(n)]
        for n in nlist
    ]
    for ix, (xi, mx, nx) in enumerate(xp):
        low = left if ix < N else -s0 / (3 * xi)
        top = s0 * (xi - 2) / (3 + (1 - xi) ** 2)
        for t, mt, nt in tp:
            a = (1 - t) * low + t * top
            den = 1 - a * xi / s0
            reg = (2 * sig * xi + s0) / (
                sig**2 * xi + sig * s0 - s0 * a / den
            ) - 3 / sig
            g = ((1 - xi) ** 2 * reg - xi * ((1 - xi) + e) / sig) / R.pi()
            r = (sig + 3 * a) / (sig - a)
            mm = [mx[k] * mt[j] for k, j in external]
            nn = [nx[k] * nt[j] for k, j in external]
            for n in range(1, nmax + 1):
                wave = sum(
                    v * r**h * e ** (2 * (n - h)) for h, v in enumerate(coeff[n])
                )
                val = g * wave
                mid, rad = val.mid(), val.rad()
                for i in range(len(external)):
                    ext[n][i] += mid * mm[i] + R(0, rad * nn[i])
    for n in range(1, nmax + 1):
        f = sum(abs(c) * 3**h * E ** (2 * (n - h)) for h, c in enumerate(coeff[n]))
        fp = sum(
            abs(c) * h * 3 ** (h - 1) * E ** (2 * (n - h))
            for h, c in enumerate(coeff[n])
            if h
        )
        for i, (k, j) in enumerate(external):
            # |r'_xi| <= 4/sigma0 max(|a'_low|,|a'_top|) < 300.
            err = (
                252
                * max_jacobi(k, 2, 6)
                * max_jacobi(j, 2, 2)
                * E**2
                * ((7 + 2 * k - E.log() - (1 - E).log()) * f + 300 * fp)
                / (s0 * R.pi())
            )
            ext[n][i] += R(0, err.upper())
    # Uniform rational a-moments. Integrate exactly at sigma0 using
    # d=sigma0-a and bound the variation by integrating |d integrand/dsigma|.
    ap = [polynomial(i, 0, 0, (s0 - x - al) * (1 / (au - al))) for i in range(Dr + 1)]
    d0, d1 = s0 - au, s0 - al

    def primitive(h):
        return (d1 / d0).log() if h == -1 else (d1 ** (h + 1) - d0 ** (h + 1)) / (h + 1)

    ac = [
        [
            sum(
                ap[p][j]
                * comb(i, k)
                * (4 * s0) ** k
                * (-3) ** (i - k)
                * primitive(j - k - 1)
                for k in range(i + 1)
                for j in range(p + 1)
            )
            / (au - al)
            for p in range(Dr + 1)
        ]
        for i in nlist
    ]
    apanel = 8 * N
    da = [R(0) for i in nlist]
    for j in range(apanel):
        a = al + (au - al) * ball(R(j) / apanel, R(j + 1) / apanel) + R(0, "1e-65")
        d = sig - a
        r = (sig + 3 * a) / d
        for i in nlist:
            dr = (
                abs(r) ** i / d**2
                + (4 * i * abs(a) * abs(r) ** (i - 1) / d**3 if i else 0)
            ) / apanel
            da[i] += dr.abs_upper() * (s0 / qmin - s0)
    am = [[v + R(0, da[i].upper()) for v in row] for i, row in enumerate(ac)]
    # y moments in the shifted Legendre basis: int_0^1 t^h P_j(2t-1)dt
    # = (h!)^2/((h-j)!(h+j+1)!) with the integral zero for h<j.
    # Use a centered polynomial about sigma0 to avoid interval cancellation.
    ypoly = [polynomial(j, 0, 0, x) for j in range(Dr + 1)]
    sm = s0
    ylin = 1 + (4 / sm**3) * (yl + (yu - yl) * x)
    ym = []
    for i in nlist:
        mag = max(abs(1 + 4 * yl / s0**3), abs(1 + 4 * yu / s0**3), R(1))
        err = (
            (i * mag ** (i - 1) * 12 * max(abs(yl), abs(yu)) / s0**4 * (s0 / qmin - s0))
            if i
            else R(0)
        )
        ym.append(
            [
                (
                    ((ylin**i * ypoly[j]).integral())(1) + R(0, err.upper())
                    if j <= i
                    else R(0)
                )
                for j in range(Dr + 1)
            ]
        )
    sums = [[R(0)] * nl]
    cumul = [R(0)] * nl
    for h in range(1, nmax + 1):
        first = [sum(am[d][p] * ym[h - 1 - d][j] for d in range(h)) for p, j in local]
        sums.append([f - 8 * v for f, v in zip(first, cumul)])
        cumul = [f + v for f, v in zip(first, cumul)]
    result = []
    for n in range(1, nmax + 1):
        loc = [
            sum(c * e ** (2 * (n - h)) * sums[h][j] for h, c in enumerate(coeff[n]))
            / (R.pi() * sig**4)
            for j in range(nl)
        ]
        row = ext[n] + loc
        result.append(
            dict(
                ell=2 * n,
                mid=list(map(lambda x: dec(x.mid()), row)),
                rad=[dec(v.rad().upper() + R("1e-70")) for v in row],
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--boxes", type=int, default=96)
    args = parser.parse_args()
    with open(args.output, "w") as f:
        json.dump(strip(args.boxes, 10), f)

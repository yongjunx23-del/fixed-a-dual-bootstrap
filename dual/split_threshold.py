"""Total-spectrum interval rows on the threshold strip for the split trial spaces.

The locality integrals of the leading power are evaluated as analytic moments.
All bounds use the normalization delta**n/(9**n*p_2n), including at threshold.
"""

import argparse
from math import comb
from pathlib import Path
from flint import arb_poly as Poly
from global_spectrum import R, dec, al, au, yl, yu, s0
from endpoint_costs import polynomial
from nested_smearing import columns, geometry
from split_pack import put


def moments_a(v, lo, hi, N, J):
    d = R(1) / 3
    t = Poly([0, 1])
    xl = (v - 3 * hi) / (9 * (v + hi))
    xh = (v - 3 * lo) / (9 * (v + lo))
    # alpha = -v+4v/[9(x+1/3)], with x=r_a/9.
    arg = (v + hi) / (hi - lo) - 4 * v / (9 * (hi - lo)) * t
    pp = [polynomial(p, 0, 0, arg) for p in range(J + 1)]
    integrals = [xh - xl, ((xh + d) / (xl + d)).log()]
    integrals += [
        ((xh + d) ** (1 - h) - (xl + d) ** (1 - h)) / (1 - h) for h in range(2, J + 2)
    ]
    out = [[] for _ in pp]
    for i in range(N + 1):
        for p, poly in enumerate(pp):
            out[p].append(
                sum(poly[j] * integrals[j + 1] for j in range(p + 1)) / (hi - lo)
            )
        integrals = [(xh ** (i + 2) - xl ** (i + 2)) / (i + 2)] + [
            integrals[h - 1] - d * integrals[h] for h in range(1, J + 2)
        ]
    return list(map(Poly, out))


def moments_y(v, lo, hi, N, J):
    t = Poly([0, 1])
    s = v**3
    xl = (1 - 4 * hi / s) / 9
    xh = (1 - 4 * lo / s) / 9
    arg = (hi - s / 4) / (hi - lo) + (9 * s / (4 * (hi - lo))) * t
    pp = [polynomial(j, 0, 0, arg) for j in range(J + 1)]
    mon = [(xh ** (i + 1) - xl ** (i + 1)) / (i + 1) for i in range(N + J + 1)]
    return [
        Poly(
            [
                (
                    9
                    * s
                    / (4 * (hi - lo))
                    * sum(poly[j] * mon[i + j] for j in range(q + 1))
                    if i >= q
                    else R(0)
                )
                for i in range(N + 1)
            ]
        )
        for q, poly in enumerate(pp)
    ]


def strip(N=1024, J=7, width="1e-6", first=16):
    # At n>J the external Cauchy contact vanishes on each full-angle chart.
    if first <= J or first < 4 or N < first:
        raise ValueError("invalid threshold spin range")
    keys = columns(J)
    eps = R(width)
    Q = 8 if eps != 0 else 1
    if eps > R(1) / (16 * N):
        raise ValueError("strip outside the Cauchy estimate")
    apo, yp = geometry()[1]["locality_cells"]
    left = al + R(0, "1e-65")
    charts = [
        ("global_Lambda", 0, -au / s0, -left / s0, -yu / s0**3, -yl / s0**3, 1 / s0**4)
    ]
    charts += [
        ("cell_Lambda", i, R(apo[i]), R(apo[i + 1]), R(yp[1]), R(yp[2]), R(1))
        for i in range(3)
    ]
    angles = [R.pi() * (2 * j + 1) / (2 * Q) for j in range(Q)]
    dct = [[((k * t).cos() * (2 if k else 1) / Q) for t in angles] for k in range(Q)]
    samples = {}
    for theta in angles:
        v = 1 + eps * (1 + theta.cos()) / 2
        delta = (1 - 1 / v) ** 2
        for fam, patch, a, b, y, z, fac in charts:
            A = moments_a(v, a, b, N, J)
            Y = moments_y(v, y, z, N, J)
            for p in range(J + 1):
                for q in range(J - p + 1):
                    conv = A[p] * Y[q]
                    sm = R(0)
                    lead = [R(0)]
                    vals = []
                    proj = (
                        R((2 * p + 1) * (2 * q + 1)).sqrt()
                        if fam == "cell_Lambda"
                        else R(1)
                    )
                    for n in range(1, N + 1):
                        fd = conv[n - 1] / 9
                        lead.append(
                            fac * proj * (fd - 8 * sm / 9) / (R.pi() * s0 * v**4)
                        )
                        sm = fd + sm / 9
                        if n < first:
                            continue
                        val = lead[n]
                        h = R(1)
                        for k in range(3):
                            h *= (
                                -R((2 * n - 2 * k) * (2 * n - 2 * k - 1))
                                * delta
                                / (18 * (k + 1) * (4 * n - 2 * k - 1))
                            )
                            val += h * lead[n - k - 1]
                        u = n * eps**2 / 9
                        remainder = (
                            3
                            * fac
                            * proj
                            * (R(n) / 9 + R(4 * n * n) / 81)
                            * u**4
                            * u.exp()
                            / (24 * R.pi() * s0)
                        )
                        vals.append(val + R(0, remainder.upper()))
                    samples.setdefault((fam, patch, p, q), []).append(vals)
    cols = {}
    for key, series in samples.items():
        fam, patch, p, q = key
        fac = (
            1 / s0**4 if fam == "global_Lambda" else R((2 * p + 1) * (2 * q + 1)).sqrt()
        )
        vals = []
        for idx, n in enumerate(range(first, N + 1)):
            z = [s[idx] for s in series]
            coef = [sum(w * t for w, t in zip(row, z)) for row in dct]
            # On the complex circle of radius 1/(16n) the normalized
            # Legendre roots have modulus bound 1+5/(16n). The two
            # divided differences cost at most n/9 and n(n-1)/162.
            M = (
                4
                * fac
                * (R(5) / 16).exp()
                * (R(n) / 9 + R(4 * n * n) / 81)
                / (R.pi() * s0)
            )
            rem = M * (eps * 16 * n) ** Q * R(2) ** (1 - 2 * Q)
            radius = R(0, (sum(abs(t) for t in coef[2:]) + rem).upper())
            vals.append(
                tuple(
                    coef[0] + sg * (coef[1] if Q > 1 else 0) + radius for sg in (-1, 1)
                )
            )
        cols[key] = vals
    rows = []
    for n in range(first, N + 1):
        # For n>J the contact on a full-angle chart vanishes by orthogonality.
        # The desingularized angular quotient is <=3, regular K<=5, and
        # |r_external|<=3. Above the switch the direct pole is separated.
        u = (3 + eps**2) / 9
        ext = (6 * u**n + R(n) / 3 * u ** (n - 1)) / (R.pi() * s0)
        # The constant and the first Chebyshev mode are combined on the
        # total functional. Positivity of both endpoints of this affine
        # polynomial controls every v in the strip, including cancellations.
        for endpoint in range(2 if Q > 1 else 1):
            mid = []
            rad = []
            for key in keys:
                fam, patch, k, j = key
                if fam.endswith("_W"):
                    mult = comb(j + 2, 2) if fam == "panel_W" and patch >= 3 else 1
                    mid.append("0")
                    rad.append(dec((ext * mult).upper()))
                else:
                    val = cols[key][n - first][endpoint]
                    mid.append(dec(val.mid()))
                    rad.append(dec((val.rad() + R("1e-72")).upper()))
            rows.append(dict(ell=2 * n, endpoint=endpoint, mid=mid, rad=rad))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--width", default="1e-6")
    a = p.parse_args()
    put(a.out, strip(a.count, width=a.width))

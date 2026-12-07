"""256-bit interval bounds for spin zero on both excluded energy intervals.
All integrals of polynomial weights used for signed moments are exact up to
outward rounding. The other factor is enclosed on each entire integration box.
"""

from math import comb
from flint import arb_poly as Poly, arb
from global_spectrum import Dc
from global_spectrum import R, s0, external, al, dec


def ball(lo, hi):
    return R((lo + hi) / 2, (hi - lo) / 2)


def polynomial(k, a, b, variable):
    return sum(
        (
            (-1) ** (k - i)
            * comb(k + a, i)
            * comb(k + b, k - i)
            * variable**i
            * (1 - variable) ** (k - i)
            for i in range(k + 1)
        ),
        Poly([]),
    )


def max_jacobi(k, a, b):
    return max(
        R(comb(k + a, i) * comb(k + b, k - i)) / comb(k, i) for i in range(k + 1)
    )


def panels(edges, weight, a, b, degree=None):
    x = Poly([0, 1])
    degree = Dc if degree is None else degree
    polys = [polynomial(k, a, b, x) for k in range(degree + 1)]
    first = [(weight * p).integral() for p in polys]
    second = [(weight * p * p).integral() for p in polys]
    for l, h in zip(edges, edges[1:]):
        moment = [p(h) - p(l) for p in first]
        norm = [(moment[0] * (p(h) - p(l))).sqrt() for p in second]
        yield ball(l, h), moment, norm


def endpoint_data(N=64):
    x = Poly([0, 1])
    cut = s0 / (-3 * al)
    # left_edge is a 248-step root approximation; enlarge its interval.
    left = al + R(0, "1e-65")
    cuts = [cut * i / N for i in range(N)] + [
        cut + (1 - cut) * i / N for i in range(N + 1)
    ]
    xp = list(panels(cuts, 252 * x**6 * (1 - x) ** 2, 2, 6))
    # For X=x_e, integrate the two inverse powers of xi in the weight.
    xp2 = list(panels(cuts, 252 * x**4 * (1 - x) ** 2, 2, 6))
    tp = list(panels([R(i) / N for i in range(N + 1)], 30 * x**2 * (1 - x) ** 2, 2, 2))
    b0 = R(1) / 256
    b1 = 1 - b0
    qmin = (1 - b0 * b0) / (1 + b0 * b0 / 2)
    emax = 1 - qmin
    e = ball(R(0), emax)
    sig = ball(s0, s0 / qmin)
    threshold = [R(0) for _ in external]
    energy = [R(0) for _ in external]
    for ix, ((xi, m1, n1), (_, m2, n2)) in enumerate(zip(xp, xp2)):
        low = left if ix < N else -s0 / (3 * xi)
        top = s0 * (xi - 2) / (3 + (1 - xi) ** 2)
        for t, mt, nt in tp:
            a = (1 - t) * low + t * top
            den = 1 - a * xi / s0
            f = s0**2 / den
            reg = (2 * sig * xi + s0) / (
                sig**2 * xi + sig * s0 - s0 * a / den
            ) - 3 / sig
            for j, (k, l) in enumerate(external):
                energy[j] += f.mid() * m2[k] * mt[l] + R(0, f.rad() * n2[k] * nt[l])
                threshold[j] += reg.mid() * m1[k] * mt[l] + R(
                    0, reg.rad() * n1[k] * nt[l]
                )
    for j, (k, l) in enumerate(external):
        if l == 0:
            p = 252 * (1 - x) ** 7 * x**2 * polynomial(k, 2, 6, 1 - x)
            pole = R(0)
            for i in range(2, p.degree() + 1):
                poly = sum(e**h / (i - h) for h in range(i))
                logabs = emax**i * (-emax.log() - (1 - emax).log())
                pole += p[i] * (-poly + R(0, logabs))
            threshold[j] += pole / sig
    # For sigma>=U and w<=sigma/2,
    # |K-2x/sigma^3| <= 60x/sigma^4+3x^2/sigma^5, x<=w^2.
    # On w>sigma/2 use K=1/(sigma-w)+R, |R|<=3/sigma,
    # and integrate the pole after symmetric contact subtraction.
    U = 4 / (1 - b1 * b1) - R(4) / 3
    th = []
    uv = []
    for idx, (k, l) in enumerate(external):
        m = max_jacobi(k, 2, 6) * max_jacobi(l, 2, 2)
        # Bernstein derivative inequality |J'_k| <= 2k max|Bernstein coeff|.
        density = 252 * s0**7 * m
        # tail integrals of |R|+far pole, and of 2x/sigma^3, plus
        # the derivative bound on [sigma/2,3sigma/2] for the near pole.
        contact = density * ((5 * 2**7) / R(7) + 2 * 2**5 / R(5) + 2**9 * (10 + 2 * k))
        re = (
            60 * R(12) / 5 * s0**2 * m / (3 * U**3)
            + 3 * R(42) / 5 * s0**4 * m / (4 * U**4)
            + contact / (7 * U**7)
        ) / (R.pi() * b1)
        uvA = density / (14 * b1 * U**7) if l == 0 else R(0)
        # A0 vanishes identically for every nonconstant angular Jacobi mode.
        thA = 4 * b0 / (1 - b0 * b0) ** 2 * 252 / s0 * emax**2 * m if l == 0 else R(0)
        T = threshold[idx] / R.pi()
        X = energy[idx] / (R.pi() * b1 * U**2)
        th.append((T.mid(), T.rad(), thA))
        # UV negative part of 2<x>/(pi sigma^3) integrates to (-X)_+.
        uv.append((X.mid(), X.rad(), uvA + re))
    return th, uv, 8 * b0 / (1 - b0 * b0) ** 2

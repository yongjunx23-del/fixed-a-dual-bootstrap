"""Parseval upper allowance for the entire UV real-part tail above spin 20."""

from math import comb
from flint import arb_poly as Poly
from global_spectrum import Dc
from global_spectrum import R, external, s0
from endpoint_costs import max_jacobi, polynomial


def bernstein_bound(p):
    d = p.degree()
    if d < 0:
        return R(0)
    coeff = [
        sum(p[k] * comb(i, k) / comb(d, k) for k in range(i + 1)) for i in range(d + 1)
    ]
    return max(map(abs, coeff))


def allowance():
    beta = R(255) / 256
    U = 4 / (1 - beta**2) - R(4) / 3
    x = Poly([0, 1])
    factors = []
    for j in range(Dc + 1):
        g = 30 * x**2 * (1 - x) ** 2 * polynomial(j, 2, 2, x)
        g0, g1, g2 = (
            bernstein_bound(f) for f in (g, g.derivative(), g.derivative().derivative())
        )
        # At w>=U: Delta a>=11, 1-z^2<=60/w, |eta'|,|eta''|<=w/11,
        # and |eta'''|<=4w/11, throughout the physical forward cap.
        c2 = 2 * g1 / 121 + 60 * g2 / 1331
        c1 = 2 * g0 / 11 + 180 * g1 / 121
        c0 = 240 * g0 / 11
        factors.append(
            (c2 / (5 * U**5) + c1 / (6 * U**6) + c0 / (7 * U**7))
            * 252
            * s0**7
            / (42 * beta)
        )
    return [factors[j] * max_jacobi(k, 2, 6) for k, j in external]

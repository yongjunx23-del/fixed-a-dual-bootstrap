"""Necessary large-spin sign at the interior contact of the two growth rates."""

from global_spectrum import Dr, ne
from global_spectrum import R, s0, al, au, yl, yu, local
from endpoint_costs import polynomial
from flint import arb_poly


def edge_rows():
    lo, hi = R(5), R(6)
    for j in range(220):
        v = (lo + hi) / 2
        if (((((27 * v - 120) * v - 114) * v + 108) * v - 81) * v + 28) * v - 4 > 0:
            hi = v
        else:
            lo = v
    v = (lo + hi) / 2
    sig = s0 * v
    delta = (1 - 1 / v) ** 2
    t = arb_poly([0, 1])
    out = []
    for a, side in ((au, 1), (al, -1)):
        r = (sig + 3 * a) / (sig - a)
        l = 1 + 4 * yl / sig**3
        w = 4 * (yu - yl) / sig**3
        h = (r - l) / w
        # integral_0^1 t^j/(h-t) dt, including h<0.
        moments = [(h / (h - 1)).log()]
        for j in range(1, Dr + 1):
            moments.append(h * moments[-1] - R(1) / j)
        d = (2 * (abs(r) * abs(r - delta)).sqrt()) / (4 * sig / (sig - a) ** 2)
        amp = (abs(r / delta - 1)) ** (-R(1) / 4)
        factor = (r - 9) / (r - 1) / (sig - a) * d * amp / w
        f = [polynomial(j, 0, 0, t) for j in range(Dr + 1)]
        out.append(
            [
                side**p * factor * sum(z[i] * moments[i] for i in range(z.degree() + 1))
                for p, j in local
                for z in [f[j]]
            ]
        )
    return v, out[0], out[1]


if __name__ == "__main__":
    import sys, json
    from pathlib import Path

    v, u, l = edge_rows()
    for file in sys.argv[1:]:
        d = list(map(R, json.loads(Path(file).read_text())["coefficients"]))[ne:]
        a = sum(z * x for z, x in zip(u, d))
        b = sum(z * x for z, x in zip(l, d))
        print(file, float(v), float(a), float(b), float(a - abs(b)))

"""Independent threshold audit using exact rational moments (no angular quadrature)."""

import argparse, json
from pathlib import Path
from flint import arb_poly as Poly
from global_spectrum import Dr, ne, nl
from global_spectrum import R, al, au, local, external, s0, dec
from endpoint_costs import polynomial, max_jacobi


def moment_columns(count):
    aL = al + R(0, "1e-65")
    width = au - aL
    L = (s0 + 3 * aL) / (s0 - aL) / 9
    d = R(1) / 3
    x = Poly([0, 1])
    polys = [
        polynomial(i, 0, 0, (s0 - aL) / width - 4 * s0 / (9 * width) * x)
        for i in range(Dr + 1)
    ]
    ypolys = [polynomial(j, 0, 0, (1 + x) * R("0.5")) for j in range(Dr + 1)]
    m = [1 - L, ((1 + d) / (L + d)).log()] + [
        ((1 + d) ** (1 - h) - (L + d) ** (1 - h)) / (1 - h) for h in range(2, Dr + 2)
    ]
    aa = []
    yy = []
    for i in range(count + 1):
        aa.append(
            [sum(p[j] * m[j + 1] for j in range(p.degree() + 1)) / width for p in polys]
        )
        yy.append(
            [
                sum(
                    p[j] / (i + j + 1) for j in range(p.degree() + 1) if not (i + j) % 2
                )
                for p in ypolys
            ]
        )
        m = [(1 - L ** (i + 2)) / (i + 2)] + [m[h - 1] - d * m[h] for h in range(1, Dr + 2)]
    cumulative = [R(0)] * nl
    for n in range(1, count + 1):
        first = [
            sum(aa[i][p] * yy[n - 1 - i][j] for i in range(n)) / 9 for p, j in local
        ]
        yield [(f - 8 * s / 9) / (R.pi() * s0**4) for f, s in zip(first, cumulative)]
        cumulative = [f + s / 9 for f, s in zip(first, cumulative)]


def audit(paths, count):
    results = {}
    frozen = {}
    for path in paths:
        coeff = list(map(R, json.loads(path.read_text())["coefficients"]))
        ext = sum(
            abs(z) * max_jacobi(k, 2, 6) * max_jacobi(j, 2, 2)
            for z, (k, j) in zip(coeff, external)
        )
        frozen[str(path)] = (coeff[ne:], ext * R(13) / (2 * s0 * R.pi()))
        results[str(path)] = []
    for n, col in enumerate(moment_columns(count), 1):
        if n < 15:
            continue
        for name, (c, err) in frozen.items():
            v = sum(z * t for z, t in zip(c, col)) + R(0, (err / 3**n).upper())
            results[name].append(dict(ell=2 * n, lo=dec(v.lower()), hi=dec(v.upper())))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(audit(a.paths, a.count), indent=2))

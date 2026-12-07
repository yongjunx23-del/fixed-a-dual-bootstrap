"""Interval lower enclosures for the independent high-spin threshold moment sequence."""

import argparse
import json
from pathlib import Path
from global_spectrum import R, dec, external, ne, s0
from endpoint_costs import max_jacobi
from threshold_moments import moment_columns


def check(paths, last):
    data = []
    for f in paths:
        c = list(map(R, json.loads(f.read_text())["coefficients"]))
        ext = (
            sum(
                abs(z) * max_jacobi(k, 2, 6) * max_jacobi(j, 2, 2)
                for z, (k, j) in zip(c, external)
            )
            * 13
            / (2 * R.pi() * s0)
        )
        data.append((c[ne:], ext))
    minima = [None] * len(data)
    count = [0] * len(data)
    for n, col in enumerate(moment_columns(last), 1):
        if n <= 256:
            continue
        tail = R(3) ** (-n)
        for i, (loc, ext) in enumerate(data):
            val = (sum(a * b for a, b in zip(loc, col)) - ext * tail).lower()
            if val <= 0:
                count[i] += 1
            if minima[i] is None or val < minima[i][0]:
                minima[i] = (val, n)
    return {
        str(p): dict(
            first_ell=514, last_ell=2 * last, minimum=dec(v), ell=2 * n, nonpositive=cnt
        )
        for p, (v, n), cnt in zip(paths, minima, count)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--count", type=int, default=768)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(check(a.paths, a.count), indent=2))

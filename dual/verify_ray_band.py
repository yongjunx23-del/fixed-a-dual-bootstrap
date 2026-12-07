"""Cross-check a generated UV-band enclosure against independent physical projections."""

import argparse
import json
from pathlib import Path

from global_spectrum import R, s0
from infinite_ray_band import degeneracy_weight
from spin_probes import prep, spectrum


def main():
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = json.loads(args.table.read_text())
    prep(54)
    samples = []
    for n, v in [(11, 210), (13, 400), (20, 950), (40, 2800), (96, 12000)]:
        tau = 1 / R(v)
        kappa = n * (n + R(1) / 2) * tau
        box = next(
            r
            for r in rows
            if R(r["k"][0]) <= kappa <= R(r["k"][1])
            and R(r["tau"][0]) <= tau <= R(r["tau"][1])
        )
        raw = spectrum(R(v), n, [n])[0]
        factor = (s0 * v) ** 3 * R(raw["norm"])
        ratio = max(
            (abs(factor * R(b) - R(m)) / R(rad)).upper()
            for b, m, rad in zip(raw["b"], box["mid"], box["rad"])
        )
        if not ratio < 1:
            raise ValueError(f"column outside enclosure at n={n}, v={v}: {ratio}")
        samples.append(dict(ell=2 * n, v=v, max_fraction_of_radius=float(ratio)))
    checks = []
    for r in rows[::17]:
        a, b = map(R, r["k"])
        t, u = map(R, r["tau"])
        beta = ((1 - u) / (1 + u / 2)).sqrt()
        measure = R(0)
        for n in range(11, 4097):
            frequency = n * (n + R(1) / 2)
            left, right = max(t, a / frequency), min(u, b / frequency)
            if right > left:
                measure += (4 * n + 1) * (right**2 - left**2) / (2 * beta * s0**2)
        bound = degeneracy_weight(a, b, t, u)
        if measure.lower() > bound.upper():
            raise ValueError("underestimated intersection measure")
        checks.append(
            dict(through_n=4096, partial=float(measure), enclosure=float(bound))
        )
    args.output.write_text(
        json.dumps(dict(samples=samples, weights=checks), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

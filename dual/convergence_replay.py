"""Replay frozen coefficients on independent energy and angular quadratures."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from flint import arb_mat
import spin_probes
from global_spectrum import R, dec, gauss
from optimize import cost
from frozen_spectrum import FrozenSpectrum


def prepare(paths, angular, maxspin):
    global witnesses, max_index, frozen
    spin_probes.prep(angular)
    witnesses = [json.loads(Path(f).read_text()) for f in paths]
    coefficients = arb_mat(
        [list(map(R, w["coefficients"])) for w in witnesses]
    ).transpose()
    max_index = maxspin // 2
    frozen = FrozenSpectrum(spin_probes.model, coefficients, max_index)


def panel(task):
    idx, left, right, order = task
    left, right = R(left), R(right)
    spins = list(range(max_index + 1))
    sums = [[R(0)] * 4 for w in witnesses]
    peak = [None] * len(witnesses)
    for x, weight in gauss(order):
        beta = left + (right - left) * x
        tau = (1 - beta**2) / (1 + beta**2 / 2)
        a, b = frozen.evaluate(beta)
        for n in spins:
            for i, trial in enumerate(witnesses):
                bv = b[n, i]
                f = 4 * (4 * n + 1) * cost(a[n, i], bv) / (1 - beta**2) ** 2
                region = (
                    3
                    if idx >= 255
                    else 2 if 2 * n > trial["L"] else 1 if idx == 0 else 0
                )
                sums[i][region] += (right - left) * weight * f
                if peak[i] is None or f > peak[i][0]:
                    peak[i] = (f, 1 / tau, n * 2)
    return [list(map(dec, r)) for r in sums], [
        [dec(f), dec(v), ell] for f, v, ell in peak
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--angular", type=int, default=48)
    p.add_argument("--cell", type=int, default=5)
    p.add_argument("--spin", type=int, default=96)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--log-panels", type=int, default=0)
    a = p.parse_args()
    tasks = [(k, dec(R(k) / 256), dec(R(k + 1) / 256), a.cell) for k in range(255)]
    cuts = [1 - R(1) / (256 * 2**k) for k in range(11)] + [R(1)]
    tasks.extend(
        (255 + j, dec(lo), dec(hi), a.cell + 2)
        for j, (lo, hi) in enumerate(zip(cuts, cuts[1:]))
    )
    if a.log_panels:
        import math

        def velocity(v):
            return ((v - 1) / (v + R(1) / 2)).sqrt()

        def spectral(beta):
            return (1 + beta**2 / 2) / (1 - beta**2)

        tasks = tasks[:192]
        v0 = spectral(R(3) / 4)
        uv = spectral(R(255) / 256)
        for j, (start, end) in enumerate([(v0, uv), (uv, uv * 256)]):
            length = (end / start).log()
            count = math.ceil(float(length / R(2).log()) * a.log_panels)
            edges = [
                velocity(start * (length * k / count).exp()) for k in range(count + 1)
            ]
            tasks.extend(
                (1 if j == 0 else 255, dec(l), dec(h), a.cell)
                for l, h in zip(edges, edges[1:])
            )
        beta = velocity(uv * 256)
        edges = [1 - (1 - beta) / 2**k for k in range(5)] + [R(1)]
        tasks.extend(
            (255, dec(l), dec(h), a.cell + 2) for l, h in zip(edges, edges[1:])
        )
    totals = [[R(0)] * 4 for p in a.paths]
    peaks = [None] * len(a.paths)
    with Pool(a.workers, prepare, (a.paths, a.angular, a.spin)) as pool:
        for values, points in pool.imap_unordered(panel, tasks):
            for i, (vals, point) in enumerate(zip(values, points)):
                for j, x in enumerate(vals):
                    totals[i][j] += R(x)
                if peaks[i] is None or R(point[0]) > R(peaks[i][0]):
                    peaks[i] = point
    a.output.write_text(
        json.dumps(
            dict(
                angular=a.angular,
                log_panels=a.log_panels,
                cell=a.cell,
                spin=a.spin,
                results=[
                    dict(
                        witness=path,
                        regions={
                            k: dec(v)
                            for k, v in zip(["finite", "threshold", "spin", "uv"], vals)
                        },
                        total=dec(sum(vals)),
                        peak=pk,
                    )
                    for path, vals, pk in zip(a.paths, totals, peaks)
                ],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

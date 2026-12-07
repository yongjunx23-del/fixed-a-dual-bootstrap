"""Pointwise replay of a frozen witness on new spectral nodes.
Reports quadrature estimates of the disk cost, including the within-cell variation.
"""

import argparse, json
from multiprocessing import Pool
from pathlib import Path
from global_spectrum import Fields, R, gauss, dec
from optimize import cost


def start(files, order):
    global model, witnesses
    model = Fields(order)
    witnesses = [
        list(map(R, json.loads(Path(f).read_text())["coefficients"])) for f in files
    ]


def sample(task):
    k, lo, hi, order = task
    lo, hi = R(lo), R(hi)
    sums = [[R(0)] * 4 for _ in witnesses]
    minpoints = [None for _ in witnesses]
    for t, w in gauss(order):
        b = lo + (hi - lo) * t
        vals = model.spectral(b, 10)
        for idx, c in enumerate(witnesses):
            for n, (a, v) in enumerate(vals):
                av = sum(x * y for x, y in zip(c, a))
                bv = sum(x * y for x, y in zip(c, v))
                region = 3 if k >= 255 else (2 if n > 8 else (1 if k == 0 else 0))
                part = (4 * n + 1) * 4 / (1 - b * b) ** 2 * cost(av, bv)
                sums[idx][region] += w * (hi - lo) * part
                if minpoints[idx] is None or part > minpoints[idx][0]:
                    minpoints[idx] = (part, n * 2, b)
    return [list(map(dec, row)) for row in sums], [
        (dec(h), ell, dec(b)) for h, ell, b in minpoints
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--order", type=int, default=36)
    p.add_argument("--cell", type=int, default=17)
    a = p.parse_args()
    tasks = [(k, dec(R(k) / 256), dec(R(k + 1) / 256), a.cell) for k in range(255)]
    tasks.extend(
        (255 + k, dec(1 - R(1) / (256 * 2**k)), dec(1 - R(1) / (512 * 2**k)), a.cell)
        for k in range(8)
    )
    tasks.append((263, dec(1 - R(1) / (256 * 2**8)), dec(R(1)), a.cell))
    out = [[R(0)] * 4 for _ in a.files]
    peak = [None] * len(a.files)
    with Pool(a.workers, start, (a.files, a.order)) as pool:
        for totals, pts in pool.imap_unordered(sample, tasks):
            for i, t in enumerate(totals):
                for j in range(4):
                    out[i][j] += R(t[j])
                pt = (R(pts[i][0]), pts[i][1], R(pts[i][2]))
                if peak[i] is None or pt[0] > peak[i][0]:
                    peak[i] = pt
    a.output.write_text(
        json.dumps(
            [
                dict(
                    witness=f,
                    estimate={
                        s: dec(v)
                        for s, v in zip(
                            (
                                "finite",
                                "threshold",
                                "spin18_20",
                                "uv_through20_all_energy",
                            ),
                            row,
                        )
                    },
                    peak=[dec(peak[i][0]), peak[i][1], dec(peak[i][2])],
                )
                for i, (f, row) in enumerate(zip(a.files, out))
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

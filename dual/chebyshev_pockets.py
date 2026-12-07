"""Resolve selected negative pockets with two positive-weight energy quadratures."""

import argparse
import json
from pathlib import Path
from multiprocessing import Pool

from flint import arb_mat
from global_spectrum import R, dec, gauss, s0
from split_spectrum import SplitFields
from split_bank import velocity
from optimize import cost


def initialize(paths, order):
    global F, C
    F = SplitFields(3, order, full_window_only=True)
    C = arb_mat(
        [list(map(R, json.loads(p.read_text())["coefficients"])) for p in paths]
    ).transpose()


def probe(item):
    label, v, weight, spins = item
    rows = F.rows(R(v), [ell // 2 for ell in spins])
    B = arb_mat([b for a, b, d in rows]) * C
    A = arb_mat([a for a, b, d in rows]) * C
    out = []
    for h, ell in enumerate(spins):
        for j in range(C.ncols()):
            b = B[h, j] * rows[h][2]
            total = R(weight) * (2 * ell + 1) * cost(A[h, j], b)
            out.append((label, ell, j, v, dec(b), dec(total)))
    return out


def run(paths, panels, order, workers):
    # Costs include only the listed spin and energy bands and are not
    # added to the broader replay, whose support overlaps these bands.
    bands = [
        ("near", "1.004", "1.042", [10, 20, 28, 30, 32, 34, 36, 38, 40]),
        ("middle", "1.155", "1.245", [10, 12, 14, 28, 32, 34, 36]),
    ]
    tasks = []
    for label, lo, hi, spins in bands:
        lo, hi = R(lo), R(hi)
        width = (hi - lo) / panels
        for i in range(panels):
            for t, w in gauss(3):
                v = lo + (i + t) * width
                weight = w * width * s0 / (2 * velocity(v))
                tasks.append((label, dec(v), dec(weight), spins))
    report = {str(p.parent.parent.name + "/" + p.parent.name): {} for p in paths}
    names = list(report)
    with Pool(workers, initialize, (paths, order)) as pool:
        for rows in pool.imap(probe, tasks):
            for label, ell, j, v, b, pay in rows:
                r = (
                    report[names[j]]
                    .setdefault(label, {})
                    .setdefault(ell, dict(cost=R(0), points_negative=0))
                )
                r["cost"] += R(pay)
                if R(b) < 0:
                    r["points_negative"] += 1
                if "min_B" not in r or R(b) < R(r["min_B"]):
                    r.update(min_B=b, v_at_min=v)
    for witness in report.values():
        for band in witness.values():
            for r in band.values():
                r["cost"] = dec(r["cost"])
    return dict(
        panels=panels,
        gauss_nodes_per_panel=3,
        order=order,
        bands=bands,
        witnesses=report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paths", nargs="+", type=Path, required=True)
    p.add_argument("--panels", type=int, required=True)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a.paths, a.panels, a.order, a.workers), indent=2))

"""Higher-order separation with both large-spin congruence classes at each energy."""

import argparse
import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from global_spectrum import R, dec
from split_asymptotic import save
from split_spectrum import SplitFields
from split_tail import contact


def grid(seed):
    shift = R(0) if seed == 1 else R("0.43")
    yield R(1), list(range(1, 321 + 32 * (seed - 1)))
    es = [1 + R(10) ** (-12 + (i + shift) * R(12) / 33) for i in range(34)]
    es += [R("1.1") + (i + shift) * R("0.064") for i in range(151)]
    es += [R(9) * R(2) ** ((i + shift) / 4) for i in range(75)]
    tie = R("5.13562629082051842507998006569755639737715812597830845962858049")
    es += [
        tie + R(sgn) * R(10) ** (-3 + (i + shift) / 4)
        for sgn in (-1, 1)
        for i in range(13)
    ]
    es += [3 + (i + shift) / 62 for i in range(-29, 30)]
    for v in es:
        # Dense consecutive spins at low/middle ell. Probe each parity above it.
        if v < 1.15 or abs(v - tie) < R("0.55"):
            ns = list(range(1, 125)) + [
                x + j for x in range(126 + (seed - 1) * 2, 257, 6) for j in (0, 1)
            ]
        elif abs(v - 3) < 0.52:
            ns = list(range(4, 111)) + [
                x + j for x in range(112 + (seed - 1) * 2, 209, 12) for j in (0, 1)
            ]
        else:
            ns = list(range(1, 38)) + [
                x + j for x in range(40 + (seed - 1) * 2, 225, 8) for j in (0, 1)
            ]
        yield v, ns


def init(q):
    global F
    F = SplitFields(7, q)


def run(payload):
    path, i, v, ns = payload
    if (path / f"{i:05d}.meta").exists():
        return
    v = R(v)
    rows = []
    meta = []
    data = F.rows(v, ns)
    ang = contact(v, ns, F.charts)
    for h, (n, (a, b, scale)) in enumerate(zip(ns, data)):
        if v != 1 and n <= 10 and max(abs(x) for x in b) * scale < R("1e9"):
            continue
        A = {j: (vec[h] / scale) for j, vec in ang.items() if vec[h]} if n > 10 else {}
        for s in ((-1, 1) if A else (0,)):
            r = b.copy()
            for j, val in A.items():
                r[j] += s * 16 * val
            rows.append(r)
            meta.append((dec(v), 2 * n, s))
    save(path, i, rows, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("order", type=int)
    p.add_argument("shard", type=int)
    p.add_argument("shards", type=int)
    p.add_argument("workers", type=int)
    a = p.parse_args()
    path = Path(a.tag)
    path.mkdir(exist_ok=True)
    tasks = [
        (path, i, dec(v), ns)
        for i, (v, ns) in enumerate(grid(1 if a.tag == "polish-fit" else 2))
        if i % a.shards == a.shard
    ]
    with Pool(a.workers, init, (a.order,)) as pool:
        for _ in pool.imap_unordered(run, tasks):
            pass
    (path / f"done-{a.shard}").write_text(
        json.dumps(dict(points=len(tasks), order=a.order))
    )

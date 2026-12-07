"""Unfold the disk at each moderate-spin quadrature point, and prepare guard costs."""

import argparse
import json
from pathlib import Path
from multiprocessing import Pool
from global_spectrum import R, dec
from split_pack import load, put
from split_asymptotic import save
from nested_smearing import columns


def prepare(file):
    z = load(file)
    w = R(z["weight"])
    d = len(columns(7))
    cells = []
    big = []
    rows = []
    meta = []
    fees = [R(0)] * d
    for h, n in enumerate(z["n"]):
        b = list(map(R, z["b"][h]))
        norm = R(z["norm"][h])
        a = {i: R(t) for i, t in z["a"][h] if R(t) != 0}
        wt = w * (4 * n + 1)
        if n > 10 or norm * max(abs(t) for t in b) > R("1e9"):
            ratio = 16 if n > 10 else 1000
            for sign in (-1, 1) if a else (0,):
                v = b.copy()
                for i, t in a.items():
                    v[i] += sign * ratio * t / norm
                row = [dec(t) if t else "0" for t in v]
                if n <= 10:
                    big.append(row)
                else:
                    rows.append(row)
                    meta.append([z["v"], 2 * n, sign])
            if n <= 10:
                for i, t in a.items():
                    fees[i] += wt * abs(t) / ((1 + R(ratio) ** 2).sqrt() + ratio)
        else:
            ac = ["0"] * d
            for i, t in a.items():
                ac[i] = dec(wt * t)
            cells.append(
                dict(
                    n=n, v=z["v"], a=ac, b=[dec(wt * norm * t) if t else "0" for t in b]
                )
            )
    path = Path("foldfree/audit-guards")
    import numpy as np

    p = path / file.name
    if rows:
        put(p, rows)
        np.save(path / (file.name[:5] + ".npy"), np.asarray(rows, dtype=float))
        (path / (file.name[:5] + ".meta")).write_text(json.dumps(meta))
    return cells, big, list(map(dec, fees))


if __name__ == "__main__":
    from sys import argv

    src = Path(argv[1])
    path = Path("foldfree")
    (path / "audit-guards").mkdir(parents=True, exist_ok=True)
    cells = []
    massive = []
    fees = [R(0)] * len(columns(7))
    # Coefficient rows in the kernel bank are immutable. The objective now
    # has one exact SOC for each moderate-spin input node.
    with Pool(int(argv[2])) as pool:
        for c, m, f in pool.imap(prepare, sorted(src.glob("*.json.gz"))):
            cells.extend(c)
            massive.extend(m)
            fees = [x + R(y) for x, y in zip(fees, f)]
    put(path / "cells.json.gz", cells)
    put(path / "massive.json.gz", massive)
    old = json.loads(Path("allowance.json").read_text())
    old.update(massive=list(map(dec, fees)), group=1, source=src.name, unfolded=True)
    (path / "allowance.json").write_text(json.dumps(old))

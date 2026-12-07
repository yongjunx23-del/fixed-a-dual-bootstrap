"""Precompute shared 256-bit cell moments; float copies only select exchange rows."""

import argparse, gzip, json
from pathlib import Path
import numpy as np
from global_spectrum import R, dec
from split_spectrum import SplitFields
from split_tail import contact, allowances
from nested_smearing import columns
from multiprocessing import Pool


def load(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def put(p, data):
    with gzip.open(p, "wt", compresslevel=1) as f:
        json.dump(data, f, separators=(",", ":"))


def finite(path, N, group=2):
    keys = columns(N)
    d = len(keys)
    massive = []
    sums = {}
    allow = [R(0)] * d
    for f in sorted(path.glob("*.json.gz")):
        z = load(f)
        w = R(z["weight"])
        for n, a, b, norm in zip(z["n"], z["a"], z["b"], z["norm"]):
            wt = w * (4 * n + 1)
            norm = R(norm)
            a = [R(x) for x in a]
            b = [R(x) for x in b]
            if norm * max(abs(x) for x in b) > R("1e9"):
                # Exact disk upper at a sampled node if B >= 1000 |A|.
                ratio = R(1000)
                for sign in ((-1, 1) if any(a) else (0,)):
                    massive.append(
                        [dec(x + sign * ratio * y / norm) for x, y in zip(b, a)]
                    )
                for j, x in enumerate(a):
                    if x:
                        allow[j] += wt * abs(x) / ((1 + ratio**2).sqrt() + ratio)
                continue
            k = (z["cell"] // group, n)
            pair = sums.get(k)
            if pair is None:
                pair = ([R(0)] * d, [R(0)] * d)
                sums[k] = pair
            for j, (x, y) in enumerate(zip(a, b)):
                if x:
                    pair[0][j] += wt * x
                if y:
                    pair[1][j] += wt * norm * y
    put(
        Path("cells.json.gz"),
        [
            dict(n=n, cell=k, a=list(map(dec, a)), b=list(map(dec, b)))
            for (k, n), (a, b) in sums.items()
        ],
    )
    put(Path("massive.json.gz"), massive)
    Path("allowance.json").write_text(
        json.dumps(
            dict(
                massive=list(map(dec, allow)),
                spin=list(map(dec, allowances(N, 20))),
                spin_cut=20,
                group=group,
            )
        )
    )


def prepare(level, order):
    global model
    model = SplitFields(level, order)


def guards_one(p):
    d = load(p)
    v = R(d["v"])
    ns = d["n"]
    A = contact(v, ns, model.charts)
    rows = []
    meta = []
    for h, (n, b, den) in enumerate(zip(ns, d["b"], d["norm"])):
        # Moderate-spin negative values have a finite disk cost and remain free.
        if v != 1 and n <= 10 and R(den) * max(abs(R(x)) for x in b) < R("1e9"):
            continue
        if v == 1 or not A or n <= 10:
            rows.append(b)
            meta.append((d["v"], 2 * n, 0))
        else:
            a = [(j, dec(vec[h] / R(den))) for j, vec in A.items() if vec[h]]
            for sign in (-1, 1):
                out = b.copy()
                for j, val in a:
                    out[j] = dec(R(b[j]) + sign * R(16) * R(val))
                rows.append(out)
                meta.append((d["v"], 2 * n, sign))
    return meta, rows


def guard_pack(path, N, order, workers):
    files = sorted(path.glob("*.json.gz"))
    target = Path(path.name + "-packed")
    target.mkdir(exist_ok=True)
    with Pool(workers, prepare, (N, order)) as pool:
        for p, (meta, rows) in zip(files, pool.imap(guards_one, files)):
            if rows:
                put(target / p.name, rows)
                np.save(
                    target / (p.stem.split(".")[0] + ".npy"),
                    np.asarray(rows, dtype=float),
                )
            (target / (p.stem.split(".")[0] + ".meta")).write_text(json.dumps(meta))


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    level = int(sys.argv[2])
    if name == "cost":
        finite(Path(name), level)
    else:
        guard_pack(Path(name), level, int(sys.argv[3]), int(sys.argv[4]))

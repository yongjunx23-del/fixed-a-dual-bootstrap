"""Store the common active columns of the extended guard and strip banks contiguously."""

import argparse
import json
from pathlib import Path
import numpy as np
from nested_smearing import columns
from split_pack import load


def write(root, degree):
    keys = columns(degree)
    ids = [
        i
        for i, (f, p, *_) in enumerate(keys)
        if f != "cap_W" and not (f == "panel_W" and p >= 3)
    ]
    parts = [
        p
        for name in ("guards-v2-packed", "audit-guards", "edge-fit")
        for p in sorted((root / name).glob("*.npy"))
    ]
    if not all((root / (s + ".done")).is_file() for s in ("guards", "edges", "strip")):
        raise ValueError("incomplete source tables")
    shapes = [np.load(p, mmap_mode="r").shape for p in parts]
    assert all(d == len(keys) for m, d in shapes)
    out = root / "contiguous"
    out.mkdir()
    rows = np.lib.format.open_memmap(
        out / "guard.npy",
        mode="w+",
        dtype="f8",
        shape=(sum(m for m, d in shapes), len(ids)),
    )
    k = 0
    for p, (m, d) in zip(parts, shapes):
        rows[k : k + m] = np.load(p, mmap_mode="r")[:, ids]
        k += m
    rows.flush()
    data = load(root / "threshold-strip.json.gz")
    for name in ("mid", "rad"):
        np.save(
            out / (name + ".npy"), [[float(row[name][i]) for i in ids] for row in data]
        )
    (out / "manifest.json").write_text(
        json.dumps(dict(indices=ids, degree=degree, guard_rows=k, strip_rows=len(data)))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("degree", type=int)
    a = p.parse_args()
    write(a.root, a.degree)

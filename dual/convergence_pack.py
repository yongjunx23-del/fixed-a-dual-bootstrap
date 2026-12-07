"""Pack decimal kernel tables without converting them to machine precision."""

import json
from pathlib import Path
import numpy as np
from global_spectrum import ne, nl, nm


def write_table(src, fields, shapes):
    lines = sum(1 for _ in src.open())
    target = [
        np.lib.format.open_memmap(
            str(src.with_suffix("")) + "_" + field + ".npy",
            mode="w+",
            shape=(lines,) + shape,
            dtype="S100",
        )
        for field, shape in zip(fields, shapes)
    ]
    with src.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            for array, field in zip(target, fields):
                val = row[field]
                if isinstance(val, list):
                    if any(len(v) > 100 for v in val):
                        raise OverflowError("decimal width")
                array[i] = val
    for a in target:
        a.flush()


def spectrum():
    info = json.loads(Path("bank.meta.json").read_text())
    shape = (info["count"], info["spin"] // 2 + 1)
    mats = [
        np.lib.format.open_memmap(
            "bank_" + s + ".npy", mode="w+", shape=shape + (size,), dtype="S100"
        )
        for s, size in [("a", ne), ("b", nm)]
    ]
    count = 0
    with open("bank.jsonl") as f:
        for line in f:
            k, l, a, b = json.loads(line)
            for ar, v in zip(mats, (a, b)):
                if any(len(t) > 100 for t in v):
                    raise OverflowError("decimal width")
                ar[k, l // 2] = v
            count += 1
    if count != shape[0] * shape[1]:
        raise ValueError("incomplete bank")
    for ar in mats:
        ar.flush()


if __name__ == "__main__":
    spectrum()
    for name in ["guards", "checks", "inside"]:
        write_table(
            Path(name + ".jsonl"), ["b", "v", "ell", "norm"], [(nm,), (), (), ()]
        )
    write_table(
        Path("corner.jsonl"), ["mid", "rad", "v", "ell"], [(nm,), (nm,), (), ()]
    )

"""Pack screening matrices for the disk integral, retaining the 256-bit source rows."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from global_spectrum import R, dec
from split_pack import load
from nested_smearing import columns


def pack(file):
    z = load(file)
    w = R(z["w"])
    # Spin degeneracy and disk measure are absorbed in both columns.
    b = np.array(z["b"], dtype=float)
    a = np.zeros_like(b)
    last = len(z["a"])
    a[:last, :] = np.asarray(z["a"], dtype=float)
    mult = np.array([float(w) * (4 * i + 1) for i in range(len(b))])
    a *= mult[:, None]
    logs = []
    high = []
    for n, scale in enumerate(z["norm"]):
        bn = np.max(np.abs(b[n]))
        g = R(scale) * w * (4 * n + 1)
        if bn and g * R(float(bn)) > R("1e6"):
            b[n] /= bn
            logs.append(float((g * R(float(bn))).log()))
            high.append(True)
        else:
            if bn:
                b[n] *= float(g)
            logs.append(0.0)
            high.append(False)
    return float(z["v"]), a, b, logs, high


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    meta = json.loads((args.folder / "batch-0.json").read_text())
    assert len(list(args.folder.glob("batch-*.json"))) == meta["shards"]
    files = sorted(args.folder.glob("*.json.gz"))
    assert len(files) == meta["nodes"]
    ids = load(files[0])["indices"]
    dst = args.folder / "packed"
    dst.mkdir()
    shape = (len(files), meta["spin"] // 2 + 1, len(ids))
    arrays = {}
    for name, dims, kind in [
        ("a", (shape[0], meta["level"] + 1, shape[2]), "f8"),
        ("b", shape, "f8"),
        ("logs", shape[:2], "f8"),
        ("high", shape[:2], "?"),
        ("vs", (shape[0],), "f8"),
    ]:
        arrays[name] = np.lib.format.open_memmap(
            dst / (name + ".npy"), mode="w+", dtype=kind, shape=dims
        )
    with Pool(args.workers) as pool:
        for i, (v, a, b, logs, high) in enumerate(pool.imap(pack, files, chunksize=1)):
            arrays["a"][i] = a[: meta["level"] + 1]
            arrays["b"][i] = b
            arrays["vs"][i] = v
            arrays["logs"][i] = logs
            arrays["high"][i] = high
    for a in arrays.values():
        a.flush()
    (dst / "manifest.json").write_text(json.dumps(dict(**meta, indices=ids)))


if __name__ == "__main__":
    main()

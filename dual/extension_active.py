"""Select vulnerable training rows for inexpensive independent starting-vector searches."""

import argparse
import json
from pathlib import Path
import numpy as np
from nested_smearing import columns


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("legacy", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("witness", nargs="+", type=Path)
    args = p.parse_args()
    info = json.loads((args.bank / "batch-0.json").read_text())
    keys = columns(info["level"])
    ids = [
        i
        for i, (f, p, *_) in enumerate(keys)
        if f != "cap_W" and not (f == "panel_W" and p >= 3)
    ]
    units = np.array([1.0 if keys[i][0].endswith("_W") else 1000.0 for i in ids])
    C = []
    for path in args.witness:
        z = json.loads(path.read_text())["coefficients"]
        C.append([float(z[i]) if i < len(z) else 0.0 for i in ids])
    C = np.asarray(C).T
    chosen = []

    def select(b):
        if not len(b):
            return
        norm = (abs(b) * units).max(axis=1)
        b = b[norm > 1e-125] / norm[norm > 1e-125, None]
        if not len(b):
            return
        vals = b @ C
        ix = np.unique(np.argsort(vals, axis=0)[:4])
        chosen.append(b[ix])

    files = sorted(args.bank.glob("*.npz"))
    assert (
        len(files) == info["nodes"]
        and len(list(args.bank.glob("batch-*.json"))) == info["shards"]
    )
    for path in files:
        with np.load(path) as z:
            select(z["b"][z["ell"] >= 40])
    for k in ("guards-v2-packed", "audit-guards"):
        for path in sorted((args.legacy / k).glob("*.npy")):
            select(np.load(path)[:, ids])
    # Store rows in the original physical basis, enabling the usual legacy loader.
    b = np.vstack(chosen)
    args.output.mkdir()
    np.savez_compressed(args.output / "selected.npz", b=b, ids=ids, columns=len(keys))
    (args.output / "metadata.json").write_text(
        json.dumps(
            dict(
                source_grid=info, rows=len(b), incumbents=list(map(str, args.witness))
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

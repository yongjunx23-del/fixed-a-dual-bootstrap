"""Project complete spin training rows on a frozen set of coefficient vectors."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from extension_projection import signature
from nested_smearing import columns


def contract(p):
    with np.load(p) as z:
        ell = z["ell"]
        return z["b"][ell >= 40] @ C


def prepare(matrix):
    global C
    C = matrix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("list", type=Path)
    p.add_argument("name")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    meta = json.loads((args.bank / "batch-0.json").read_text())
    ids = [
        i
        for i, (f, p, *_) in enumerate(columns(meta["level"]))
        if f != "cap_W" and not (f == "panel_W" and p >= 3)
    ]
    coeff = {}
    files = sorted(args.bank.glob("*.npz"))
    assert (
        len(files) == meta["nodes"]
        and len(list(args.bank.glob("batch-*.json"))) == meta["shards"]
    )
    for name in args.list.read_text().splitlines():
        row = json.loads(Path(name).read_text())["coefficients"]
        v = np.asarray([float(row[i]) if i < len(row) else 0.0 for i in ids])
        coeff.setdefault(signature(v), v)
    c = np.asarray(list(coeff.values())).T
    out = args.bank / args.name
    out.mkdir()
    if (args.bank / "packed-rows/manifest.json").is_file():
        from extension_sign_cache import spin_rows

        r = np.vstack([block @ c for block in spin_rows(args.bank) if len(block)])
    else:
        with Pool(args.workers, prepare, (c,)) as pool:
            r = np.vstack(list(pool.imap(contract, files)))
    np.save(out / "b.npy", r)
    (out / "manifest.json").write_text(
        json.dumps(dict(signatures=list(coeff), rows=len(r), spin_min=40, grid=meta))
    )


if __name__ == "__main__":
    main()

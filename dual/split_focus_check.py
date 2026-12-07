"""Quadrature-order check at the archived failure, using the same frozen coefficients."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from global_spectrum import R, dec
from nested_smearing import columns
from split_spectrum import SplitFields


def probe(item):
    order, v, files = item
    data = [json.loads(x.read_text()) for x in files]
    N = max(r["N"] for r in data)
    model = SplitFields(
        N, order, full_window_only=all(r.get("policy") == "full_only" for r in data)
    )
    ells = [92, 94, 96, 98, 100]
    rows = model.rows(R(v), [i // 2 for i in ells])
    out = {}
    for file, r in zip(files, data):
        coef = list(map(R, r["coefficients"]))
        keys = columns(r["N"])
        ret = []
        for ell, (a, b, norm) in zip(ells, rows):
            ext = sum(
                val * t for val, t, key in zip(coef, b, keys) if key[0].endswith("_W")
            )
            loc = sum(
                val * t
                for val, t, key in zip(coef, b, keys)
                if not key[0].endswith("_W")
            )
            ret.append(
                dict(
                    ell=ell,
                    A=dec(sum(val * t for val, t in zip(coef, a))),
                    external=dec(ext * norm),
                    locality=dec(loc * norm),
                    B=dec((ext + loc) * norm),
                    scaled_B=dec(ext + loc),
                )
            )
        out[file.parent.name] = ret
    return str(order), v, out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    files = [Path(x) for x in a.manifest.read_text().splitlines()]
    out = {}
    tasks = [(o, v, files) for o in (64, 96, 128) for v in ("2.9", "3", "3.1")]
    with Pool(9) as pool:
        for o, v, r in pool.imap_unordered(probe, tasks):
            out.setdefault(o, {})[v] = r
    a.out.write_text(json.dumps(out, indent=2))

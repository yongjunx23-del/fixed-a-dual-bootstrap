"""Screen frozen signed spectra on a disjoint large-spin bank."""

import argparse, json, zipfile
from pathlib import Path
import numpy as np
from nested_smearing import columns


def check(folder, witnesses, level, partial=False):
    keys = columns(level)
    idx = [
        i
        for i, (f, p, k, j) in enumerate(keys)
        if f != "cap_W" and not (f == "panel_W" and p >= 3)
    ]
    units = np.array([1.0 if keys[i][0].endswith("_W") else 1.0e3 for i in idx])
    coef = []
    for p in witnesses:
        r = json.loads(p.read_text())
        z = r["coefficients"]
        coef.append([float(z[i]) if i < len(z) else 0.0 for i in idx])
    C = np.array(coef).T
    out = {
        p.parent.name: dict(
            count=0,
            negative=0,
            min_scaled=1e99,
            from40_count=0,
            from40_negative=0,
            from40_min=1e99,
            above192_count=0,
            above192_negative=0,
            above192_min=1e99,
        )
        for p in witnesses
    }
    files = sorted(folder.glob("*.npz"))
    if not partial:
        meta = json.loads((folder / "batch-0.json").read_text())
        assert (
            len(files) == meta["nodes"]
            and len(list(folder.glob("batch-*.json"))) == meta["shards"]
        )
    included = 0
    for f in files:
        try:
            with np.load(f) as z:
                b = z["b"]
                v = float(z["v"])
                ell = z["ell"]
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            if partial:
                continue
            raise
        included += 1
        if not len(ell):
            continue
        norm = np.maximum(1e-125, np.max(abs(b) * units, axis=1))
        score = (b @ C) / norm[:, None]
        for j, d in enumerate(out.values()):
            y = score[:, j]
            k = np.argmin(y)
            d["count"] += len(ell)
            d["negative"] += int(np.sum(y < 0))
            if y[k] < d["min_scaled"]:
                d.update(min_scaled=float(y[k]), v=v, ell=int(ell[k]))
            high = np.flatnonzero(ell >= 40)
            if len(high):
                h = high[np.argmin(y[high])]
                d["from40_count"] += len(high)
                d["from40_negative"] += int(np.sum(y[high] < 0))
                if y[h] < d["from40_min"]:
                    d.update(from40_min=float(y[h]), from40_v=v, from40_ell=int(ell[h]))
            select = np.flatnonzero(ell > 192)
            if len(select):
                k = select[np.argmin(y[select])]
                d["above192_count"] += len(select)
                d["above192_negative"] += int(np.sum(y[select] < 0))
                if y[k] < d["above192_min"]:
                    d.update(
                        above192_min=float(y[k]), above192_v=v, above192_ell=int(ell[k])
                    )
    return dict(files=included, partial=partial, witnesses=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("--level", type=int, default=7)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("witnesses", nargs="+", type=Path)
    a = p.parse_args()
    a.out.write_text(
        json.dumps(check(a.bank, a.witnesses, a.level, a.partial), indent=2)
    )

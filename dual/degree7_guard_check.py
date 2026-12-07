"""Check whether a frozen optimum remains feasible under the added total-spectrum rows."""

import argparse, json
from pathlib import Path
import numpy as np
from nested_smearing import columns


def margins(bank, paths, reference, margin):
    meta = json.loads((bank / "batch-0.json").read_text())
    files = sorted(bank.glob("*.npz"))
    assert (
        len(files) == meta["nodes"]
        and len(list(bank.glob("batch-*.json"))) == meta["shards"]
    )
    ids = [
        i
        for i, (family, patch, *_) in enumerate(columns(meta["level"]))
        if family != "cap_W" and not (family == "panel_W" and patch >= 3)
    ]
    c = []
    for path in [reference, *paths]:
        v = json.loads(path.read_text())["coefficients"]
        c.append([float(v[i]) if i < len(v) else 0 for i in ids])
    c = np.asarray(c).T
    scores = np.full(len(paths), np.inf)
    negative = np.zeros(len(paths), int)
    rowcount = 0
    for f in files:
        with np.load(f) as z:
            b = z["b"][z["ell"] >= 40]
            if not len(b):
                continue
            x = b @ c
            threshold = margin * abs(x[:, 0, None])
            scale = np.maximum(np.maximum(abs(x[:, 1:]), abs(x[:, 0, None])), 1e-300)
            slack = (x[:, 1:] - threshold) / scale
            scores = np.minimum(scores, slack.min(axis=0))
            negative += (slack < 0).sum(axis=0)
            rowcount += len(b)
    return {
        str(p.parent): dict(rows=rowcount, failed=int(k), margin=float(v))
        for p, k, v in zip(paths, negative, scores)
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("bank", type=Path)
    a.add_argument("reference", type=Path)
    a.add_argument("list", type=Path)
    a.add_argument("output", type=Path)
    v = a.parse_args()
    paths = [Path(k) for k in v.list.read_text().splitlines()]
    v.output.write_text(json.dumps(margins(v.bank, paths, v.reference, 0.04), indent=2))

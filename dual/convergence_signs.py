"""Independent high-precision sign replay on physical energy-spin points."""

import argparse
import json
from pathlib import Path
from flint import arb_mat
from global_spectrum import R, dec, s0


def replay(paths, tables):
    coefficients = arb_mat(
        [list(map(R, json.loads(p.read_text())["coefficients"])) for p in paths]
    ).transpose()
    out = {str(p): {} for p in paths}
    for f in tables:
        counts = [0] * len(paths)
        worst = [None] * len(paths)
        total = 0
        with f.open() as stream:
            while True:
                rows = []
                for _ in range(128):
                    line = stream.readline()
                    if not line:
                        break
                    rows.append(json.loads(line))
                if not rows:
                    break
                total += len(rows)
                vals = arb_mat([list(map(R, r["b"])) for r in rows]) * coefficients
                for k, r in enumerate(rows):
                    v = R(r["v"])
                    norm = R(r["norm"])
                    for j in range(len(paths)):
                        if vals[k, j] < 0:
                            counts[j] += 1
                            score = -vals[k, j] * norm
                            if worst[j] is None or score > worst[j][0]:
                                worst[j] = (score, r["v"], r["ell"], -vals[k, j])
        for j, p in enumerate(paths):
            w = worst[j]
            out[str(p)][f.name] = dict(
                points=total,
                negative=counts[j],
                largest_negative_B=(
                    None
                    if w is None
                    else dict(
                        magnitude=dec(w[0]), v=w[1], ell=w[2], normalized=dec(w[3])
                    )
                ),
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paths", type=Path, nargs="+", required=True)
    p.add_argument("--tables", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(replay(a.paths, a.tables), indent=2))

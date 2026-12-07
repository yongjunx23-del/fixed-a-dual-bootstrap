"""Reuse separated physical rows from solved lower-degree programs on identical point grids."""

import argparse
import json
from pathlib import Path
from convergence_solve import Program, GuardPool


def collect(runs):
    families = {}
    for folder in runs:
        r = json.loads((folder / "result.json").read_text())
        program = Program(r["side"], r["Dc"], r["Dr"])
        pools = [GuardPool(v[0], program) for v in r["violations"]]
        for path in sorted(folder.glob("point-*.json")):
            c = program.frozen(json.loads(path.read_text())["x"])
            for p in pools:
                new, _ = p.separate(c)
                p.active.update(new)
                families.setdefault(p.name, set()).update(
                    (p.v[i].hex(), int(p.ell[i])) for i in new
                )
    return {k: sorted(v) for k, v in families.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(collect(a.runs)))

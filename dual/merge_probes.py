"""Move failed held-out signs into a new fit; keep new test rows disjoint."""

import argparse, json
from pathlib import Path
from global_spectrum import R


def merge(fit, test, additional, holdout, oldpoints, out):
    frozen = [
        list(map(R, json.loads(p.read_text())["coefficients"])) for p in oldpoints
    ]
    with (out / "probes.jsonl").open("w") as f, (out / "checks.jsonl").open("w") as c:
        for p in (fit, additional):
            with p.open() as g:
                for line in g:
                    f.write(line)
        with test.open() as g:
            for line in g:
                row = json.loads(line)
                v = list(map(R, row["b"]))
                if frozen:
                    failed = any(sum(z * t for z, t in zip(a, v)) < 0 for a in frozen)
                else:
                    # These two failed held-out nodes were added in the baseline refinement.
                    failed = (row["ell"], row["v"]) in {
                        (
                            128,
                            "109.137266146298460356749226932656239836058745280986069013265353648689484406256",
                        ),
                        (
                            190,
                            "218.274532292596920713498453865312479672117490561972138026530707297378968812511",
                        ),
                    }
                if failed:
                    f.write(line)
                else:
                    c.write(line)
        with holdout.open() as g:
            for line in g:
                c.write(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("fit", "test", "additional", "holdout", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("oldpoints", nargs="*", type=Path)
    a = p.parse_args()
    merge(a.fit, a.test, a.additional, a.holdout, a.oldpoints, a.out)

"""Generate affine, unit-normalized trial directions for the guarded SDPX solve."""

import argparse, json
from decimal import Decimal, localcontext
from pathlib import Path
from nested_smearing import columns


def build(lo, up, dest):
    l, u = [json.loads(f.read_text()) for f in (lo, up)]
    n = l["N"]
    sign = l["side"]
    assert n == u["N"] and sign in (-1, 1) and u["side"] == -sign
    endpoint = "lower" if sign == -1 else "upper"
    with localcontext() as ctx:
        ctx.prec = 85
        a, b = ([Decimal(x) for x in doc["coefficients"]] for doc in [l, u])
        w = [k[0].endswith("_W") for k in columns(n)]
        # Independently vary a mass-zero external combination and two locality
        # directions. All three preserve the signed mass and homogeneous edge relation.
        dirs = {
            "joint": [x + y for x, y in zip(a, b)],
            "locup": [0 if sw else y for sw, y in zip(w, b)],
            "locdiff": [0 if sw else y - x for sw, x, y in zip(w, a, b)],
            "external": [x + y if sw else 0 for sw, x, y in zip(w, a, b)],
        }
        dest.mkdir(exist_ok=True)
        paths = []
        for name, d in dirs.items():
            for t in (Decimal("0.25"), Decimal("2")):
                p = dest / (name + str(t).replace(".", "p") + f"-{n}-{endpoint}")
                p.mkdir(exist_ok=True)
                c = [str(x + t * y) for x, y in zip(a, d)]
                obj = dict(
                    N=n,
                    side=sign,
                    proposal=True,
                    origin="mass-zero " + name,
                    scale=str(t),
                    coefficients=c,
                )
                f = p / "result.json"
                txt = json.dumps(obj)
                if f.exists():
                    assert f.read_text() == txt
                else:
                    f.write_text(txt)
                paths.append(str(f))
        lst = f"{n}.lst" if sign == -1 else f"{n}-upper.lst"
        (dest / lst).write_text("".join(s + "\n" for s in paths))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("lower", "upper", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    build(a.lower, a.upper, a.dest)

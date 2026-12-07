"""Re-evaluate independently identified negative spectra at higher quadrature orders."""

import argparse
import json
from pathlib import Path
from multiprocessing import Pool
from functools import lru_cache

from global_spectrum import R, dec
from split_spectrum import SplitFields


@lru_cache(maxsize=2)
def model(level, order):
    return SplitFields(level, order, full_window_only=True)


def evaluate(item):
    name, v, ell, order = item
    r = json.loads((Path(name) / "result.json").read_text())
    c = list(map(R, r["coefficients"]))
    a, b, d = model(r["N"], order).rows(R(v), [ell // 2])[0]
    x = sum(z * t for z, t in zip(b, c))
    y = sum(z * t for z, t in zip(a, c))
    return dict(
        witness=name,
        v=v,
        ell=ell,
        order=order,
        A=dec(y),
        scaled_B=dec(x),
        B=dec(x * d) if R(v) != 1 else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ledger", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sites = set()
    for ledger in args.ledger:
        for name, r in json.loads(ledger.read_text())["witnesses"].items():
            sites.add((name, "3", 96))
            for zone in ["threshold", "spin", "uv", "threshold_row", "finite"]:
                for entry in [r["worst"].get(zone), r.get("peaks", {}).get(zone)]:
                    if entry and R(entry.get("B") or entry["scaled"]) < 0:
                        sites.add((name, entry["v"], entry["ell"]))
    with Pool(args.workers) as pool:
        rows = pool.map(
            evaluate, [(*site, q) for q in (112, 144) for site in sorted(sites)]
        )
    args.out.write_text(json.dumps(rows, indent=2))

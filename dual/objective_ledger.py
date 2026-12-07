"""Reconstruct the four objective subtotals from SDPX's actual epigraph variables."""

import argparse, json
from pathlib import Path
from global_spectrum import nm
from global_spectrum import R, dec, external
from optimize import threshold_A, active
from endpoint_costs import endpoint_data
from uv_angular import allowance as uv_angular


def ledger(point, uv, strip, cellfile):
    x = list(map(R, point["x"]))
    k = len(active)
    absvars = x[k : k + nm]
    k += nm
    zero, _, weight = endpoint_data()
    totals = dict(finite=R(0), threshold=weight.upper() * x[k], spin=R(0), uv=R(0))
    k += 1

    def charge(name, values):
        totals[name] += sum(z * R(v) for z, v in zip(absvars, values))

    charge("threshold", [v[2].upper() for v in zero])
    for row in strip:
        charge("threshold" if row["ell"] <= 16 else "spin", threshold_A(row["ell"]))
    charge("uv", uv_angular())
    for row in uv:
        totals["uv"] += x[k] * R(row["weight"])
        k += 1
        charge("uv", row["absA"])
    with cellfile.open() as rows:
        for line in rows:
            r = json.loads(line)
            if r["region"] == "uv":
                continue
            totals[r["region"]] += x[k]
            k += 1
    if k != len(x):
        raise ValueError("inconsistent variable layout")
    delta = sum(totals.values()) - R(point["objective"])
    if abs(delta) > R("1e-20"):
        raise ValueError("objective mismatch: " + str(delta))
    return {k: dec(v) for k, v in totals.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("point", "uv", "strip", "cells", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    load = lambda p: json.loads(p.read_text())
    a.output.write_text(
        json.dumps(ledger(load(a.point), load(a.uv), load(a.strip), a.cells), indent=2)
    )

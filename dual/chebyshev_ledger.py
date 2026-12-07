"""Recompute the grid objective on the normalized, frozen witness (all original cells)."""

import argparse
import json
from pathlib import Path

from global_spectrum import R, dec
from nested_smearing import mass
from optimize import cost
from split_pack import load


def ledger(source, bank):
    result = json.loads(source.read_text())
    meta = json.loads((source.parent.parent / "allowance.json").read_text())
    coeff = list(map(R, result["coefficients"]))
    active = [(i, c) for i, c in enumerate(coeff) if c != 0]
    phases = [R(0), R(0)]
    regular = {
        (r["cell"], r["n"]) for r in load(source.parent.parent / "cells.json.gz")
    }
    guarded_cost = R(0)
    guarded_negative = []
    for k in range(1, meta["N_beta"] - 1):
        rows = load(bank / f"{k:04}.json.gz")
        for n in range(meta["spin_cut"] // 2 + 1):
            a = sum(R(rows["a"][n][i]) * c for i, c in active)
            b = sum(R(rows["b"][n][i]) * c for i, c in active)
            h = cost(a, b)
            phases[int(2 * k >= meta["N_beta"])] += h
            if (k, n) not in regular:
                guarded_cost += h
                if b < 0:
                    guarded_negative.append(
                        {
                            "cell": k,
                            "ell": 2 * n,
                            "integrated_B": dec(b),
                            "cost": dec(h),
                        }
                    )
    return dict(
        stored_signed_mass=dec(mass(result["N"], coeff)),
        side=result["side"],
        grid=meta["N_beta"],
        spin_cut=meta["spin_cut"],
        grid_cells_below_sb=dec(phases[0]),
        grid_cells_above_sb=dec(phases[1]),
        recomputed_grid_cost=dec(sum(phases)),
        guarded_cost=dec(guarded_cost),
        guarded_negative=guarded_negative,
        guarded_fee=result["charged"]["large_scale"],
        solver=result["solver"],
        modeled_fees=result["charged"],
        fit_violations=result["violations"],
        min_guard=result.get("min_close_256bit"),
        certified=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(ledger(a.source, a.bank), indent=2))

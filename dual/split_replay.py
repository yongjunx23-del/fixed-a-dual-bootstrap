"""Replay frozen witnesses on disjoint energy rules, including each individual disk."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from flint import arb_mat
from global_spectrum import R, dec
from optimize import cost
from split_pack import load


def init(files):
    global coeff, ncols, C
    coeff = {}
    for f in files:
        r = json.loads(f.read_text())
        coeff[f.parent.name] = list(map(R, r["coefficients"]))
    ncols = max(map(len, coeff.values()))
    C = arb_mat([v + [R(0)] * (ncols - len(v)) for v in coeff.values()]).transpose()


def smaller(best, key, vals):
    if key not in best or R(vals[0]) < R(best[key][0]):
        best[key] = vals


def one(job):
    tag, f = job
    if tag in ("blind", "independent", "polish-check", "edge-check"):
        rows = load(f)
        meta = json.loads(f.with_suffix("").with_suffix(".meta").read_text())
        dots = arb_mat([[R(z) for z in line[:ncols]] for line in rows]) * C
        out = {}
        for k, name in enumerate(coeff):
            worst = {}
            negatives = 0
            for h, (v, ell, sgn) in enumerate(meta):
                z = dots[h, k]
                if z < 0:
                    negatives += 1
                region = {
                    -2: "edge_moment",
                    -4: "edge_bernstein",
                    -6: "edge_tie",
                    -8: "impact",
                }.get(
                    ell,
                    (
                        "threshold"
                        if R(v) == 1
                        else (
                            "pocket"
                            if 2.5 <= float(v) <= 3.5 and 80 <= ell <= 120
                            else "elsewhere"
                        )
                    ),
                )
                smaller(worst, region, [dec(z), v, ell, sgn])
            out[name] = dict(worst=worst, negative=negatives, rows=len(meta))
        return tag, out
    z = load(f)
    n = z["n"]
    v = z["v"]
    w = R(z["weight"])
    den = [R(d) for d in z["norm"]]
    B = arb_mat([[R(t) for t in line[:ncols]] for line in z["b"]]) * C
    AM = arb_mat(len(n), ncols)
    for h, row in enumerate(z["a"]):
        for j, t in row:
            if j < ncols:
                AM[h, j] = R(t)
    A = AM * C
    out = {}
    for k, name in enumerate(coeff):
        charges = {}
        worst = {}
        negative = 0
        target = None
        largest = [R(-1), v, 0]
        for h, i in enumerate(n):
            b = B[h, k] * den[h]
            a = A[h, k]
            ell = 2 * i
            if tag.startswith("focus"):
                negative += int(b < 0)
                smaller(worst, "physical", [dec(b), v, ell])
                smaller(worst, "scaled", [dec(B[h, k]), v, ell])
                if R(v) == 3 and ell == 96:
                    target = dict(A=dec(a), B=dec(b), normalized_B=dec(B[h, k]))
            else:
                pay = w * (4 * i + 1) * cost(a, b)
                zone = z["zone"] if i <= 10 else "high_spin"
                charges[zone] = charges.get(zone, R(0)) + pay
                for cut in [20, 32, 64, 96, 128, 160, 192]:
                    if ell <= cut <= 2 * n[-1]:
                        charges[str(cut)] = charges.get(str(cut), R(0)) + pay
                if ell > 20:
                    smaller(
                        worst,
                        "high_spin",
                        [dec(B[h, k] - 16 * abs(a) / den[h]), v, ell],
                    )
                    negative += int(b < 0)
                if pay > largest[0]:
                    largest = [pay, v, ell]
        out[name] = dict(
            charges={key: dec(t) for key, t in charges.items()},
            worst=worst,
            negative=negative,
            rows=len(n),
            target=target,
        )
        if not tag.startswith("focus"):
            out[name]["largest"] = [dec(largest[0]), v, largest[-1]]
    return tag, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--inputs", nargs="+", required=True, type=Path)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    result = {}
    tasks = []
    for tag in args.tags:
        path = Path(
            {"blind": "blind-v2-packed", "independent": "independent-v3-packed"}.get(
                tag, tag
            )
        )
        files = sorted(path.glob("*.json.gz"))
        if not files:
            raise ValueError(f"empty bank {path}")
        if tag in ("focus1", "audit1", "audit2", "audit3", "polish-check"):
            done = list(path.glob("done-*"))
            expected = sum(json.loads(f.read_text())["points"] for f in done)
            if (
                expected != len(files)
                or len(done)
                != {
                    "focus1": 2,
                    "audit1": 4,
                    "audit2": 5,
                    "audit3": 8,
                    "polish-check": 8,
                }[tag]
            ):
                raise ValueError(f"incomplete bank {path}")
        tasks.extend((tag, f) for f in files)
    with Pool(args.workers, init, (args.inputs,)) as pool:
        for tag, items in pool.imap_unordered(one, tasks):
            for name, item in items.items():
                out = result.setdefault(name, {}).setdefault(
                    tag,
                    dict(charges={}, worst={}, negative=0, rows=0, nodes=0, largest=[]),
                )
                out["nodes"] += 1
                out["rows"] += item["rows"]
                out["negative"] += item["negative"]
                for key, r in item.get("charges", {}).items():
                    out["charges"][key] = out["charges"].get(key, R(0)) + R(r)
                for key, r in item["worst"].items():
                    smaller(out["worst"], key, r)
                if item.get("target"):
                    out["target"] = item["target"]
                if "largest" in item:
                    out["largest"].append(item["largest"])
                    out["largest"].sort(key=lambda a: R(a[0]), reverse=True)
                    del out["largest"][12:]
    for sections in result.values():
        for tag, out in sections.items():
            out["charges"] = {k: dec(v) for k, v in out["charges"].items()}
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Independent positive-weight disk quadrature on threshold, finite and UV intervals."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from flint import arb_mat
from chebyshev_cells import boundaries
from global_spectrum import R, dec, gauss, al, s0
from split_bank import energy, velocity
from split_pack import load, put
from split_spectrum import SplitFields
from optimize import cost
from nested_smearing import columns, geometry


def grid(rule, counts):
    # Subdivide both runs' endpoint cells exactly. The quadrature nodes and
    # the rest of this logarithmic energy mesh differ from all fitted grids.
    cuts = [R(0), R(1), velocity(-3 * al / s0)]
    for count in counts:
        edges = boundaries(count)
        cuts.extend([edges[1], edges[-2]])
    for c, h in geometry()[0][:3]:
        cuts.extend(
            velocity(v) for v in [R(c) - R(h), R(c) + R(h)] if v > 1 + R("1e-55")
        )
    steps = 5 + rule
    cuts.extend(
        velocity(1 + R(10) ** (R(i) / steps)) for i in range(-16 * steps, 8 * steps + 1)
    )
    cuts.extend(velocity(1 + R(i) / 37) for i in range(1, 111, 3 if rule == 1 else 2))
    cuts = sorted(cuts, key=float)
    edges = []
    for x in cuts:
        if not edges or x - edges[-1] > R("1e-45"):
            edges.append(x)
    for lo, hi in zip(edges, edges[1:]):
        for q, w in gauss(rule + 1):
            b = lo + (hi - lo) * q
            yield dec(energy(b)), dec(w * (hi - lo) * 4 / (1 - b * b) ** 2)
    for v in [
        "1",
        "1.0211687529267285",
        "1.1701224108272726",
        "1.2014685227083583",
        "3",
    ]:
        yield v, "0"


def init_model(level, order):
    global F, active
    F = SplitFields(level, order, full_window_only=True)
    active = [
        i
        for i, (f, p, k, j) in enumerate(F.keys)
        if f != "cap_W" and not (f == "panel_W" and p >= 3)
    ]


def build_node(task):
    i, folder, v, w, ell = task
    ns = list(range(ell // 2 + 1))
    rows = F.rows(R(v), ns)
    data = dict(
        v=v,
        w=w,
        indices=active,
        a=[[dec(a[j]) for j in active] for a, b, norm in rows[: F.level + 1]],
        b=[[dec(b[j]) for j in active] for a, b, norm in rows],
        norm=[dec(n) for a, b, n in rows],
    )
    put(folder / f"{i:05}.json.gz", data)


def init_replay(paths, meta):
    global names, C, domains
    names = []
    domains = []
    coeff = []
    for p in paths:
        result = json.loads(p.read_text())
        settings = json.loads((p.parent.parent / "allowance.json").read_text())
        n = settings["N_beta"]
        edges = boundaries(n)
        domains.append((energy(edges[1]), energy(edges[-2]), settings["spin_cut"]))
        names.append(str(p.parent.parent.name + "/" + p.parent.name))
        coeff.append([R(result["coefficients"][i]) for i in meta["indices"]])
    C = arb_mat(coeff).transpose()


def replay_node(path):
    row = load(path)
    a = arb_mat([[R(x) for x in line] for line in row["a"]]) * C
    b = arb_mat([[R(x) for x in line] for line in row["b"]]) * C
    norms = list(map(R, row["norm"]))
    v, w = R(row["v"]), R(row["w"])
    out = []
    for j, (lo, hi, L) in enumerate(domains):
        charges = {}
        worst = {}
        peaks = {}
        count = 0
        for n, norm in enumerate(norms):
            ell = 2 * n
            zone = (
                "uv"
                if v >= hi
                else "spin" if ell > L else "threshold" if v < lo else "finite"
            )
            y = b[n, j]
            B = y * norm
            if v == 1 and n == 0:
                continue
            name = "threshold_row" if v == 1 else zone
            if name not in worst or y < R(worst[name]["scaled"]):
                worst[name] = dict(
                    v=row["v"], ell=ell, scaled=dec(y), B=dec(B) if v != 1 else None
                )
            if y < 0:
                count += 1
            if w:
                charge = w * (2 * ell + 1) * cost(a[n, j] if n < a.nrows() else R(0), B)
                charges[zone] = charges.get(zone, R(0)) + charge
                if zone not in peaks or charge > R(peaks[zone]["quadrature_cost"]):
                    peaks[zone] = dict(
                        v=row["v"], ell=ell, B=dec(B), quadrature_cost=dec(charge)
                    )
        old = dec(b[48, j] * norms[48]) if v == 3 and len(norms) > 48 else None
        out.append((worst, {k: dec(x) for k, x in charges.items()}, count, old, peaks))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["build", "replay"])
    p.add_argument("bank", type=Path)
    p.add_argument("--rule", type=int, default=1)
    p.add_argument("--order", type=int, default=64)
    p.add_argument("--spin", type=int, default=128)
    p.add_argument("--level", type=int, default=3)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--counts", nargs="+", type=int, default=[256, 512])
    p.add_argument("--results", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.action == "build":
        args.bank.mkdir()
        tasks = [
            (i, args.bank, v, w, args.spin)
            for i, (v, w) in enumerate(grid(args.rule, args.counts))
        ]
        with Pool(args.workers, init_model, (args.level, args.order)) as pool:
            for _ in pool.imap_unordered(build_node, tasks):
                pass
        (args.bank / "manifest.json").write_text(
            json.dumps(
                dict(
                    nodes=len(tasks),
                    order=args.order,
                    rule=args.rule,
                    spin=args.spin,
                    counts=args.counts,
                    level=args.level,
                )
            )
        )
        return
    meta = json.loads((args.bank / "manifest.json").read_text())
    files = sorted(args.bank.glob("*.json.gz"))
    if len(files) != meta["nodes"]:
        raise ValueError("incomplete independent grid")
    init_replay(args.results, load(files[0]))
    report = {
        name: dict(charges={}, worst={}, peaks={}, negative_samples=0) for name in names
    }
    with Pool(args.workers) as pool:
        for row in pool.imap(replay_node, files):
            for name, (worst, charges, count, old, peaks) in zip(names, row):
                r = report[name]
                r["negative_samples"] += count
                for zone, x in peaks.items():
                    if zone not in r["peaks"] or R(x["quadrature_cost"]) > R(
                        r["peaks"][zone]["quadrature_cost"]
                    ):
                        r["peaks"][zone] = x
                if old is not None:
                    r["B96_at_3"] = old
                for zone, x in charges.items():
                    r["charges"][zone] = r["charges"].get(zone, R(0)) + R(x)
                for zone, x in worst.items():
                    if zone not in r["worst"] or R(x["scaled"]) < R(
                        r["worst"][zone]["scaled"]
                    ):
                        r["worst"][zone] = x
    for r in report.values():
        r["charges"] = {k: dec(x) for k, x in r["charges"].items()}
    args.out.write_text(json.dumps(dict(grid=meta, witnesses=report), indent=2))


if __name__ == "__main__":
    main()

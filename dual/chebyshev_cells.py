"""Tabulate the two full-angle Chebyshev panels in the split solver's kernel coordinates."""

import argparse
from multiprocessing import Pool
from pathlib import Path

from global_spectrum import R, al, dec, gauss, s0
from nested_smearing import columns, geometry
from split_bank import energy, velocity
from split_pack import load, put
from split_spectrum import SplitFields


def boundaries(count):
    if count < 4 or count & (count - 1):
        raise ValueError("cell count must be a power of two of at least four")
    split = velocity(-3 * al / s0)
    edges = [R(0)]
    for lo, hi in [(R(0), split), (split, R(1))]:
        for k in range(1, count // 2):
            edges.append(lo + (hi - lo) * (R.pi() * k / count).sin() ** 2)
        edges.append(hi)
    return edges


def initialize(level, order):
    global fields
    fields = SplitFields(level, order, full_window_only=True)


def integrate(item):
    k, lo, hi, breaks, spin, q, folder = item
    lo, hi = R(lo), R(hi)
    parts = [lo] + [R(x) for x in breaks if lo < R(x) < hi] + [hi]
    indices = list(range(spin // 2 + 1))
    a = [[R(0)] * len(fields.keys) for _ in indices]
    b = [[R(0)] * len(fields.keys) for _ in indices]
    for left, right in zip(parts, parts[1:]):
        for t, wt in gauss(q):
            beta = left + (right - left) * t
            weight = wt * (right - left) * 4 / (1 - beta * beta) ** 2
            for n, (ar, br, norm) in enumerate(fields.rows(energy(beta), indices)):
                wa = (4 * n + 1) * weight
                wb = wa * norm
                for j, (av, bv) in enumerate(zip(ar, br)):
                    if av != 0:
                        a[n][j] += wa * av
                    if bv != 0:
                        b[n][j] += wb * bv
    put(
        folder / f"{k:04}.json.gz",
        dict(
            cell=k,
            a=[list(map(dec, row)) for row in a],
            b=[list(map(dec, row)) for row in b],
        ),
    )


def build(args):
    folder = Path(args.bank)
    folder.mkdir()
    edges = boundaries(args.count)
    breaks = sorted(
        {
            dec(velocity(v))
            for c, h in geometry()[0][:3]
            for v in (R(c) - R(h), R(c) + R(h))
            if v > 1 + R("1e-55")
        },
        key=float,
    )
    tasks = [
        (
            k,
            dec(edges[k]),
            dec(edges[k + 1]),
            breaks,
            args.spin,
            args.quadrature,
            folder,
        )
        for k in range(1, args.count - 1)
    ]
    with Pool(args.workers, initialize, (args.level, args.order)) as pool:
        for _ in pool.imap_unordered(integrate, tasks):
            pass
    import json

    (folder / "manifest.json").write_text(json.dumps(vars(args), indent=2))


def pack(args):
    import json

    folder = Path(args.bank)
    meta = json.loads((folder / "manifest.json").read_text())
    if args.spin > meta["spin"] or args.spin % 2 or args.spin < 2 * meta["level"]:
        raise ValueError("invalid retained spectral spin")
    size = len(columns(meta["level"]))
    out = Path(args.output)
    out.mkdir()
    cells, signs = [], []
    fees = [R(0)] * size
    for k in range(1, meta["count"] - 1):
        data = load(folder / f"{k:04}.json.gz")
        for n in range(args.spin // 2 + 1):
            a, b = data["a"][n], data["b"][n]
            scale = max(abs(R(x)) for x in b)
            if scale <= R("1e9"):
                cells.append(dict(cell=k, n=n, a=a, b=b))
                continue
            # Stabilize the integrated cone with the existing large-scale search
            # restriction. Its positive-disk allowance is included in the objective.
            ar = list(map(R, a))
            br = list(map(R, b))
            for sign in ((-1, 1) if any(x != 0 for x in ar) else (0,)):
                signs.append(
                    [dec((y + sign * 1000 * x) / scale) for x, y in zip(ar, br)]
                )
            for i, x in enumerate(ar):
                fees[i] += abs(x) / (1000 + R(1000001).sqrt())
    put(out / "cells.json.gz", cells)
    put(out / "massive.json.gz", signs)
    (out / "allowance.json").write_text(
        json.dumps(
            dict(
                massive=list(map(dec, fees)),
                spin=["0"] * size,
                spin_cut=args.spin,
                grid="two_panel_chebyshev",
                N_beta=meta["count"],
                level=meta["level"],
                order=meta["order"],
                quadrature=meta["quadrature"],
                cells=len(cells),
                scaled_rows=len(signs),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("build")
    p.add_argument("bank")
    for name in ("count", "spin", "level", "order", "quadrature", "workers"):
        p.add_argument("--" + name, type=int, required=True)
    p = sub.add_parser("pack")
    p.add_argument("bank")
    p.add_argument("output")
    p.add_argument("--spin", type=int, required=True)
    args = parser.parse_args()
    (build if args.action == "build" else pack)(args)

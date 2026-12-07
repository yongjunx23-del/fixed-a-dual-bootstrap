"""Contract the frozen normalized witnesses with the uncompressed 256-bit point banks."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from flint import arb_mat
from global_spectrum import R, dec
from nested_smearing import columns, mass
from optimize import cost
from split_pack import load
from split_solve import uv_allowance


def init(paths, idx, first, last):
    global C, selected, first_wave, last_wave
    first_wave = first // 2
    last_wave = last // 2 if last is not None else None
    cols = []
    for p in paths:
        r = json.loads(p.read_text())
        c = list(map(R, r["coefficients"]))
        cols.append([c[k] if k < len(c) else R(0) for k in idx])
    selected = [i for i in range(len(idx)) if any(row[i] != 0 for row in cols)]
    C = arb_mat([[row[i] for i in selected] for row in cols]).transpose()


def node(path):
    raw = load(path)
    a = arb_mat([[R(row[i]) for i in selected] for row in raw["a"]]) * C
    stop = len(raw["b"]) if last_wave is None else last_wave + 1
    b = (
        arb_mat([[R(row[i]) for i in selected] for row in raw["b"][first_wave:stop]])
        * C
    )
    w = R(raw["w"])
    scales = list(map(R, raw["norm"]))
    v = raw["v"]
    out = []
    for j in range(C.ncols()):
        total = R(0)
        high = R(0)
        peak = (R(0), 0)
        for n in range(first_wave, stop):
            B = b[n - first_wave, j] * scales[n]
            val = w * (4 * n + 1) * cost(a[n, j] if n < a.nrows() else R(0), B)
            total += val
            if n > 16:
                high += val
            if val > peak[0]:
                peak = (val, n)
        out.append((dec(total), dec(high), dec(peak[0]), 2 * peak[1], v))
    return out


def audit(args):
    files = sorted(args.folder.glob("*.json.gz"))
    meta = json.loads((args.folder / "batch-0.json").read_text())
    assert len(files) == meta["nodes"]
    assert (
        0
        <= args.min_spin
        <= (args.max_spin if args.max_spin is not None else meta["spin"])
        <= meta["spin"]
    )
    assert args.min_spin % 2 == 0 and (args.max_spin is None or args.max_spin % 2 == 0)
    meta.update(
        min_spin=args.min_spin,
        max_spin=meta["spin"] if args.max_spin is None else args.max_spin,
    )
    tracks = [{"total": R(0), "above_32": R(0), "peak": R(0)} for p in args.witness]
    with Pool(
        args.workers,
        init,
        (args.witness, load(files[0])["indices"], args.min_spin, args.max_spin),
    ) as pool:
        for values in pool.imap(node, files):
            for r, (s, h, p, ell, v) in zip(tracks, values):
                r["total"] += R(s)
                r["above_32"] += R(h)
                if R(p) > r["peak"]:
                    r.update(peak=R(p), ell=ell, v=v)
    out = {}
    for p, r in zip(args.witness, tracks):
        w = json.loads(p.read_text())
        cs = list(map(R, w["coefficients"]))
        fees = uv_allowance(columns(w["N"]))
        fee = sum(abs(c) * f for c, f in zip(cs, fees))
        out[p.parent.name] = dict(
            disk_cost=dec(r["total"]),
            fixed_uv_fee=dec(fee),
            cost=dec(r["total"] + fee),
            signed_mass=dec(mass(w["N"], cs)),
            above_spin32=dec(r["above_32"]),
            largest_node=dict(cost=dec(r["peak"]), v=r.get("v"), ell=r.get("ell")),
        )
    args.out.write_text(json.dumps(dict(grid=meta, witnesses=out), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--min-spin", type=int, default=0)
    p.add_argument("--max-spin", type=int)
    p.add_argument("--witness", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    audit(p.parse_args())

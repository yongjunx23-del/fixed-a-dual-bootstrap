"""Replay a fixed set of witnesses with exact spin prefixes on one energy rule."""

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


def start(paths, indices, cutoffs):
    global selected, coefficients, limits
    limits = cutoffs
    vectors = [json.loads(path.read_text())["coefficients"] for path in paths]
    selected = [
        j
        for j, k in enumerate(indices)
        if any(k < len(c) and R(c[k]) != 0 for c in vectors)
    ]
    coefficients = arb_mat(
        [
            [R(c[indices[j]]) if indices[j] < len(c) else R(0) for c in vectors]
            for j in selected
        ]
    )


def one(path):
    z = load(path)
    raw_a, raw_b = z["a"], z["b"][: limits[-1] // 2 + 1]
    a, b = [
        arb_mat([[R(row[k]) for k in selected] for row in table]) * coefficients
        for table in (raw_a, raw_b)
    ]
    w = R(z["w"])
    norms = list(map(R, z["norm"][: len(raw_b)]))
    totals = []
    for j in range(coefficients.ncols()):
        prefix = R(0)
        entries = []
        negatives = 0
        peak = None
        for n, scale in enumerate(norms):
            ar = a[n, j] if n < a.nrows() else R(0)
            br = b[n, j] * scale
            charge = w * (4 * n + 1) * cost(ar, br)
            prefix += charge
            if 2 * n > 192 and br < 0:
                negatives += 1
                if peak is None or charge > R(peak["charge"]):
                    peak = dict(v=z["v"], ell=2 * n, B=dec(br), charge=dec(charge))
            if 2 * n in limits:
                entries.append(dec(prefix))
        totals.append((entries, negatives, peak))
    return totals


def replay(args):
    grid = json.loads((args.bank / "batch-0.json").read_text())
    all_files = sorted(args.bank.glob("*.json.gz"))
    assert (
        len(all_files) == grid["nodes"]
        and len(list(args.bank.glob("batch-*.json"))) == grid["shards"]
    )
    limits = sorted(set(args.cutoffs))
    assert (
        limits
        and min(limits) >= 0
        and all(k % 2 == 0 for k in limits)
        and max(limits) <= grid["spin"]
    )
    assert 0 <= args.shard < args.shards and len(all_files) >= args.shards
    files = all_files[args.shard :: args.shards]
    amounts = [[R(0) for _ in limits] for p in args.witness]
    negatives = [0] * len(amounts)
    peaks = [None] * len(amounts)
    idx = load(files[0])["indices"]
    with Pool(args.workers, start, (args.witness, idx, limits)) as pool:
        for data in pool.imap(one, files):
            for j, (entries, neg, peak) in enumerate(data):
                if peak and (
                    peaks[j] is None or R(peak["charge"]) > R(peaks[j]["charge"])
                ):
                    peaks[j] = peak
                negatives[j] += neg
                for k, val in enumerate(entries):
                    amounts[j][k] += R(val)
    records = {}
    for p, vals, neg, peak in zip(args.witness, amounts, negatives, peaks):
        data = json.loads(p.read_text())
        coeff = list(map(R, data["coefficients"]))
        fee = sum(
            x * abs(c)
            for x, c in zip(uv_allowance(columns(data["N"])), coeff, strict=True)
        )
        records[p.parent.name] = dict(
            disk=[dec(x) for x in vals],
            fixed_uv_fee=dec(fee),
            signed_mass=dec(mass(data["N"], coeff)),
            negative_above_192=neg,
            largest_negative=peak,
        )
    args.out.write_text(
        json.dumps(
            dict(
                grid=grid,
                cutoffs=limits,
                shard=args.shard,
                shards=args.shards,
                files=len(files),
                witnesses=records,
            ),
            indent=2,
        )
    )


def merge(parts, out):
    docs = [json.loads(p.read_text()) for p in parts]
    one = docs[0]
    grid = one["grid"]
    limits = one["cutoffs"]
    m = one["shards"]
    assert sorted(d["shard"] for d in docs) == list(range(m))
    assert all(
        d["cutoffs"] == limits
        and d["shards"] == m
        and d["grid"] == grid
        and d["witnesses"].keys() == one["witnesses"].keys()
        and d["files"] == len(range(d["shard"], grid["nodes"], m))
        for d in docs
    )
    rows = {}
    for w in one["witnesses"]:
        r = [d["witnesses"][w] for d in docs]
        assert (
            len({z["fixed_uv_fee"] for z in r})
            == len({z["signed_mass"] for z in r})
            == 1
        )
        totals = [sum(R(z["disk"][k]) for z in r) for k in range(len(limits))]
        assert all(
            a <= b or abs(a - b) < R("1e-60") for a, b in zip(totals, totals[1:])
        )
        rows[w] = dict(
            signed_mass=r[0]["signed_mass"],
            fixed_uv_fee=r[0]["fixed_uv_fee"],
            negative_above_192=sum(z["negative_above_192"] for z in r),
            largest_negative=max(
                (z["largest_negative"] for z in r if z.get("largest_negative")),
                key=lambda h: float(R(h["charge"]).log()),
                default=None,
            ),
            disk=dict(zip(limits, map(dec, totals))),
            cost={l: dec(v + R(r[0]["fixed_uv_fee"])) for l, v in zip(limits, totals)},
        )
    out.write_text(
        json.dumps(dict(grid=grid, cutoffs=limits, witnesses=rows), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cmd = parser.add_subparsers(required=True, dest="cmd")
    r = cmd.add_parser("replay")
    r.add_argument("bank", type=Path)
    r.add_argument("--witness", type=Path, nargs="+", required=True)
    r.add_argument("--cutoffs", type=int, nargs="+", required=True)
    for k in ("shard", "shards", "workers"):
        r.add_argument("--" + k, type=int, required=True)
    r.add_argument("--out", type=Path, required=True)
    m = cmd.add_parser("merge")
    m.add_argument("parts", nargs="+", type=Path)
    m.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    if a.cmd == "merge":
        merge(a.parts, a.out)
    else:
        replay(a)

"""Hold out the spin grid, then recompute its least-positive points and fixed threshold probes."""

import argparse
import json
from multiprocessing import Pool
from functools import lru_cache
from pathlib import Path
from global_spectrum import R, dec
from split_spectrum import SplitFields
from ladder_spin_check import check


@lru_cache(None)
def field(level, order):
    return SplitFields(level, order, full_window_only=True)


def exact(item):
    paths, energy, spins, order, *cache = item
    vals = [json.loads(p.read_text()) for p in paths]
    level = max(w["N"] for w in vals)
    rows = {}
    if cache and cache[0] is not None:
        from degree7_probe_cache import read_rows

        assert level <= 7
        level = 7
        rows = read_rows(cache[0], level, order, energy, spins)
    missing = [ell for ell in spins if ell not in rows]
    if missing:
        direct = field(level, order).rows(R(energy), [ell // 2 for ell in missing])
        rows.update({ell: (b, factor) for ell, (_, b, factor) in zip(missing, direct)})
    out = []
    for p, w in zip(paths, vals):
        c = list(map(R, w["coefficients"]))
        for ell in spins:
            b, factor = rows[ell]
            val = sum(v * z for v, z in zip(c, b))
            out.append(
                dict(
                    witness=p.parent.name,
                    v=energy,
                    ell=ell,
                    order=order,
                    scaled_B=dec(val),
                    B=dec(val * factor),
                )
            )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--extra-bank", type=Path, action="append", default=[])
    p.add_argument("--probe-cache", type=Path)
    p.add_argument("witnesses", type=Path, nargs="+")
    a = p.parse_args()
    result = check(a.bank, a.witnesses, a.level)
    result["grid"] = json.loads((a.bank / "batch-0.json").read_text())
    result["subgrids"] = [
        dict(
            bank=str(a.bank),
            grid=result["grid"],
            witnesses={k: v.copy() for k, v in result["witnesses"].items()},
        )
    ]
    for folder in a.extra_bank:
        meta = json.loads((folder / "batch-0.json").read_text())
        scan = check(folder, a.witnesses, meta["level"])
        result["subgrids"].append(
            dict(bank=str(folder), grid=meta, witnesses=scan["witnesses"])
        )
        result["files"] += scan["files"]
        for name, target in result["witnesses"].items():
            src = scan["witnesses"][name]
            for field in (
                "count",
                "negative",
                "from40_count",
                "from40_negative",
                "above192_count",
                "above192_negative",
            ):
                target[field] += src[field]
            for field, vk, lk in (
                ("min_scaled", "v", "ell"),
                ("from40_min", "from40_v", "from40_ell"),
                ("above192_min", "above192_v", "above192_ell"),
            ):
                if src[field] < target[field]:
                    for k in (field, vk, lk):
                        target[k] = src[k]
    if a.extra_bank:
        result["grid"] = dict(
            nodes=result["files"],
            spin=max(g["grid"]["spin"] for g in result["subgrids"]),
        )
    a.out.with_suffix(".screen.json").write_text(json.dumps(result, indent=2))
    sites = {}
    for r in result["witnesses"].values():
        for vk, lk in [
            ("v", "ell"),
            ("from40_v", "from40_ell"),
            ("above192_v", "above192_ell"),
        ]:
            sites.setdefault(str(r[vk]), set()).add(r[lk])
    # The original unstable point and two even-spin classes near threshold.
    # Beyond the main scan, sample both classes near the change of asymptotics.
    for v in [
        "1.0000000031",
        "1.00008",
        "1.0211687529267285",
        "3",
        "5.2",
        "6.31",
        "257",
    ]:
        sites.setdefault(v, set()).update(
            [96, 194, 510, 512, 1022, 1024, 1534, 1536, 2046, 2048]
        )
    if a.extra_bank:
        for v in ["5.03", "5.72", "6.79", "11.91"]:
            sites.setdefault(v, set()).update([2286, 2784, 3806, 4796, 6142, 6144])
        if any(p.name == "edgeblind" for p in a.extra_bank):
            sites.setdefault("5.134967772877", set()).update(
                [1188, 1210, 1212, 1240, 1272]
            )
    tasks = [
        (a.witnesses, v, sorted(spins), order, a.probe_cache)
        for order in (176, 224)
        for v, spins in sites.items()
    ]
    with Pool(a.workers) as pool:
        precise = [row for group in pool.imap_unordered(exact, tasks) for row in group]
    result["high_precision"] = sorted(
        precise, key=lambda r: (r["witness"], float(r["v"]), r["ell"], r["order"])
    )
    a.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

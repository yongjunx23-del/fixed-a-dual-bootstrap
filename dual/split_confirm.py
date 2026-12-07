"""Resolve reported negative signs at fixed (v,ell) as quadrature order increases."""

from multiprocessing import Pool
from pathlib import Path
import json, sys
from global_spectrum import R, dec
from split_spectrum import SplitFields
from split_tail import contact


def run(item):
    path, targets, order = item
    r = json.loads(path.read_text())
    c = list(map(R, r["coefficients"]))
    f = SplitFields(r["N"], order, full_window_only=r.get("policy") == "full_only")
    out = []
    for v, ell, flag in targets:
        a, b, d = f.rows(R(v), [ell // 2])[0]
        if ell > 2 * r["N"]:
            A = contact(R(v), [ell // 2], f.charts)
            a = [A[j][0] if j in A else R(0) for j in range(len(c))]
        x = sum(z * t for z, t in zip(c, b))
        y = sum(z * t for z, t in zip(c, a))
        out.append(
            dict(
                v=v,
                ell=ell,
                reason=flag,
                normalized=dec(x),
                A=dec(y),
                B=dec(x * d) if R(v) != 1 else None,
                Tsign=dec(x) if R(v) == 1 else None,
                scaled_guard=dec(
                    x - (16 * abs(y) / d if ell > 20 and R(v) != 1 else 0)
                ),
            )
        )
    return path.parent.name, order, out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    bank = json.loads(Path(sys.argv[2]).read_text())
    files = [Path(a) for a in Path(sys.argv[3]).read_text().splitlines()]
    tasks = []
    res = {}
    for f in files:
        d = bank.get(f.parent.name, {})
        sites = set()
        for key in ["blind", "polish-check", "audit2", "audit3"]:
            if key not in d:
                continue
            o = d[key]
            for region, entry in o["worst"].items():
                x, v, ell = entry[:3]
                if R(x) < 0 and ell >= 0:
                    sites.add((v, ell, "guard-" + region))
            for pay, v, ell in o.get("largest", [])[:1]:
                if R(pay) > 1:
                    sites.add((v, ell, "disk"))
        for order in (88, 124, 160):
            if sites:
                tasks.append((f, sorted(sites), order))
    with Pool(min(24, len(tasks)) or 1) as pool:
        for name, q, vals in pool.imap_unordered(run, tasks):
            res.setdefault(name, {})[q] = vals
    out.write_text(json.dumps(res, indent=2))

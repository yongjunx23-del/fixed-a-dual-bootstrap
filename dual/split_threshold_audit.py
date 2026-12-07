"""Check sign-enclosing threshold intervals on a saved physical coefficient vector."""

import argparse
import json
from pathlib import Path

from global_spectrum import R, dec
from nested_smearing import columns
from split_pack import load
from split_threshold import strip


def evaluate(rows, source):
    data = json.loads(source.read_text())
    coeff = list(map(R, data["coefficients"]))
    keys = columns(data["N"])
    cap = [
        i
        for i, (typ, p, k, j) in enumerate(keys)
        if typ == "cap_W" or (typ == "panel_W" and p >= 3)
    ]
    upper = None
    lower = None
    negative = {}
    safecount = 0
    for row in rows:
        m = sum(c * R(x) for c, x in zip(coeff, row["mid"]))
        e = sum(abs(c) * R(x) for c, x in zip(coeff, row["rad"]))
        val = (m + e).upper()
        if val < 0:
            negative.setdefault(row["ell"], []).append(row.get("endpoint", 0))
        safecount += int(m - e > 0)
        if lower is None or m - e < R(lower["value"]):
            lower = dict(value=dec((m - e).lower()), ell=row["ell"])
        if upper is None or val < R(upper["value"]):
            upper = dict(
                value=dec(val),
                ell=row["ell"],
                center=dec(m),
                radius=dec(e),
                cap_abs_bound=dec(sum(abs(coeff[i]) * R(row["rad"][i]) for i in cap)),
            )
    return dict(
        N=data["N"],
        side=data["side"],
        policy=data.get("policy", "both"),
        rows=len(rows),
        definitely_negative_spins=sorted(negative),
        positive_lower_rows=safecount,
        most_negative_upper=upper,
        smallest_lower=lower,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--rows", type=Path)
    p.add_argument("--count", type=int, default=320)
    args = p.parse_args()
    J = max(json.loads(f.read_text())["N"] for f in args.sources)
    rs = load(args.rows) if args.rows else strip(args.count, J, "0", 16)
    result = {f.parent.name: evaluate(rs, f) for f in args.sources}
    args.out.write_text(json.dumps(result, indent=2))

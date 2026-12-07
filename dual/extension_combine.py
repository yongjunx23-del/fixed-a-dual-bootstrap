"""Join raw energy-grid replays at a strictly specified spin without counting a fee twice."""

import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path


def combine(inner, outer, split, stop):
    a, b = [json.loads(p.read_text()) for p in (inner, outer)]
    assert a["witnesses"].keys() == b["witnesses"].keys()
    assert (
        32 <= split < stop
        and split in a["cutoffs"]
        and split in b["cutoffs"]
        and stop in b["cutoffs"]
    )
    out = {}
    with localcontext() as ctx:
        ctx.prec = 85
        for w, x in a["witnesses"].items():
            y = b["witnesses"][w]
            assert (
                x["signed_mass"] == y["signed_mass"]
                and x["fixed_uv_fee"] == y["fixed_uv_fee"]
            )
            tail = D(y["disk"][str(stop)]) - D(y["disk"][str(split)])
            assert tail >= 0
            low = D(x["disk"][str(split)])
            out[w] = dict(
                cost=str(low + tail + D(x["fixed_uv_fee"])),
                disk_cost=str(low + tail),
                fixed_uv_fee=x["fixed_uv_fee"],
                signed_mass=x["signed_mass"],
                above_spin32=str(low - D(x["disk"]["32"]) + tail),
                separate_high_spin=str(tail),
            )
    return dict(
        grid=dict(**a["grid"], max_spin=split),
        tail_grid=dict(**b["grid"], min_spin=split + 2, max_spin=stop),
        witnesses=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["inner", "outer", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(combine(args.inner, args.outer, args.split, args.stop), indent=2)
    )

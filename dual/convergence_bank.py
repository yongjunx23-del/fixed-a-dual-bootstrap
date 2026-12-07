"""Common kernel table on nested velocity grids for all tested trial spaces."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import global_spectrum as g


def cell(item):
    index, subdivisions, order, spin = item
    low = g.R(1) / 256 + g.R(index) / subdivisions
    high = low + g.R(1) / subdivisions
    values = g.assemble((index, g.dec(low), g.dec(high), spin // 2, order))
    return [(index, row["ell"], row["a"][: g.ne], row["b"]) for row in values]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--grid", type=int, default=1024)
    p.add_argument("--spin", type=int, default=40)
    p.add_argument("--order", type=int, default=30)
    p.add_argument("--cell-order", type=int, default=6)
    p.add_argument("--workers", type=int, default=48)
    args = p.parse_args()
    if args.grid % 128:
        raise ValueError("velocity grid must be divisible by 128")
    count = 127 * args.grid // 128
    with Pool(args.workers, g.prepare, (args.order,)) as pool, args.output.open(
        "x"
    ) as f:
        for rows in pool.imap(
            cell, ((i, args.grid, args.cell_order, args.spin) for i in range(count))
        ):
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(
            dict(
                grid=args.grid,
                spin=args.spin,
                Dc=g.Dc,
                Dr=g.Dr,
                angular=args.order,
                energy=args.cell_order,
                count=count,
            )
        )
    )

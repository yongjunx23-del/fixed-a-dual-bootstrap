"""Disjoint positive-weight quadratures for the pointwise disk integral."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from chebyshev_cells import boundaries
from global_spectrum import R, dec, gauss
from nested_smearing import geometry
from split_bank import energy, velocity
from chebyshev_audit import init_model, build_node


def nodes(count, q, density=0):
    edges = list(boundaries(count))
    for c, h in geometry()[0][:3]:
        for v in (R(c) - R(h), R(c) + R(h)):
            if v > 1 + R("1e-50"):
                edges.append(velocity(v))
    # Resolve both observed pockets and the approach to the exact threshold.
    for left, right, panels in [("0.003", "0.052", 48), ("0.14", "0.26", 24)]:
        a, b = R(left), R(right)
        edges.extend(velocity(1 + a + (b - a) * i / panels) for i in range(panels + 1))
    edges.extend(velocity(1 + R(10) ** (R(i) / 4)) for i in range(-40, 33))
    if density:
        for left, right, cells in [
            ("1.035", "1.3", 106),
            ("1.3", "3", 170),
            ("3", "6", 750),
            ("6", "10", 300),
            ("10", "15", 100),
        ]:
            a, b = R(left), R(right)
            n = density * cells
            edges.extend(velocity(a + (b - a) * i / n) for i in range(n + 1))
    edges.sort(key=float)
    cuts = []
    for x in edges:
        if not cuts or x - cuts[-1] > R("1e-50"):
            cuts.append(x)
    for lo, hi in zip(cuts, cuts[1:]):
        for y, w in gauss(q):
            b = lo + (hi - lo) * y
            yield dec(energy(b)), dec(w * (hi - lo) * 4 / (1 - b * b) ** 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("count", "q", "level", "order", "spin", "workers", "shard", "shards"):
        p.add_argument("--" + k, type=int, required=True)
    p.add_argument("--density", type=int, default=0)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True)
    sites = list(nodes(a.count, a.q, a.density))
    tasks = [
        (i, a.folder, v, w, a.spin)
        for i, (v, w) in enumerate(sites)
        if i % a.shards == a.shard
    ]
    with Pool(a.workers, init_model, (a.level, a.order)) as pool:
        for _ in pool.imap_unordered(build_node, tasks):
            pass
    (a.folder / f"batch-{a.shard}.json").write_text(
        json.dumps(
            dict(
                level=a.level,
                order=a.order,
                spin=a.spin,
                count=a.count,
                q=a.q,
                density=a.density,
                nodes=len(sites),
                shards=a.shards,
            )
        )
    )

"""Scaled full-angle spin rows on the energies between the threshold and the real-edge tie."""

import argparse, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from global_spectrum import R, dec
from split_spectrum import SplitFields


def energies(shift):
    shift = R(shift)
    grid = [1 + R(10) ** (-9 + (i + shift) / 24) for i in range(218)]
    grid += [1 + (i + shift) / 1000 for i in range(2, 302)]
    grid += [1 + (i + shift) / 32 for i in range(10, 144)]
    grid += [4 + (i + shift) / 45 for i in range(110)]
    grid += [5 + R(2) ** ((i + shift) / 6) for i in range(120)]
    return sorted(grid, key=float)


def start(level, order, stop, sparse=False, screen_all_modes=False):
    global F, idx, ns, full_screen
    full_screen = screen_all_modes
    F = SplitFields(level, order, full_window_only=True)
    idx = [
        i
        for i, (f, p, k, j) in enumerate(F.keys)
        if f != "cap_W" and not (f == "panel_W" and p >= 3)
    ]
    # Both even-spin congruence classes are tested at each energy.
    ns = list(range(1, 101)) + [i + j for i in range(102, stop // 2, 4) for j in (0, 1)]
    if sparse:
        # Dense at the onset of the observed instability, then cover both
        # congruence classes in progressively wider spin bands.
        ns = list(range(2, 65))
        for left, right, step in [(66, 144, 4), (146, 272, 6), (274, stop // 2, 12)]:
            ns.extend(
                n + j
                for n in range(left, min(right, stop // 2) + 1, step)
                for j in (0, 1)
            )
    ns = sorted(n for n in set(ns + [stop // 2 - 1, stop // 2]) if n <= stop // 2)


def build(item):
    folder, i, txt = item
    v = R(txt)
    rows = F.rows(v, ns)
    # Only retain signs where the *unweighted* absorptive kernel is large.
    base = idx if full_screen else [j for j in idx if j < 200]
    b = []
    spins = []
    for n, (a, row, norm) in zip(ns, rows):
        if n < 2 or max(abs(row[j]) for j in base) * norm < R(30):
            continue
        b.append([float(row[j]) for j in idx])
        spins.append(2 * n)
    np.savez(
        folder / f"{i:04}",
        v=float(v),
        ell=np.array(spins),
        b=np.array(b).reshape(len(b), len(idx)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    for arg in ("level", "order", "spin", "shard", "shards", "workers"):
        p.add_argument("--" + arg, required=True, type=int)
    p.add_argument("--shift", default="0.19")
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--screen-all-modes", action="store_true")
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True)
    vs = energies(a.shift)
    tasks = [(a.folder, i, dec(v)) for i, v in enumerate(vs) if i % a.shards == a.shard]
    with Pool(a.workers, start, (a.level, a.order, a.spin, a.sparse, a.screen_all_modes)) as pool:
        for _ in pool.imap_unordered(build, tasks):
            pass
    (a.folder / f"batch-{a.shard}.json").write_text(
        json.dumps(
            dict(
                level=a.level,
                order=a.order,
                spin=a.spin,
                nodes=len(vs),
                shards=a.shards,
                shift=a.shift,
                sparse=a.sparse,
                screen_all_modes=a.screen_all_modes,
            )
        )
    )

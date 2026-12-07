"""Compute total-spectrum rows above the original spin cutoff around the real-edge crossover."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from global_spectrum import R, dec
from split_spectrum import SplitFields


def nodes(role):
    if role in ("edgefit", "edgeblind"):
        train = role == "edgefit"
        offset = 0.22 if train else 0.69
        grid = [4.78 + (k + offset)*0.024 for k in range(37)]
        grid += [5.07 + (k + offset)*0.0085 for k in range(17)]
        if train:
            grid.append(5.134967772877)
        peaks = ([1056,1112,1156,1188,1212,1240,1272,1304,1360,1440,1536,1664]
                 if train else [1044,1092,1144,1180,1204,1228,1260,1292,1340,1396,1492,1596])
    elif role in ("cornerfit", "cornerblind"):
        shift = 0.31 if role == "cornerfit" else 0.77
        grid = [1 + 10 ** (-9 + (i + shift) * 0.39) for i in range(24)]
        grid += [1 + (i + shift) / 23 for i in range(1, 22, 2)]
        grid += [1.91 + (i + shift) * 0.19 for i in range(10)]
        peaks = (
            [1280, 1664, 2112, 2816, 3584, 4352, 5120, 6144]
            if role == "cornerfit"
            else [1244, 1772, 2236, 2908, 3724, 4604, 5636, 6884, 8192]
        )
    elif role == "pilot":
        grid = [4.3, 5.2, 5.58, 6.31, 7.7, 10]
        peaks = [1152, 1408, 1536, 1792, 2048, 2560, 3072, 4096]
    elif role == "far":
        grid = [
            1.00001,
            2.1,
            3.8,
            4.9,
            5.27,
            5.49,
            5.74,
            6.04,
            6.56,
            7.07,
            8.15,
            9.7,
            13.3,
            22.7,
            83.1,
            251.6,
        ]
        peaks = [3076, 4388, 5524, 6144, 8192]
    elif role == "fit":
        grid = [
            1.0000001,
            1.05,
            1.4,
            2.2,
            3,
            3.6,
            4,
            4.4,
            4.7,
            5.2,
            6.31,
            7.5,
            8.5,
            10,
            12,
            14,
            18,
            24,
            37,
            64,
            128,
            257,
            1024,
            6000,
            1e5,
        ]
        grid += [4.65 + i * 0.17 for i in range(30)] + [
            5.35 + i * 0.035 for i in range(15)
        ]
        peaks = [1056, 1152, 1280, 1408, 1536, 1664, 1792, 2048, 2304, 2560, 3072, 4096]
    else:
        off = int(role)
        grid = [
            1.000000009,
            1.002,
            1.09,
            1.6,
            2.65,
            3.13,
            3.87,
            4.31,
            4.57,
            10.31,
            12.87,
            15.1,
            19,
            29,
            42,
            77,
            151,
            317,
            793,
            3351,
            41853,
            321321,
        ]
        grid += [4.61 + (i + 0.071 * off) * 0.209 for i in range(30)] + [
            5.32 + (i + 0.065 * off) * 0.047 for i in range(16)
        ]
        grid = [v + (v - 1) * off * 0.000107 for v in grid]
        peaks = [
            1092,
            1212,
            1324,
            1452,
            1580,
            1716,
            1876,
            2108,
            2372,
            2684,
            3276,
            3964,
            4220,
        ]
    return [format(v, ".16g") for v in sorted(set(grid))], sorted(
        {k + j for k in peaks for j in [-2, 0]}
    )


def start(level, order, ell):
    global field, ids, spins
    field = SplitFields(level, order, full_window_only=True)
    ids = [
        i
        for i, (name, p, *_) in enumerate(field.keys)
        if name != "cap_W" and not (name == "panel_W" and p >= 3)
    ]
    spins = ell


def one(item):
    folder, i, v = item
    rows = field.rows(R(v), [l // 2 for l in spins])
    # The positive spin-dependent growth factor cancels in every sign constraint.
    kept = [
        (ell, row)
        for ell, (_, row, factor) in zip(spins, rows)
        if max(abs(row[j]) for j in ids) * factor >= 30
    ]
    b = np.asarray([[float(row[j]) for j in ids] for _, row in kept]).reshape(
        len(kept), len(ids)
    )
    if not np.isfinite(b).all():
        raise ArithmeticError(v)
    np.savez(
        folder / f"{i:04}",
        v=float(v),
        ell=np.asarray([k for k, _ in kept], dtype=int),
        b=b,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--role", required=True)
    for k in ("level", "order", "workers", "shard", "shards"):
        p.add_argument("--" + k, type=int, required=True)
    a = p.parse_args()
    vs, ell = nodes(a.role)
    a.folder.mkdir(exist_ok=True)
    tasks = [(a.folder, i, v) for i, v in enumerate(vs) if i % a.shards == a.shard]
    with Pool(a.workers, start, (a.level, a.order, ell)) as pool:
        for _ in pool.imap_unordered(one, tasks):
            pass
    (a.folder / f"batch-{a.shard}.json").write_text(
        json.dumps(
            dict(
                nodes=len(vs),
                spin=max(ell),
                spins=ell,
                energies=vs,
                shards=a.shards,
                level=a.level,
                order=a.order,
                role=a.role,
            )
        )
    )

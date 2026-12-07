"""Tabulate shared high-precision spot checks before freezing the degree ladder."""

import argparse, gzip, hashlib, json, os
from pathlib import Path
from functools import lru_cache
from multiprocessing import Pool
from global_spectrum import R, dec
from split_spectrum import SplitFields


def fixed_sites():
    small = [96, 194, 510, 512, 1022, 1024, 1534, 1536, 2046, 2048]
    sites = {
        v: small
        for v in (
            "1.0000000031",
            "1.00008",
            "1.0211687529267285",
            "3",
            "5.2",
            "6.31",
            "257",
        )
    }
    sites.update(
        {
            v: [2286, 2784, 3806, 4796, 6142, 6144]
            for v in ("5.03", "5.72", "6.79", "11.91")
        }
    )
    return sites


@lru_cache(maxsize=2)
def field(level, order):
    return SplitFields(level, order, full_window_only=True)


def path_for(folder, level, order, v):
    key = hashlib.sha256(v.encode()).hexdigest()[:24]
    return folder / f"n{level}-q{order}-{key}.json.gz"


def build(item):
    folder, level, order, v, spins = item
    dst = path_for(folder, level, order, v)
    if dst.exists():
        return
    rows = field(level, order).rows(R(v), [l // 2 for l in spins])
    data = dict(
        level=level,
        order=order,
        v=v,
        rows={
            l: (list(map(dec, b)), dec(factor))
            for l, (_, b, factor) in zip(spins, rows)
        },
    )
    tmp = dst.with_name(dst.name + f".{os.getpid()}")
    with gzip.open(tmp, "wt", compresslevel=2) as fp:
        json.dump(data, fp)
    tmp.replace(dst)


def read_rows(folder, level, order, v, spins):
    dst = path_for(folder, level, order, v)
    if not dst.exists():
        return {}
    with gzip.open(dst, "rt") as fp:
        d = json.load(fp)
    assert d["level"] == level and d["order"] == order and d["v"] == v
    return {
        l: (list(map(R, d["rows"][str(l)][0])), R(d["rows"][str(l)][1]))
        for l in spins
        if str(l) in d["rows"]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    for k in ("order", "workers", "shard", "shards"):
        p.add_argument("--" + k, type=int, required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True)
    items = [
        (a.folder, 7, a.order, v, spins)
        for j, (v, spins) in enumerate(fixed_sites().items())
        if j % a.shards == a.shard
    ]
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(build, items))
    (a.folder / f"q{a.order}-s{a.shard}.done").write_text(str(len(items)))

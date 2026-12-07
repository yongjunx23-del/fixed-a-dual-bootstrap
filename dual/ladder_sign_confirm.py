"""Increase the kernel order at the least positive sampled high-spin spectra."""

import argparse, json
from multiprocessing import Pool
from pathlib import Path
from chebyshev_confirm import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    data = json.loads(a.scan.read_text())
    assert not data["partial"]
    tasks = []
    for name, row in data["witnesses"].items():
        for v, ell in {
            (row["v"], row["ell"]),
            (row["above192_v"], row["above192_ell"]),
        }:
            for order in (160, 224):
                tasks.append((name, str(v), ell, order))
    with Pool(a.workers) as pool:
        out = pool.map(evaluate, tasks)
    a.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

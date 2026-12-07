"""Pointwise guards inside the retained cells with very large spectral scale."""

import argparse, json
from pathlib import Path
from multiprocessing import Pool
from global_spectrum import R, dec
from spin_probes import prep, task


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    tasks = []
    offsets = (
        ["0.074", "0.387", "0.647", "0.941"]
        if a.check
        else ["0.007", "0.233", "0.508", "0.776", "0.993"]
    )
    for k in range(1, 255):
        for t in offsets:
            b = (R(k) + R(t)) / 256
            tasks.append((dec((1 + b * b / 2) / (1 - b * b)), list(range(1, 11))))
    # Both classes of even spin across the finite-energy tie.
    for i in range(85):
        v = R("3.4") + (i + (R("0.43") if a.check else R("0.09"))) * R("0.045")
        tasks.append((dec(v), list(range(9, 53)) + [63, 64, 79, 80, 95, 96]))
    with Pool(a.workers, prep, (48 if a.check else 36,)) as pool, a.output.open(
        "w"
    ) as f:
        for rows in pool.imap(task, tasks):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()

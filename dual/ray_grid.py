"""Fixed spectral-energy validation grid around joint high-spin regimes."""

import json, argparse
from multiprocessing import Pool
from pathlib import Path
from global_spectrum import R, dec
from spin_probes import prep, task


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=15)
    args = p.parse_args()
    for check in (False, True):
        # Extra spectral points are logarithmically spaced in v, independent of ell.
        shift = R("0.41") if check else R("0.13")
        selected = (
            list(range(11, 40, 2))
            + list(range(12, 40, 2))
            + list(range(40, 129, 4))
            + list(range(41, 130, 4))
        )
        tasks = [(dec(2 ** ((R(k) + shift) / 8)), selected) for k in range(18, 110)]
        with Pool(args.workers, prep, (52 if check else 44,)) as pool, Path(
            "ray-check.jsonl" if check else "ray-fit.jsonl"
        ).open("w") as f:
            for rows in pool.imap(task, tasks):
                for row in rows:
                    f.write(json.dumps(row) + "\n")
                f.flush()


if __name__ == "__main__":
    main()

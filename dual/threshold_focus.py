"""Independent near-threshold spectral rows where omitted moderate spins have large cost."""

import json
from pathlib import Path
from multiprocessing import Pool
from global_spectrum import R, dec, nm
from spin_probes import task, prep
from convergence_pack import write_table

if __name__ == "__main__":
    nbeta = 768
    edges = [(R(j) + R("0.31")) / nbeta for j in range(3, nbeta // 2)]
    shifts = [
        (
            dec((1 + b * b / 2) / (1 - b * b)),
            list(range(6, 35)) + [47, 48, 63, 64, 79, 80, 95, 96],
        )
        for b in edges
    ]
    with Pool(48, prep, (50,)) as pool, Path("threshold-focus.jsonl").open("x") as f:
        for rows in pool.imap(task, shifts):
            for r in rows:
                f.write(json.dumps(r) + "\n")
    write_table(
        Path("threshold-focus.jsonl"), ["b", "v", "ell", "norm"], [(nm,), (), (), ()]
    )

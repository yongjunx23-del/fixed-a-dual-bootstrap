"""Resolve the narrow interior spin pockets identified by independent replay."""

import json
from multiprocessing import Pool
from pathlib import Path
from global_spectrum import R, dec
from spin_probes import prep, task

if __name__ == "__main__":
    nlist = list(range(9, 25))
    vlist = [R(3) + (R(k) + R("0.17")) / 160 for k in range(720)]
    work = [(dec(v), nlist) for v in vlist]
    with Pool(48, prep, (46,)) as pool, Path("focus.jsonl").open("x") as dest:
        for rows in pool.imap(task, work):
            for r in rows:
                dest.write(json.dumps(r) + "\n")
    from convergence_pack import write_table
    from global_spectrum import nm

    write_table(Path("focus.jsonl"), ["b", "v", "ell", "norm"], [(nm,), (), (), ()])

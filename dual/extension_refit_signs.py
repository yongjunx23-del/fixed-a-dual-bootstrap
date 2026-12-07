"""Compare spectra of all fixed-space discretization refits on the same blind banks."""

import argparse
import json
from pathlib import Path
from ladder_spin_check import check

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("list", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("banks", type=Path, nargs="+")
    a = p.parse_args()
    paths = [Path(z) for z in a.list.read_text().splitlines() if z]
    scans = {}
    for bank in a.banks:
        meta = json.loads((bank / "batch-0.json").read_text())
        data = check(bank, paths, meta["level"])
        scans[str(bank)] = dict(grid=meta, **data)
    a.out.write_text(json.dumps(scans, indent=2))

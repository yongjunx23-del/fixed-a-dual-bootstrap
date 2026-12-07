"""Parameterized primal SOCP solver using 256-bit Arb banks and 128-bit SDPX.rs."""
import argparse, gzip, json
from pathlib import Path
from flint import arb_mat
from primal_arb_socp import Problem

class FlexProblem(Problem):
    def assemble_bank(self, folder, expected):
        self.impact(False)
        paths = sorted(Path(folder).glob("*.json.gz"))
        if len(paths) != expected:
            raise RuntimeError(f"{folder}: found {len(paths)} energies, expected {expected}")
        for path in paths:
            with gzip.open(path, "rt") as f:
                r = json.load(f)
            self.point(r, self.L)
        for k in ["lin", "y", "re", "im"]:
            setattr(self, k, arb_mat(getattr(self, k)))
        self.offset = arb_mat([[v] for v in self.offset])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--L", type=int, default=40)
    ap.add_argument("--side", choices=["min", "max"], required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--expected", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "result.json").exists():
        print(f"Already done: {out}", flush=True)
        raise SystemExit(0)
    p = FlexProblem(args.D, args.L)
    p.assemble_bank(args.bank, args.expected)
    p.solve(out, args.side)

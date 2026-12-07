"""Sharded 256-bit Arb moment bank builder for arbitrary n and [start, end) slice."""
import argparse
from multiprocessing import Pool
from pathlib import Path
from primal_arb_bank import R, dec, nodes, task

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--order", type=int, default=28)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--cutoffs", type=int, nargs="+", default=[20, 40, 64])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    args = ap.parse_args()
    pts = nodes(args.n, None)
    end = len(pts) if args.end < 0 else min(args.end, len(pts))
    Path(args.folder).mkdir(parents=True, exist_ok=True)
    jobs = [(i, dec(pts[i]), args.D, args.L, args.order, args.folder, False, args.cutoffs)
            for i in range(args.start, end)]
    print(f"Building {len(jobs)} nodes [{args.start}, {end}) of {len(pts)} into {args.folder}", flush=True)
    with Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(task, jobs))
    print(f"Finished shard [{args.start}, {end}) in {args.folder}", flush=True)

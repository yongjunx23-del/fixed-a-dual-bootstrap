"""Slice packed dual kernel bank to target spin L (node-local) and run full-column ladder_refine.py."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--spin", type=int, required=True)
ap.add_argument("--degree", type=int, required=True)
ap.add_argument("--side", choices=["lower", "upper"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--outer", default=os.environ.get("DREF_LOCAL_OUTER", "outer"))
args = ap.parse_args()

out = Path(args.out)
if (out / "result.json").exists():
    print(f"Skip existing {out}", flush=True)
    raise SystemExit(0)
if out.exists():
    shutil.rmtree(out)

sg = 1 if args.side == "upper" else -1
tmp_root = Path(os.environ.get("TMPDIR", "/tmp")) / f"dref_{args.out}_{os.getpid()}"
packed = tmp_root / "packed"
packed.mkdir(parents=True, exist_ok=True)
src_base = Path(os.environ.get("DREF_LOCAL_SRC", args.src))
src = (src_base / "packed").resolve()
g = json.loads((src / "manifest.json").read_text())
ncol = args.spin // 2 + 1
g["spin"] = args.spin
for k in ("vs", "a"):
    shutil.copy2(src / f"{k}.npy", packed / f"{k}.npy")
for k in ("b", "logs", "high"):
    arr = np.load(src / f"{k}.npy", mmap_mode="r")
    np.save(packed / f"{k}.npy", arr[:, :ncol])
(packed / "manifest.json").write_text(json.dumps(g))

warm = f"previous/last7-7-{args.side}/result.json"
cmd = [
    sys.executable, "-Bu", "ladder_refine.py",
    "--degree", str(args.degree), "--side", str(sg),
    "--folder", str(tmp_root), "--outer", str(args.outer),
    "--legacy", os.environ.get("DREF_LOCAL_LEGACY", "legacy"), "--warm", warm,
    "--settings", "settings.json", "--box-factor", "2",
    "--l1", "1e-7", "--predict", "--center",
    "--out", str(out),
]
rc = subprocess.run(cmd).returncode
shutil.rmtree(tmp_root, ignore_errors=True)
raise SystemExit(rc)

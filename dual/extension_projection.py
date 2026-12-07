"""Reuse exact same packed kernel columns for repeated finite-grid optimizations."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def signature(c):
    return hashlib.sha256(np.asarray(c, dtype="<f8").tobytes()).hexdigest()


def read_projection(packed, co, table, project, stop=None):
    keys = [signature(z) for z in co.T]
    best = None
    for manifest in sorted(packed.glob("portfolio*/manifest.json"), reverse=True):
        ids = {
            s: i for i, s in enumerate(json.loads(manifest.read_text())["signatures"])
        }
        hits = [j for j, k in enumerate(keys) if k in ids]
        if best is None or len(hits) > len(best[0]):
            best = hits, manifest.parent, ids
        if len(hits) == len(keys):
            break
    if best and best[0]:
        hits, cache, ids = best
        old = np.load(cache / (table + ".npy"), mmap_mode="r")[:, :stop]
        values = np.take(old, [ids[keys[j]] for j in hits], axis=2)
        if len(hits) == len(keys):
            return values
    else:
        hits = []
    if not (packed / (table + ".npy")).exists():
        raise ValueError(
            f"stored projections do not cover all requested witnesses in {packed}"
        )
    raw = np.load(packed / (table + ".npy"), mmap_mode="r")[:, :stop]
    if not hits:
        return project(raw, co)
    out = np.empty((*raw.shape[:2], len(keys)))
    out[:, :, hits] = values
    missing = [j for j in range(len(keys)) if j not in hits]
    out[:, :, missing] = project(raw, co[:, missing])
    return out


def pack(folder, paths, name="portfolio"):
    from ladder_mixture import project_kernel_columns

    values = [json.loads(p.read_text())["coefficients"] for p in paths]
    bank = folder / "packed"
    meta = json.loads((bank / "manifest.json").read_text())
    cols = dict()
    for row in values:
        v = np.array([float(row[k]) if k < len(row) else 0.0 for k in meta["indices"]])
        cols.setdefault(signature(v), v)
    c = np.array(list(cols.values())).T
    dest = bank / name
    dest.mkdir()
    for t in ("a", "b"):
        if any(bank.glob("portfolio*/manifest.json")):
            values = read_projection(bank, c, t, project_kernel_columns)
            np.save(dest / (t + ".npy"), values)
            del values
            continue
        orig = np.load(bank / (t + ".npy"), mmap_mode="r")
        out = np.lib.format.open_memmap(
            dest / (t + ".npy"),
            mode="w+",
            dtype="f8",
            shape=(*orig.shape[:2], c.shape[1]),
        )
        for i in range(0, len(out), 128):
            out[i : i + 128] = project_kernel_columns(orig[i : i + 128], c)
        out.flush()
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(signatures=list(cols), witnesses=list(map(str, paths))), indent=2
        )
    )


def pack_legacy(folder, paths, degree, side):
    from ladder_quadrature import Coordinates, legacy

    meta = json.loads((folder / "contiguous/manifest.json").read_text())
    coord = Coordinates(degree, -1 if side == "lower" else 1, meta)
    cols = {}
    for p in paths:
        c = json.loads(p.read_text())["coefficients"]
        v = np.array([float(c[i]) if i < len(c) else 0.0 for i in coord.ids])
        cols.setdefault(signature(v), v)
    c = np.asarray(list(cols.values())).T
    physical, mid, rad = legacy(folder, coord)
    margins = np.vstack((physical @ c, mid @ c - rad @ abs(c)))
    dest = folder / f"preproject-{degree}-{side}"
    dest.mkdir()
    np.save(dest / "margins.npy", margins)
    (dest / "manifest.json").write_text(
        json.dumps(dict(signatures=list(cols), rows=len(margins)))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("list", type=Path)
    p.add_argument("--name", default="portfolio")
    p.add_argument("--legacy-degree", type=int)
    p.add_argument("--side", choices=("lower", "upper"))
    a = p.parse_args()
    paths = [Path(z) for z in a.list.read_text().splitlines() if z]
    if a.legacy_degree is not None:
        if a.side is None:
            p.error("--legacy-degree requires --side")
        pack_legacy(a.bank, paths, a.legacy_degree, a.side)
    else:
        pack(a.bank, paths, a.name)

"""Numerical sufficient sign tests on large unweighted spectral kernels."""

import json
from pathlib import Path
import numpy as np
from numerical_ladder_bank import nodes


def normalized_rows(b, c):
    scale = np.max(abs(b) * c.units, axis=1)
    return b / np.maximum(scale, 1e-125)[:, None]


def physical_pool(folder, c, first, kernel_floor=30.0):
    meta = json.loads((folder / "manifest.json").read_text())
    high = np.load(folder / "high.npy", mmap_mode="r")
    bs = np.load(folder / "b.npy", mmap_mode="r")
    logs = np.load(folder / "logs.npy", mmap_mode="r")
    sites = list(nodes(meta["count"], meta["q"], meta.get("density", 0)))
    assert len(sites) == len(high)
    w = np.array([float(x[1]) for x in sites])
    v = np.array([float(x[0]) for x in sites])
    t = np.log(np.maximum(v - 1, 1e-16))
    ds = np.diff(t)
    out = []
    for n in range(max(first, 2), high.shape[1]):
        b = bs[:, n, :][:, c.where].copy()
        mag = np.max(abs(b), axis=1)
        phys = np.log(np.maximum(mag, 1e-125)) + logs[:, n] - np.log(w * (4 * n + 1))
        good = phys > np.log(kernel_floor)
        h = normalized_rows(b, c)
        if np.any(good):
            out.append(h[good])
        ok = np.where(good[:-2] & good[1:-1] & good[2:] & (ds[1:] > 0) & (ds[:-1] > 0))[
            0
        ]
        if len(ok):
            diff = (h[ok + 2] - h[ok]) / 3
            ratio = ds[ok] / (ds[ok] + ds[ok + 1])
            out.extend(
                [
                    h[ok + 1] - ratio[:, None] * diff,
                    h[ok + 1] + (1 - ratio[:, None]) * diff,
                ]
            )
    return np.vstack(out)


def spin_pool(folder, c, minimum_spin=4):
    meta = json.loads((folder / "batch-0.json").read_text())
    files = sorted(folder.glob("*.npz"))
    assert len(files) == meta["nodes"]
    out = []
    for file in files:
        with np.load(file) as z:
            use = z["ell"] >= minimum_spin
            if use.any():
                out.append(normalized_rows(z["b"][use][:, c.where], c))
    return np.vstack(out)


def predictor(m, b, q, cones):
    import clarabel
    import scipy.sparse as sp

    cc = [
        (
            clarabel.SecondOrderConeT(k["SecondOrderConeT"])
            if "SecondOrderConeT" in k
            else clarabel.NonnegativeConeT(k["NonnegativeConeT"])
        )
        for k in cones
    ]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 160
    settings.max_threads = 4
    settings.tol_gap_abs = 3e-8
    settings.tol_gap_rel = 3e-8
    settings.tol_feas = 3e-9
    res = clarabel.DefaultSolver(
        sp.csc_matrix((len(q), len(q))), q, m, b, cc, settings
    ).solve()
    if (
        not np.isfinite(res.obj_val)
        or not np.all(np.isfinite(res.x))
        or max(res.r_prim, res.r_dual) > 5e-5
    ):
        return None
    return dict(
        status=str(res.status),
        objective=res.obj_val,
        x=res.x,
        primal_residual=res.r_prim,
        dual_residual=res.r_dual,
    )

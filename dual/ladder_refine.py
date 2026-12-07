"""Refine a positive point quadrature until its full disk payoff is recovered."""

import argparse
import json
from decimal import Decimal, localcontext
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from ladder_quadrature import Coordinates, Integral, legacy
from ladder_cones import model, run_sdpx, payoff


def include_strip(c, m, b, q, cones, mid, rad):
    # Additional columns are |c_i|/unit_i. Each interval covers a whole threshold strip.
    nf = len(c.free)
    d = len(c.keys)
    old = m.shape[1]
    null = old - nf
    x = c.G / c.units[:, None]
    y = np.zeros(d)
    y[0] = c.side / c.units[0]
    ex = sp.csr_matrix((len(mid) + 2 * d, null))
    left = sp.vstack([sp.csr_matrix(x), sp.csr_matrix(-x), sp.csr_matrix(-mid @ c.G)])
    right = sp.vstack([-sp.eye(d), -sp.eye(d), sp.csr_matrix(rad * c.units)])
    new = sp.hstack([left, ex, right])
    base = sp.hstack([m, sp.csr_matrix((len(b), d))])
    ret = sp.vstack([base, new], format="csc")
    ret.eliminate_zeros()
    ret.sort_indices()
    cones[-1]["NonnegativeConeT"] += len(mid) + 2 * d
    return (
        ret,
        np.r_[b, -y, y, c.side * mid[:, 0] - 2e-8],
        np.r_[q, c.fee * c.units],
        cones,
    )


def center_program(m, b, q, origin, nfree):
    """Translate the incumbent to zero and scale its free kernel coordinates."""
    peak = abs(m[:, :nfree]).max(axis=0).toarray().ravel()
    scale = np.ones(m.shape[1])
    scale[:nfree] = 1 / np.maximum(1.0, peak / 3)
    scaled = (m @ sp.diags(scale)).tocsc()
    scaled.sum_duplicates()
    scaled.eliminate_zeros()
    scaled.sort_indices()
    return scaled, b - m @ origin, q * scale, scale


def restore_program(pt, origin, scale, objective_offset):
    with localcontext() as ctx:
        ctx.prec = 70
        pt["x"] = [
            str(Decimal(str(a)) + Decimal(str(h)) * Decimal(str(d)))
            for a, h, d in zip(origin, scale, pt["x"], strict=True)
        ]
        pt["objective"] = str(
            Decimal(str(pt["objective"])) + Decimal(str(objective_offset))
        )
    return pt


def solve(a):
    p = a.folder / "packed"
    meta = json.loads((p / "manifest.json").read_text())
    c = Coordinates(a.degree, a.side, meta)
    dense = Integral(p, c, spin_order=True, slope_radius=a.slope_radius)
    tail = Integral(a.outer / "packed", c, first_spin=meta["spin"] + 2, spin_order=True)
    A = np.vstack([dense.a, tail.a])
    B = np.vstack([dense.b, tail.b])
    spin = np.r_[dense.row_groups, tail.row_groups]
    ext, mid, rad = legacy(a.legacy, c)
    g = np.vstack([dense.guard, tail.guard, ext])
    del dense, tail, ext
    if a.sign_bank:
        from ladder_signs import physical_pool, spin_pool

        pools = [
            physical_pool(p, c, 2, a.sign_floor),
            physical_pool(a.outer / "packed", c, meta["spin"] // 2 + 1, a.sign_floor),
            spin_pool(a.sign_bank, c, a.sign_min_spin),
        ]
        # The 2e-7 reserve in model() becomes 2e-5 on these normalized rows.
        g = np.vstack([g] + [pool * 0.01 for pool in pools])
        del pools
    prev = json.loads(a.warm.read_text())["coefficients"]
    cp = np.array([float(prev[i]) if i < len(prev) else 0 for i in c.ids])
    first = np.r_[0, 1 + np.where(np.diff(spin))[0]]
    last = np.r_[first[1:], len(A)]
    lo = np.concatenate([np.arange(x, y, 12) for x, y in zip(first, last)])
    active = np.zeros(len(A), bool)
    scores = g @ cp
    chosen = set(range(0, len(g), max(1, len(g) // 350)))
    # Retain nearly active constraints throughout the sampled energy range.
    for segment in np.array_split(np.arange(len(g)), 256):
        local = np.argsort(scores[segment])[:3]
        chosen.update(segment[local].tolist())
    a.out.mkdir(exist_ok=False)
    accurate = not a.predict
    for it in range(1, 85):
        vals = payoff(A @ cp, B @ cp)
        ga = np.add.reduceat(A, lo, axis=0)
        gb = np.add.reduceat(B, lo, axis=0)
        summed = np.add.reduceat(vals, lo)
        avg = payoff(ga @ cp, gb @ cp)
        loss = np.maximum(0, summed - avg)
        hi = np.r_[lo[1:], len(A)]
        if np.sum(loss) > 1e-5:
            order = np.argsort(-loss)
            n = np.searchsorted(np.cumsum(loss[order]), 0.995 * sum(loss)) + 1
            cuts = order[: min(n, 750)]
            new = [(lo[i] + hi[i]) // 2 for i in cuts if hi[i] - lo[i] > 1]
            if new:
                lo = np.sort(np.r_[lo, new].astype(int))
                ga = np.add.reduceat(A, lo, axis=0)
                gb = np.add.reduceat(B, lo, axis=0)
                hi = np.r_[lo[1:], len(A)]
        avg = payoff(ga @ cp, gb @ cp)
        fresh = np.where((avg > 1e-11) & (~np.logical_or.reduceat(active, lo)))[0]
        for i in fresh[np.argsort(-avg[fresh])[:900]]:
            active[lo[i] : hi[i]] = True
        ids = np.flatnonzero(
            np.any(ga != 0, axis=1) | np.logical_or.reduceat(active, lo)
        )
        bad = np.where(scores < 2e-7 - 1e-9)[0]
        new = [i for i in bad[np.argsort(scores[bad])] if i not in chosen]
        if new:
            chosen.update(new[:250])
            chosen.update(new[:: max(1, len(new) // 140)][:140])
        gs = np.array(sorted(chosen))
        args = model(
            c, ga, gb, ids, g[gs], [], [np.zeros(len(cp))], box_factor=a.box_factor
        )
        m, b, q, cones = include_strip(c, *args, mid, rad)
        q[-len(c.keys) :] += a.l1
        print(
            "assemble",
            it,
            len(lo),
            len(ids),
            len(gs),
            "previous gap",
            float(sum(loss)),
            flush=True,
        )
        origin = None
        if a.center:
            nf = len(c.free)
            origin = np.zeros(m.shape[1])
            origin[:nf] = cp[c.free] / c.units[c.free]
            origin[nf : nf + len(ids)] = payoff(ga[ids] @ cp, gb[ids] @ cp)
            origin[-len(cp) :] = abs(cp) / c.units
            offset = q @ origin
            m, b, q, scale = center_program(m, b, q, origin, nf)
        pt = None
        if not accurate:
            from ladder_signs import predictor

            pt = predictor(m, b, q, cones)
            if pt is None:
                accurate = True
        if accurate:
            pt = run_sdpx(a.out, m, b, q, cones, a.settings, it)
        if origin is not None:
            pt = restore_program(pt, origin, scale, offset)
        nf = len(c.free)
        x = np.asarray(pt["x"][:nf], dtype=float)
        cp = c.physical(x)
        scores = g @ cp
        sm = mid @ cp - rad @ abs(cp)
        v = payoff(A @ cp, B @ cp)
        exact = float(sum(v) + c.fee @ abs(cp))
        penalty = a.l1 * np.sum(abs(cp) / c.units)
        master_disk = float(pt["objective"]) - penalty
        miss = exact - master_disk
        row = dict(
            N=a.degree,
            side=a.side,
            coefficients=c.freeze(pt["x"][:nf]),
            point_cost=exact,
            centered=a.center,
            box_factor=a.box_factor,
            slope_radius=a.slope_radius,
            sign_floor=a.sign_floor,
            sign_min_spin=a.sign_min_spin,
            master=master_disk,
            l1=a.l1,
            l1_charge=penalty,
            accurate=accurate,
            min_guard=float(min(scores)),
            min_strip=float(min(sm)),
            iterations=it,
            solver={
                k: pt[k]
                for k in ["status", "objective", "primal_residual", "dual_residual"]
            },
        )
        (a.out / "progress.json").write_text(json.dumps(row, indent=2))
        print("frozen", it, exact, miss, min(scores), min(sm), flush=True)
        if not accurate and (
            (min(scores) > -1e-7 and min(sm) > -1e-7 and abs(miss) < 2e-3) or it >= 22
        ):
            accurate = True
            continue
        if (
            row["accurate"]
            and min(scores) > 2e-7 - 3e-9
            and min(sm) > 2e-8 - 3e-9
            and abs(miss) < 5e-5
        ):
            (a.out / "result.json").write_text(json.dumps(row, indent=2))
            return
    raise RuntimeError("refinement remains open")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "outer", "legacy", "out", "settings", "warm"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--side", type=int, choices=(-1, 1), required=True)
    p.add_argument("--box-factor", type=float, default=1.0)
    p.add_argument("--sign-bank", type=Path)
    p.add_argument("--l1", type=float, default=0.0)
    p.add_argument("--predict", action="store_true")
    p.add_argument("--center", action="store_true")
    p.add_argument("--slope-radius", type=float, default=0.0)
    p.add_argument("--sign-floor", type=float, default=30.0)
    p.add_argument("--sign-min-spin", type=int, default=4)
    solve(p.parse_args())

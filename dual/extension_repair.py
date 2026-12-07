"""Separate total-spectrum constraints in the full polynomial locality space."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from ladder_quadrature import Coordinates, legacy
from nested_smearing import columns
from extension_sign_cache import spin_rows
from ladder_cones import payoff


def load_coeff(path, ids):
    raw = json.loads(path.read_text())["coefficients"]
    return np.asarray([float(raw[i]) if i < len(raw) else 0.0 for i in ids])


def solve(a):
    meta = json.loads((a.legacy / "contiguous/manifest.json").read_text())
    sign = -1 if a.side == "lower" else 1
    co = Coordinates(a.degree, sign, meta)
    witness, opposite = (a.lower, a.upper) if sign < 0 else (a.upper, a.lower)
    base = load_coeff(witness, co.ids)
    other = load_coeff(opposite, co.ids)
    variables = [
        j
        for j, i in enumerate(co.free)
        if a.mode == "all" or co.keys[i][0].endswith("Lambda")
    ]
    T = co.G[:, variables]
    # The L1 price is set in coefficient units. Varying it generates multiple
    # feasible directions, whose nonlinear disk cost is compared by SDPX.
    prices = np.array(
        [1.0 / (1 + co.keys[co.free[j]][-1]) ** a.y_weight for j in variables]
    )
    physical, mid, rad = legacy(a.legacy, co)
    blocks = []
    offsets = []

    def rows(raw, target):
        if not len(raw):
            return
        B = raw @ base - target
        M = raw @ T
        scale = np.maximum.reduce(
            [np.abs(B), 1e-5 * np.max(abs(M), axis=1), np.full(len(B), 1e-100)]
        )
        blocks.append(M / scale[:, None])
        offsets.append(B / scale)

    # The original homogeneous signs and the exact concave threshold strip
    # are checked after every LP solve, including all inherited rows.
    rows(physical, 0.0)
    del physical
    if a.cost_grid:
        if a.mode != "local":
            raise ValueError("the pointwise linear disk sublevel requires fixed W")
        pack = a.cost_grid / "packed"
        info = json.loads((pack / "manifest.json").read_text())
        pos = {k: j for j, k in enumerate(info["indices"])}
        ix = [pos[k] for k in co.ids]
        av, bv, hi, logs = [
            np.load(pack / (s + ".npy"), mmap_mode="r")
            for s in ("a", "b", "high", "logs")
        ]
        count = bv.shape[0] * bv.shape[1]
        for j in range(0, len(bv), 32):
            sl = slice(j, j + 32)
            raw = np.asarray(bv[sl])[:, :, ix]
            a0 = np.zeros(raw.shape[:2])
            a0[:, : av.shape[1]] = np.asarray(av[sl])[:, :, ix] @ base
            high = np.asarray(hi[sl])
            if high.any():
                rows(
                    raw[high],
                    1000 * abs(a0[high]) * np.exp(-np.minimum(logs[sl][high], 745.0)),
                )
            reg = ~high
            if reg.any():
                rr = raw[reg]
                aa = a0[reg]
                f = payoff(aa, rr @ base)
                h = (1 + a.cost_budget) * f + a.cost_budget / count
                # At fixed A, the disk-cost sublevel F(A,B)<=h is exactly
                # B >= (A^2-h^2)/(2h). The sum of allowed costs is explicit.
                rows(rr, (aa * aa / h - h) / 2)
    for p in a.signs + a.tail:
        info = json.loads((p / "batch-0.json").read_text())
        allowed = [
            i
            for i, (f, k, *_) in enumerate(columns(info["level"]))
            if f != "cap_W" and not (f == "panel_W" and k >= 3)
        ]
        pos = {v: i for i, v in enumerate(allowed)}
        ix = [pos[k] for k in co.ids]
        for b in spin_rows(p):
            b = b[:, ix]
            target = (
                a.margin * np.abs(b @ other)
                if p in a.tail
                else 0.00003 * np.maximum(b @ base, 0)
            )
            rows(b, target)
    M = np.vstack(blocks)
    B = np.concatenate(offsets)
    del blocks, offsets
    x = np.zeros(T.shape[1])
    chosen = set()
    facets = []
    rhs = []
    stripkeys = set()
    for it in range(100):
        y = base + T @ x
        slack = M @ x + B
        sy = mid @ y - rad @ abs(y)
        scale = np.maximum.reduce(
            [abs(mid @ base), rad @ abs(base), np.full(len(mid), 1e-100)]
        )
        normalized = sy / scale
        if slack.min() >= -2e-8 and normalized.min() >= -2e-8:
            coeff = co.freeze(y[co.free] / co.units[co.free])
            a.out.mkdir()
            rec = dict(
                N=a.degree,
                side=sign,
                proposal=True,
                origin="full-space tail feasibility LP",
                coefficients=coeff,
                iterations=it,
                margin=a.margin,
                y_weight=a.y_weight,
                mode=a.mode,
                cost_grid=str(a.cost_grid) if a.cost_grid else None,
                cost_budget=a.cost_budget,
                lp_minimum=float(min(slack)),
                strip_minimum=float(min(normalized)),
                affine_dimension=len(x),
                active_rows=len(chosen),
                threshold_planes=len(facets),
                maximum_coefficient_change=float(np.max(abs(T @ x))),
            )
            (a.out / "result.json").write_text(json.dumps(rec, indent=2))
            print(
                it,
                "feasible",
                slack.min(),
                normalized.min(),
                rec["maximum_coefficient_change"],
                flush=True,
            )
            return
        bad = np.flatnonzero(slack < -2e-8)
        for j in bad[np.argsort(slack[bad])[: min(140, len(bad))]]:
            chosen.add(int(j))
        for j in np.argsort(normalized)[:32]:
            if normalized[j] >= -2e-8:
                break
            key = (int(j), np.packbits(y >= 0).tobytes())
            if key in stripkeys:
                continue
            stripkeys.add(key)
            row = mid[j] - rad[j] * np.sign(y)
            facets.append((row @ T) / scale[j])
            rhs.append((row @ base) / scale[j])
        ix = sorted(chosen)
        h = np.vstack([M[ix], *facets]) if facets else M[ix]
        g = np.r_[B[ix], rhs]
        res = linprog(
            np.r_[prices, prices],
            A_ub=np.column_stack((-h, h)),
            b_ub=g,
            bounds=(0, None),
            method="highs",
            options=dict(
                primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9
            ),
        )
        if not res.success:
            # Redundant, nearly tangent spectral rows can stall dual simplex.
            # The interior-point retry solves the same separation problem.
            res = linprog(
                np.r_[prices, prices],
                A_ub=np.column_stack((-h, h)),
                b_ub=g,
                bounds=(0, None),
                method="highs-ipm",
                options=dict(
                    presolve=False,
                    primal_feasibility_tolerance=1e-8,
                    dual_feasibility_tolerance=1e-8,
                ),
            )
            if not res.success:
                raise RuntimeError(res.message)
        x = res.x[: len(prices)] - res.x[len(prices) :]
        if it % 5 == 0:
            print(it, min(slack), min(normalized), len(g), res.fun, flush=True)
    raise RuntimeError("incomplete tail repair")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("legacy", "lower", "upper", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("signs", "tail"):
        p.add_argument("--" + k, type=Path, nargs="+", required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--side", choices=("lower", "upper"), default="lower")
    p.add_argument("--cost-grid", type=Path)
    p.add_argument("--cost-budget", type=float, default=0.003)
    p.add_argument("--margin", type=float, default=0.04)
    p.add_argument("--y-weight", type=float, default=1.0)
    p.add_argument("--mode", choices=("local", "all"), default="local")
    solve(p.parse_args())

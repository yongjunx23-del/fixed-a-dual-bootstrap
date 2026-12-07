"""Polish a nested convex hull of normalized SDPX witnesses on the denser grid."""

import argparse
import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ladder_cones import payoff, run_sdpx
from ladder_quadrature import disk_planes, split_point_weights
from numerical_ladder_bank import nodes
from nested_smearing import columns
from split_solve import uv_allowance


def select_guards(rows, reserve, reference=None, physical_margin=None):
    scale = np.max(abs(rows), axis=1)
    relative = reserve if physical_margin is None else physical_margin
    target = relative * (scale if reference is None else abs(rows[:, reference]))
    keep = (scale > 0) & (np.min(rows, axis=1) < target)
    if reference is None and physical_margin is None:
        return rows[keep] / scale[keep, None]
    # On the simplex this represents row @ w >= target. A fixed reference
    # keeps that physical inequality unchanged when new directions are added.
    return (rows[keep] - target[keep, None]) / scale[keep, None] + reserve


def project_kernel_columns(table, co, block=96):
    # Read each contiguous group of energies once from the shared kernel file.
    # The result has one column per candidate and fits in memory.
    output = np.empty((*table.shape[:2], co.shape[1]))
    for i in range(0, len(table), block):
        part = np.asarray(table[i : i + block])
        compact = part.reshape(-1, part.shape[-1]) @ co
        output[i : i + block] = compact.reshape(*part.shape[:2], co.shape[1])
    return output


def projected_banks(
    inner,
    outer,
    spin_banks,
    C,
    reserve,
    slope_radius,
    max_spin=None,
    reference=None,
    tail_banks=(),
    tail_margin=None,
):
    regular_a, regular_b, groups, cuts = [], [], [], []
    charge = np.zeros(C.shape[1])
    first = 0
    bank_indices = None
    if max_spin is not None and (max_spin < 0 or max_spin % 2):
        raise ValueError("expected an even nonnegative spin cutoff")
    for root in (inner, outer):
        if max_spin is not None and 2 * first > max_spin:
            break
        pack = root / "packed"
        load = lambda name: np.load(pack / (name + ".npy"), mmap_mode="r")
        meta = json.loads((pack / "manifest.json").read_text())
        indices = meta["indices"]
        if bank_indices is not None and bank_indices != indices:
            raise ValueError("mixed banks have incompatible column layouts")
        bank_indices = indices
        co = C[indices]
        logs, large = load("logs"), load("high")
        stop = None if max_spin is None else max_spin // 2 + 1
        if any(pack.glob("portfolio*/manifest.json")):
            from extension_projection import read_projection

            av = read_projection(pack, co, "a", project_kernel_columns)
            bv = read_projection(pack, co, "b", project_kernel_columns, stop)
        else:
            av = project_kernel_columns(load("a"), co)
            bv = project_kernel_columns(load("b")[:, :stop], co)
        vs = load("vs")
        split = slope_radius and first == 0
        if split:
            weights = np.array(
                [
                    float(w)
                    for _, w in nodes(meta["count"], meta["q"], meta.get("density", 0))
                ]
            )
            assert len(weights) == len(vs)
            beta = np.sqrt((vs - 1) / (vs + 0.5))
        for n in range(first, bv.shape[1]):
            aa = av[:, n] if n < av.shape[1] else np.zeros((len(vs), C.shape[1]))
            bb = bv[:, n]
            high = large[:, n]
            if np.any(high):
                if np.any(aa[high]):
                    ratio = 1000 * np.exp(-np.minimum(logs[high, n], 745))
                    for sign in (-1, 1):
                        cuts.append(
                            select_guards(
                                bb[high] + sign * ratio[:, None] * aa[high],
                                reserve,
                                reference,
                            )
                        )
                    # For B >= 1000 |A|, sqrt(A²+B²)-B <= |A|/2000.
                    charge += np.sum(abs(aa[high]), axis=0) / 2000
                else:
                    cuts.append(select_guards(bb[high], reserve, reference))
            kept = ~high
            if np.any(kept):
                energy_band = np.searchsorted([1.05, 1.3, 3.0, 6.0, 15.0], vs[kept])
                if split and n >= 2:
                    ra, rb = split_point_weights(
                        aa, bb, kept, beta, weights, slope_radius
                    )
                    doubled = np.r_[False, kept[:-2] & kept[1:-1] & kept[2:], False]
                    energy_band = np.repeat(energy_band, 1 + doubled[kept].astype(int))
                else:
                    ra, rb = aa[kept], bb[kept]
                regular_a.append(ra)
                regular_b.append(rb)
                spin_band = np.searchsorted([0, 2, 4, 8, 16], n)
                groups.append(energy_band + 6 * spin_band)
        first = bv.shape[1]

    if max_spin is not None and 2 * (first - 1) < max_spin:
        raise ValueError("kernel tables end before the requested spin")
    for spin_bank in spin_banks:
        rho = tail_margin if spin_bank in tail_banks else None
        complete = False
        for manifest in sorted(
            spin_bank.glob("candidate-*/manifest.json"), reverse=True
        ):
            from extension_projection import signature

            keys = [signature(z) for z in co.T]
            info = json.loads(manifest.read_text())
            cols = {k: i for i, k in enumerate(info["signatures"])}
            if info["spin_min"] == 40 and all(k in cols for k in keys):
                mat = np.load(manifest.parent / "b.npy", mmap_mode="r")
                js = [cols[k] for k in keys]
                for j in range(0, len(mat), 4096):
                    cuts.append(
                        select_guards(mat[j : j + 4096, js], reserve, reference, rho)
                    )
                complete = True
                break
        if complete:
            continue
        if (spin_bank / "packed-rows/manifest.json").is_file():
            from extension_sign_cache import spin_rows

            for rows in spin_rows(spin_bank):
                if len(rows):
                    cuts.append(select_guards(rows @ co, reserve, reference, rho))
            continue
        spin_meta = json.loads((spin_bank / "batch-0.json").read_text())
        files = sorted(spin_bank.glob("*.npz"))
        assert len(files) == spin_meta["nodes"]
        for path in files:
            with np.load(path) as z:
                large_spin = z["ell"] >= 40
                if np.any(large_spin):
                    cuts.append(
                        select_guards(z["b"][large_spin] @ co, reserve, reference, rho)
                    )
    gs = np.concatenate(groups)
    order = np.argsort(gs, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(gs[order]))]
    return (
        np.vstack(regular_a)[order],
        np.vstack(regular_b)[order],
        starts,
        np.vstack(cuts),
        charge,
    )


def linear_model(planes, caps, fee, reserve):
    m = len(fee)
    groups = planes[0].shape[0]
    eye = np.eye(groups)
    # Eliminate the last weight using sum(w) = 1. All remaining inequalities
    # have the convention M @ x <= rhs used by SDPX and HiGHS.
    mats, bs = [], []

    def append(coeff, slack, bound):
        mats.append(np.c_[coeff[:, :-1] - coeff[:, -1, None], slack])
        bs.append(bound - coeff[:, -1])

    append(-np.eye(m), np.zeros((m, groups)), 0)
    if len(caps):
        append(-caps, np.zeros((len(caps), groups)), -reserve)
    append(np.zeros((groups, m)), -eye, 0)
    for h in planes:
        scale = np.maximum(1.0, np.max(abs(h), axis=1))
        append(h / scale[:, None], -eye / scale[:, None], 0)
    return (
        np.vstack(mats),
        np.concatenate(bs),
        np.r_[fee[:-1] - fee[-1], np.ones(groups)],
    )


def write_coefficients(data, weights, level):
    with localcontext() as ctx:
        ctx.prec = 86
        w = [max(Decimal(0), Decimal(str(x))) for x in weights]
        w = [x / sum(w) for x in w]
        out = [
            sum(t * Decimal(row[i]) for t, row in zip(w, data) if i < len(row))
            for i in range(len(columns(level)))
        ]
        return list(map(str, out)), list(map(str, w))


def solve(args):
    inputs = []
    families = ["margin", "dense", "wide", "envelope"]
    if args.include_snapshots:
        families.extend(["snapshotmargin", "snapshotdense"])
    families.extend(args.extra_family)
    for n in range(3, args.degree + 1):
        for tag in families:
            name = Path(f"{tag}-{n}-{args.side}/result.json")
            if name.is_file():
                inputs.append(name)
    if args.inputs_file:
        inputs = [
            Path(z) for z in args.inputs_file.read_text().splitlines() if z.strip()
        ]
        if len(set(inputs)) != len(inputs):
            raise ValueError("duplicate witness in frozen comparison list")
    assert len(inputs) >= 2 and any(
        json.loads(p.read_text())["N"] == args.degree for p in inputs
    )
    side = 1 if args.side == "upper" else -1
    nbank = json.loads((args.inner / "packed/manifest.json").read_text())["level"]
    vectors = []
    labels = []
    for path in inputs:
        data = json.loads(path.read_text())
        assert data["N"] <= args.degree
        assert data["side"] == side
        if data.get("proposal"):
            assert args.inputs_file and args.legacy and args.spin_bank
        else:
            assert data["solver"]["status"] in ("Solved", "AlmostSolved")
        c = data["coefficients"]
        if c in vectors:
            continue
        vectors.append(c)
        labels.append(str(path))
        if args.with_rays and path.parent.name.startswith("margin-"):
            opposite = "lower" if side > 0 else "upper"
            other_path = (
                Path(path.parent.name.rsplit("-", 1)[0] + "-" + opposite)
                / "result.json"
            )
            if other_path.is_file():
                other = json.loads(other_path.read_text())
                assert other["side"] == -side and other["solver"]["status"] in (
                    "Solved",
                    "AlmostSolved",
                )
                with localcontext() as ctx:
                    ctx.prec = 86
                    vectors.append(
                        [
                            str(2 * Decimal(x) + Decimal(y))
                            for x, y in zip(c, other["coefficients"], strict=True)
                        ]
                    )
                labels.append(f"2*{path} + {other_path}")
    C = np.zeros((len(columns(nbank)), len(vectors)))
    for j, c in enumerate(vectors):
        C[: len(c), j] = np.asarray(c, dtype=float)
    reference = None
    if args.reference:
        reference = vectors.index(
            json.loads(args.reference.read_text())["coefficients"]
        )
    A, B, starts, pool, high_fee = projected_banks(
        args.inner,
        args.outer,
        args.spin_bank,
        C,
        args.reserve,
        args.slope_radius,
        args.max_spin,
        reference,
        args.tail_bank,
        args.tail_margin,
    )
    legacy_caps = None
    if args.legacy:
        from ladder_quadrature import Coordinates, legacy

        meta = json.loads((args.inner / "packed/manifest.json").read_text())
        coord = Coordinates(args.degree, side, meta)
        coeff = C[coord.ids, :]
        # Convexity of |c| makes this strip lower envelope sufficient for every
        # nonnegative combination of the candidates, including infeasible trials.
        cache = args.legacy / f"preproject-{args.degree}-{args.side}"
        inherited = None
        if (cache / "manifest.json").is_file():
            from extension_projection import signature

            cached = json.loads((cache / "manifest.json").read_text())["signatures"]
            keys = [signature(col) for col in coeff.T]
            if all(k in cached for k in keys):
                inherited = np.load(cache / "margins.npy")[
                    :, [cached.index(k) for k in keys]
                ]
        if inherited is None:
            physical, mid, rad = legacy(args.legacy, coord)
            inherited = np.vstack((physical @ coeff, mid @ coeff - rad @ abs(coeff)))
            del physical, mid, rad
        scales = np.max(abs(inherited), axis=1)
        keep = scales > 0
        inherited = inherited[keep] / scales[keep, None]
        legacy_caps = inherited
        at_risk = inherited.min(axis=1) < 0
        if np.any(at_risk):
            pool = np.vstack((pool, inherited[at_risk] + args.reserve))
    individual_fee = (
        abs(C).T @ np.array(list(map(float, uv_allowance(columns(nbank))))) + high_fee
    )
    args.out.mkdir(exist_ok=False)
    m = len(vectors)
    active, planes = set(), []
    w = np.zeros(m)
    w[0] = 1
    precise = False
    for step in range(1, 161):
        _, slope = disk_planes(A, B, starts, w)
        planes.append(slope)
        scores = pool @ w
        worst = np.argsort(scores)
        active.update(worst[scores[worst] < args.reserve + 1e-8][:60])
        G, rhs, q = linear_model(
            planes, pool[sorted(active)], individual_fee, args.reserve
        )
        if step >= 12:
            precise = True
        if precise:
            result = run_sdpx(
                args.out,
                sparse.csc_matrix(G),
                rhs,
                q,
                [{"NonnegativeConeT": len(rhs)}],
                args.settings,
                step,
            )
            x = np.asarray(result["x"], dtype=float)
            opt = float(result["objective"]) + individual_fee[-1]
        else:
            fit = linprog(q, A_ub=G, b_ub=rhs, bounds=(None, None), method="highs")
            if not fit.success:
                raise RuntimeError(fit.message)
            x = fit.x
            opt = fit.fun + individual_fee[-1]
        w = np.r_[x[: m - 1], 1 - np.sum(x[: m - 1])]
        w = np.maximum(w, 0)
        w /= sum(w)
        value = sum(payoff(A @ w, B @ w)) + individual_fee @ w
        minimum = min(pool @ w, default=1.0)
        print(step, precise, value, value - opt, minimum, len(active), flush=True)
        if abs(value - opt) > args.disk_gap or minimum < args.reserve - 1e-8:
            continue
        if not precise:
            precise = True
            continue
        coeff, weights = write_coefficients(vectors, w, args.degree)
        rec = dict(
            N=args.degree,
            side=side,
            coefficients=coeff,
            inputs=labels,
            fit_spin_cutoff=args.max_spin,
            min_inherited_scaled=(
                None if legacy_caps is None else float(min(legacy_caps @ w))
            ),
            slope_radius=args.slope_radius,
            weights=weights,
            point_cost=value,
            requested_disk_gap=args.disk_gap,
            observed_disk_gap=abs(value - opt),
            master=opt,
            fee_constant_offset=individual_fee[-1],
            reserve=args.reserve,
            reserve_reference=str(args.reference) if args.reference else None,
            tail_margin=args.tail_margin,
            tail_banks=list(map(str, args.tail_bank)),
            min_guard=minimum,
            iterations=step,
            large_real_allowance=float(high_fee @ w),
            solver={
                k: result[k]
                for k in ("status", "objective", "primal_residual", "dual_residual")
            },
        )
        (args.out / "result.json").write_text(json.dumps(rec, indent=2))
        return
    raise RuntimeError("nested hull minimization remains open")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("inner", "outer", "out", "settings"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--spin-bank", type=Path, nargs="+", required=True)
    p.add_argument("--extra-family", nargs="*", default=[])
    p.add_argument("--include-snapshots", action="store_true")
    p.add_argument("--with-rays", action="store_true")
    p.add_argument("--disk-gap", type=float, default=5e-5)
    p.add_argument("--inputs-file", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--tail-bank", nargs="+", type=Path, default=[])
    p.add_argument("--tail-margin", type=float)
    p.add_argument("--legacy", type=Path)
    p.add_argument("--max-spin", type=int)
    p.add_argument("--slope-radius", type=float, default=0.0)
    p.add_argument("--side", choices=("lower", "upper"), required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--reserve", type=float, default=3e-5)
    solve(p.parse_args())

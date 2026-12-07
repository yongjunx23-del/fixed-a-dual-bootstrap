"""Nested, normalized coefficient search with a pointwise disk objective and total-spectrum guards."""

import argparse
import json
import time
from pathlib import Path

import clarabel
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize_scalar


from ladder_cones import payoff, run_sdpx
from ladder_mixture import linear_model, write_coefficients
from ladder_quadrature import Coordinates, legacy
from nested_smearing import columns


class Chart:
    """Affine coordinates around a prolonged witness. Eliminate its two exact equalities."""

    def __init__(self, degree, side, meta, warm, extent, mode):
        self.coord = Coordinates(degree, side, meta)
        c = self.coord
        row = json.loads(warm.read_text())
        assert row["side"] == side and row["N"] <= degree
        v = row["coefficients"]
        self.base = np.array([float(v[i]) if i < len(v) else 0.0 for i in c.ids])
        self.free = np.asarray(c.free)
        if mode == "shell":
            old = len(columns(degree - 1))
            self.free = np.array(
                [
                    i
                    for i in self.free
                    if c.ids[i] >= old or c.keys[i][0] == "global_Lambda"
                ]
            )
        self.scale = extent * np.array(
            [
                {
                    "full_W": 1.0,
                    "panel_W": 0.6,
                    "global_Lambda": 2500.0,
                    "cell_Lambda": 35000.0,
                }[c.keys[i][0]]
                for i in self.free
            ]
        )
        self.mass = c.mass[self.free]
        self.edge = np.array([float(c.edge[i]) for i in self.free])
        self.d = len(self.free)
        self.full = len(c.keys)
        self.eye = np.eye(self.full)
        self.map = self.image(self.eye)
        self.fee = c.fee

    def image(self, raw):
        c = self.coord
        out = np.empty((len(raw), self.d + 1))
        out[:, 0] = raw @ self.base
        out[:, 1:] = (
            raw[:, self.free]
            - raw[:, 0, None] * self.mass
            - raw[:, c.null, None] * self.edge
        ) * self.scale
        return out

    def vec(self, x):
        return self.base + self.map[:, 1:] @ x

    def freeze(self, x):
        vals = self.vec(x)
        return self.coord.freeze(
            vals[self.coord.free] / self.coord.units[self.coord.free]
        )


class Oracle:
    def __init__(self, args, chart):
        self.c = chart
        self.parts = []
        self.groups = []
        self.guards = []
        self.sizes = []
        c = chart.coord
        first = 0
        for directory in dict.fromkeys((args.inner, args.outer)):
            packed = directory / "packed"
            meta = json.loads((packed / "manifest.json").read_text())
            pos = {i: j for j, i in enumerate(meta["indices"])}
            where = [pos[i] for i in c.ids]
            # Sequential reads avoid repeated network faults in spin-major access.
            A = np.load(packed / "a.npy")[:, :, where].transpose(1, 0, 2).copy()
            B = np.load(packed / "b.npy")[:, :, where].transpose(1, 0, 2).copy()
            high = np.load(packed / "high.npy").T
            logs = np.load(packed / "logs.npy").T
            v = np.load(packed / "vs.npy")
            band = np.searchsorted(
                [1.03, 1.1, 1.4, 2.3, 3.4, 4.6, 5.6, 7.0, 11.0, 25.0], v
            )
            for n in range(first, len(B)):
                a = A[n] if n < len(A) else None
                real = a is not None and np.any(a)
                mask = high[n]
                if np.any(mask):
                    if real:
                        ar = a[mask]
                        small = (
                            1000
                            * np.exp(-np.minimum(745.0, logs[n, mask]))[:, None]
                            * ar
                        )
                        for sign in (-1, 1):
                            self.guard(B[n, mask] + sign * small, args.reserve)
                        good = np.any(ar != 0, axis=1)
                        if good.any():
                            self.parts.append((chart.image(ar[good] / 2000), None))
                            self.groups.append(-1)
                    else:
                        self.guard(B[n, mask], args.reserve)
                for group in np.unique(band[~mask]):
                    k = (band == group) & ~mask
                    b = chart.image(B[n, k])
                    aa = chart.image(a[k]) if real and np.any(a[k]) else None
                    self.parts.append((aa, b))
                    self.groups.append(
                        11 * np.searchsorted([0, 1, 2, 4, 8, 16], n) + group
                    )
            first = len(B)
            del A, B
        physical, mid, rad = legacy(args.legacy, c)
        self.guard(physical, 0.0)
        self.mid = mid
        self.rad = rad
        del physical
        if args.signs:
            files = sorted(args.signs.glob("*.npz"))
            m = json.loads((args.signs / "batch-0.json").read_text())
            assert len(files) == m["nodes"] and m["level"] == meta["level"]
            from extension_sign_cache import spin_rows

            for raw in spin_rows(args.signs):
                if len(raw):
                    self.guard(raw[:, where], args.reserve)
        _, self.groups = np.unique(self.groups, return_inverse=True)
        self.guards = np.vstack(self.guards)
        self.fee = chart.fee
        print(
            "model",
            chart.d,
            "directions",
            sum(len(a if a is not None else b) for a, b in self.parts),
            "quadrature rows",
            len(self.guards),
            "guards",
            len(mid),
            "threshold rows",
            flush=True,
        )

    def guard(self, raw, rho):
        # Keep a fraction of the incumbent's positive margin, bounded in the
        # same coefficient units at every node. Negative incumbent margins are repaired.
        scale = np.max(abs(raw) * self.c.coord.units, axis=1)
        keep = scale > 0
        if not keep.any():
            return
        base = self.c.image(raw[keep] / scale[keep, None])
        base[:, 0] -= np.minimum(np.maximum(base[:, 0], 0) * rho, 2e-6)
        s = np.maximum(np.max(abs(base[:, 1:]), axis=1), 1e-15)
        self.guards.append(base / s[:, None])

    def samples(self, x):
        w = np.r_[1.0, x]
        return [
            (a @ w if a is not None else None, b @ w if b is not None else None)
            for a, b in self.parts
        ]

    @staticmethod
    def disk(a, b):
        if a is None:
            return 2 * np.maximum(-b, 0)
        if b is None:
            return abs(a)
        return payoff(a, b)

    def value(self, samples, x):
        return sum(self.disk(a, b).sum() for a, b in samples) + self.fee @ abs(
            self.c.vec(x)
        )

    def planes(self, samples, x):
        rows = []
        for (a, b), (ka, kb) in zip(samples, self.parts):
            if a is None:
                neg = b < 0
                plane = (
                    -2 * np.sum(kb[neg], axis=0)
                    if neg.any()
                    else np.zeros(self.c.d + 1)
                )
            elif b is None:
                plane = np.sign(a) @ ka
            else:
                h = np.hypot(a, b)
                da = np.divide(a, h, out=np.zeros_like(h), where=h > 0)
                db = np.divide(-payoff(a, b), h, out=np.zeros_like(h), where=h > 0)
                plane = da @ ka + db @ kb
            rows.append(plane)
        fee = (np.sign(self.c.vec(x)) * self.fee) @ self.c.map
        return np.vstack([self.combine(rows), fee])

    def combine(self, rows):
        grouped = np.zeros((max(self.groups) + 1, len(rows[0])))
        np.add.at(grouped, self.groups, rows)
        return grouped

    def curvature(self, samples):
        """A PSD local metric for the smooth disk terms, used only to choose trial steps."""
        d = self.c.d
        H = np.zeros((d, d))
        for (a, b), (ka, kb) in zip(samples, self.parts):
            if a is None or b is None:
                continue
            h = np.hypot(a, b)
            take = np.flatnonzero((a != 0) & (h > 1e-16))
            if not len(take):
                continue
            stride = max(1, len(take) // 48)
            j = take[stride // 2 :: stride]
            v = (b[j] / h[j])[:, None] * ka[j, 1:] - (a[j] / h[j])[:, None] * kb[j, 1:]
            v *= np.sqrt(stride / h[j])[:, None]
            v /= np.maximum(1.0, np.max(abs(v), axis=1) / 100.0)[:, None]
            H += v.T @ v
        # Limit the condition number of the trust metric, preserving all free directions.
        ev, V = np.linalg.eigh(H)
        return (V * np.clip(ev, 0.0, 2e4)) @ V.T

    def strip(self, x):
        p = self.c.vec(x)
        return self.mid @ p - self.rad @ abs(p)

    def strip_planes(self, x, ids):
        return self.c.image(self.mid[ids] - self.rad[ids] * np.sign(self.c.vec(x)))

    def guard_values(self, x):
        return self.guards[:, 0] + self.guards[:, 1:] @ x

    def segment_step(self, x, y, gx, gy, sx, sy):
        if np.min(gx) < -1e-10 or np.min(self.strip(x)) < -1e-10:
            return 0.0
        bad = gy < 0
        cap = 1.0
        if bad.any():
            cap = max(
                0.0,
                min(
                    1.0, float(np.min(gx[bad] / np.maximum(gx[bad] - gy[bad], 1e-100)))
                ),
            )
            cap *= 0.99999
        if np.min(self.strip(x + cap * (y - x))) < 0:
            lo, hi = 0.0, cap
            for _ in range(30):
                t = (lo + hi) / 2
                if min(self.strip(x + t * (y - x))) < 0:
                    hi = t
                else:
                    lo = t
            cap = lo * 0.99999
        if cap <= 1e-13:
            return 0.0

        def val(t):
            sm = [
                (
                    None if a is None else a + t * (aa - a),
                    None if b is None else b + t * (bb - b),
                )
                for (a, b), (aa, bb) in zip(sx, sy)
            ]
            return self.value(sm, x + t * (y - x))

        z = minimize_scalar(
            val,
            bounds=(0, cap),
            method="bounded",
            options={"xatol": 1e-6, "maxiter": 20},
        )
        return min((0.0, cap, z.x), key=val)


def master(chart, planes, linear, center, radius, penalty, metric=None):
    d = chart.d
    ng = len(planes[0])
    mats = []
    right = []

    def rows(left, slack, b):
        mats.append(sparse.hstack((sparse.csr_matrix(left), slack), format="csr"))
        right.append(np.asarray(b))

    eye = sparse.eye(ng, format="csr")
    for p in planes:
        h = np.maximum(1.0, np.max(abs(p), axis=1))
        rows(p[:, 1:] / h[:, None], -sparse.diags(1 / h), -p[:, 0] / h)
    rows(np.zeros((ng, d)), -eye, np.zeros(ng))
    if len(linear):
        g = np.asarray(linear)
        h = np.maximum(np.max(abs(g), axis=1), 1e-25)
        rows(-g[:, 1:] / h[:, None], sparse.csr_matrix((len(g), ng)), g[:, 0] / h)
    rows(
        np.r_[np.eye(d), -np.eye(d)],
        sparse.csr_matrix((2 * d, ng)),
        np.r_[center + radius, radius - center],
    )
    G = sparse.vstack(mats, format="csc")
    D = penalty * np.eye(d)
    if metric is not None:
        D += metric
    q = np.r_[np.zeros(d), np.ones(ng)]
    P = sparse.block_diag(
        [sparse.csc_matrix(np.triu(D)), sparse.eye(ng, format="csc") * 1e-12],
        format="csc",
    )
    rhs = np.concatenate(right) - G[:, :d] @ center
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 8
    settings.max_iter = 140
    settings.tol_feas = 1e-9
    settings.tol_gap_abs = 1e-8
    settings.tol_gap_rel = 1e-8
    sol = clarabel.DefaultSolver(
        P, q, G, rhs, [clarabel.NonnegativeConeT(len(rhs))], settings
    ).solve()
    x = np.asarray(sol.x[:d])
    if (
        str(sol.status) not in ("Solved", "AlmostSolved", "MaxIterations")
        or not np.isfinite(x).all()
        or sol.r_prim > 1e-5
    ):
        lp = linprog(
            np.r_[np.zeros(d), np.ones(ng)],
            A_ub=G,
            b_ub=rhs,
            bounds=(None, None),
            method="highs-ipm",
        )
        if not lp.success:
            raise RuntimeError(f"coefficient subproblem: {sol.status}; {lp.message}")
        return center + lp.x[:d]
    return center + x


def score(oracle, x):
    samples = oracle.samples(x)
    return oracle.value(samples, x), samples, oracle.guard_values(x), oracle.strip(x)


def coordinate_steps(o, x, archive, count):
    """Optimize feasible single-coordinate steps before a coupled sweep."""
    m = o.c.map[:, 1:]
    signed = o.mid @ m
    envelope = o.rad @ abs(m)
    for it in range(count):
        value, sm, g, strip = score(o, x)
        grad = o.planes(sm, x).sum(axis=0)[1:]
        direction = -np.sign(grad)
        allowance = np.ones(len(x))

        def bounds(gap, move):
            return np.min(
                np.divide(
                    np.minimum(np.maximum(gap, 0)[:, None], -move),
                    -move,
                    out=np.ones_like(move),
                    where=(move < 0),
                ),
                axis=0,
            )

        # Chunking avoids a second copy of the full spectral matrix.
        for j in range(0, len(g), 4096):
            sl = slice(j, j + 4096)
            allowance = np.minimum(
                allowance, bounds(g[sl], o.guards[sl, 1:] * direction)
            )
        allowance = np.minimum(allowance, bounds(strip, signed * direction - envelope))
        merit = abs(grad) * allowance
        candidates = np.argsort(merit)[-6:][::-1]
        winner = value
        selected = None
        for k in candidates:
            if merit[k] < 1e-10:
                continue
            step = direction[k] * allowance[k] * 0.98
            sy = [
                (
                    None if a is None else a + step * ka[:, k + 1],
                    None if b is None else b + step * kb[:, k + 1],
                )
                for (a, b), (ka, kb) in zip(sm, o.parts)
            ]
            trial = x.copy()
            trial[k] += step

            def objective(t):
                vv = [
                    (
                        None if a is None else a + t * (aa - a),
                        None if b is None else b + t * (bb - b),
                    )
                    for (a, b), (aa, bb) in zip(sm, sy)
                ]
                return o.value(vv, x + t * (trial - x))

            pick = minimize_scalar(
                objective,
                bounds=(0, 1),
                method="bounded",
                options={"xatol": 1e-6, "maxiter": 19},
            )
            for t in (1.0, pick.x):
                v = objective(t)
                if v < winner - 1e-10:
                    selected = x + t * (trial - x)
                    winner = v
        if selected is None:
            break
        x = selected
        if np.min(o.guard_values(x)) < -1e-10 or np.min(o.strip(x)) < -1e-10:
            raise ArithmeticError("coordinate step outside spectral domain")
        archive.append((winner, x.copy()))
        print("coordinate", it + 1, winner, flush=True)
    return x


def search(args, O):
    c = O.c
    x = np.zeros(c.d)
    best, sx, gx, strip = score(O, x)
    print("incumbent", best, "sign", min(gx), "strip", min(strip), flush=True)
    archive = []
    if min(gx) >= -1e-11 and min(strip) >= -1e-11:
        archive.append((best, x.copy()))
        if args.coordinate_steps:
            x = coordinate_steps(O, x, archive, args.coordinate_steps)
            best, sx, gx, strip = score(O, x)
    planes = [O.planes(sx, x)]
    chosen = set(np.argsort(gx)[:60].tolist())
    for block in np.array_split(np.arange(len(gx)), 96):
        if len(block):
            chosen.update(block[np.argsort(gx[block])[:2]].tolist())
    stripcuts = list(O.strip_planes(x, np.argsort(strip)[:16]))
    radius = args.radius
    penalty = args.penalty
    args.recoveries = 0
    args.finished_steps = 0
    args.search_reason = "completed_sweeps" if args.steps else "coordinate_sweeps_only"
    for it in range(1, args.steps + 1):
        args.finished_steps = it
        linear = np.vstack(
            [O.guards[sorted(chosen)], *([np.vstack(stripcuts)] if stripcuts else [])]
        )
        if args.curvature and (it == 1 or it % 8 == 0):
            metric = args.curvature * O.curvature(sx)
        try:
            y = master(
                c,
                planes,
                linear,
                x,
                radius,
                penalty,
                metric if args.curvature else None,
            )
        except RuntimeError as exc:
            print("coefficient model recovery", it, str(exc), flush=True)
            if not archive:
                raise
            args.recoveries += 1
            if args.recoveries <= 3:
                radius *= 0.35
                planes = [O.planes(sx, x)]
                penalty *= 2
                continue
            x = coordinate_steps(O, x, archive, 6)
            args.search_reason = "feasible_coordinate_recovery"
            break
        f, sy, gy, ss = score(O, y)
        active = np.where(gy < 2e-10)[0]
        if len(active):
            worst = active[np.argsort(gy[active])]
            # Keep the worst per energy band as well as the absolute worst rows.
            chosen.update(worst[:42].tolist())
            crosses = active[(gy[active] < 0) & (gx[active] >= 0)]
            if len(crosses):
                fraction = gx[crosses] / np.maximum(1e-100, gx[crosses] - gy[crosses])
                chosen.update(crosses[np.argsort(fraction)[:25]].tolist())
            chosen.update(worst[:: max(1, len(worst) // 24)][:24].tolist())
        bad = np.argsort(ss)[:18]
        ids = bad[ss[bad] < 1e-9]
        if len(ids):
            stripcuts.extend(O.strip_planes(y, ids))
        planes.append(O.planes(sy, y))
        if not archive:
            if min(gy) > -1e-12 and min(ss) > -1e-12:
                x = y
                best = f
                sx = sy
                gx = gy
                archive.append((f, y.copy()))
        else:
            t = O.segment_step(x, y, gx, gy, sx, sy)
            if t > 0:
                trial = x + t * (y - x)
                v, st, gt, ts = score(O, trial)
                if v < best - 1e-10 and min(gt) > -1e-10 and min(ts) > -1e-10:
                    x, best, sx, gx = trial, v, st, gt
                    archive.append((best, x.copy()))
        if it % 4 == 0 or it == 1:
            print(
                it,
                "best",
                best,
                "trial",
                f,
                "min",
                min(gy),
                min(ss),
                "rows",
                len(chosen),
                "archive",
                len(archive),
                flush=True,
            )
            if archive:
                (args.out / "predictor.json").write_text(
                    json.dumps(
                        dict(
                            N=args.degree,
                            side=args.side,
                            coefficients=c.freeze(x),
                            point_cost=best,
                            iteration=it,
                        )
                    )
                )
        # Refresh old tangents periodically; retain those tightest at the incumbent.
        if len(planes) > 10:
            vals = np.stack([p @ np.r_[1.0, x] for p in planes])
            order = np.argsort(np.sum(vals.max(axis=0) - vals, axis=1))
            planes = [planes[k] for k in sorted(set(order[:6]) | {len(planes) - 1})]
        if it in (args.steps // 2, 3 * args.steps // 4):
            radius *= 0.55
            penalty *= 2
    if not archive:
        raise RuntimeError("no feasible search iterate")
    return archive


def finalize(args, O, archive):
    # Optimize a genuine conic combination of feasible iterates at 128 bits.
    take = np.unique(
        np.r_[
            np.linspace(0, len(archive) - 1, min(16, len(archive)), dtype=int),
            len(archive) - 1,
        ]
    )
    vectors = [archive[i][1] for i in take]
    X = np.array(vectors).T
    m = len(vectors)
    if m == 1:
        raise RuntimeError("no improved feasible trial for conic polish")
    C = np.vstack([np.ones(m), X])
    sub = [
        (a @ C if a is not None else None, b @ C if b is not None else None)
        for a, b in O.parts
    ]
    fee = np.array([O.fee @ abs(O.c.vec(v)) for v in vectors])

    def tangent(w):
        ps = []
        v = 0.0
        for a, b in sub:
            if a is None:
                bv = b @ w
                neg = bv < 0
                v += 2 * np.maximum(-bv, 0).sum()
                p = -2 * np.sum(b[neg], axis=0)
            elif b is None:
                av = a @ w
                v += abs(av).sum()
                p = np.sign(av) @ a
            else:
                av, bv = a @ w, b @ w
                h = np.hypot(av, bv)
                val = payoff(av, bv)
                v += val.sum()
                p = (
                    np.divide(av, h, out=np.zeros_like(h), where=h > 0) @ a
                    + np.divide(-val, h, out=np.zeros_like(h), where=h > 0) @ b
                )
            ps.append(p)
        return v + fee @ w, O.combine(ps)

    planes = []
    w = np.eye(m)[-1]
    for j in range(1, 35):
        _, p = tangent(w)
        planes.append(p)
        G, b, q = linear_model(planes, [], fee, 0)
        result = run_sdpx(
            args.out,
            sparse.csc_matrix(G),
            b,
            q,
            [{"NonnegativeConeT": len(b)}],
            args.settings,
            j,
        )
        w = np.maximum(
            0,
            np.r_[
                np.array(result["x"][: m - 1], float),
                1 - sum(map(float, result["x"][: m - 1])),
            ],
        )
        w /= sum(w)
        actual, p = tangent(w)
        opt = float(result["objective"]) + fee[-1]
        if abs(actual - opt) < 3e-5:
            coeff, weights = write_coefficients(
                [O.c.freeze(v) for v in vectors], w, args.degree
            )
            new = O.c.coord.ids
            improvement = max(
                abs(float(coeff[i])) for i in new if i >= len(columns(args.degree - 1))
            )
            score_at, _, g, ss = score(O, X @ w)
            rec = dict(
                N=args.degree,
                side=args.side,
                coefficients=coeff,
                master=opt,
                point_cost=score_at,
                iterations=j,
                steps=args.finished_steps,
                scheduled_steps=args.steps,
                coefficient_search_termination=args.search_reason,
                subproblem_recoveries=args.recoveries,
                affine_dimension=O.c.d,
                range_scale=args.extent,
                number_of_feasible_trials=len(archive),
                largest_new_coefficient=improvement,
                min_guard=float(min(g)),
                min_strip=float(min(ss)),
                weights=weights,
                solver={
                    k: result[k]
                    for k in ["objective", "status", "primal_residual", "dual_residual"]
                },
            )
            (args.out / "result.json").write_text(json.dumps(rec, indent=2))
            print("accepted pointwise solve", score_at, opt, flush=True)
            return
    raise RuntimeError("SDPX hull gap")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("inner", "outer", "legacy", "warm", "settings", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--signs", type=Path)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--side", type=int, required=True)
    p.add_argument("--mode", choices=("full", "shell"), default="full")
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--extent", type=float, default=1.0)
    p.add_argument("--reserve", type=float, default=0.04)
    p.add_argument("--penalty", type=float, default=0.001)
    p.add_argument("--coordinate-steps", type=int, default=0)
    p.add_argument("--curvature", type=float, default=0.0)
    args = p.parse_args()
    needed = [folder / "packed/manifest.json" for folder in (args.inner, args.outer)]
    if args.signs:
        needed.append(args.signs / "batch-0.json")
    deadline = time.monotonic() + 3600
    while not all(path.is_file() for path in needed):
        if time.monotonic() > deadline:
            raise TimeoutError(f"waiting for packed banks {needed}")
        time.sleep(15)
    if args.signs:
        nshards = json.loads((args.signs / "batch-0.json").read_text())["shards"]
        while len(list(args.signs.glob("batch-*.json"))) != nshards:
            if time.monotonic() > deadline:
                raise TimeoutError(f"waiting for spin kernels in {args.signs}")
            time.sleep(15)
    args.out.mkdir()
    print(
        "assembling",
        args.inner,
        args.outer,
        args.signs,
        args.degree,
        args.side,
        flush=True,
    )
    m = json.loads((args.inner / "packed/manifest.json").read_text())
    c = Chart(args.degree, args.side, m, args.warm, args.extent, args.mode)
    o = Oracle(args, c)
    finalize(args, o, search(args, o))

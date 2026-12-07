"""Solve the same finite total-spectrum problem in consecutive split trial spaces."""

import argparse, gzip, json, os, subprocess
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
from math import comb
import numpy as np
from flint import arb_poly
from global_spectrum import R, dec, s0, al, au
from nested_smearing import columns, geometry
from endpoint_costs import polynomial
from optimize import Model
from split_pack import load


def uv_allowance(keys, V=10**6):
    # Integrated |A|/2+(-B)_+ above V for n=0..10. The finite rule also
    # samples this interval, so adding the allowance is conservative there.
    V = R(V)
    beta = ((V - 1) / (V + R(1) / 2)).sqrt()
    wb = -3 * al / s0
    panels, _ = geometry()
    arr = []
    for typ, p, k, j in keys:
        cap = typ == "cap_W"
        if typ.endswith("_W"):
            wmax = wb if typ != "panel_W" else sum(map(R, panels[p]))
            angular = R(comb(j + 2, 2)) if typ == "panel_W" and p >= 3 else R(1)
            moment = angular * wmax**2 * ((R(7) / 3).sqrt() if cap else 1)
            small = 12 * moment / (2 * V**2 * R.pi())
            extra = R(0)
            if cap:
                # Large-w Cauchy subtraction and the absolute real overlap.
                H = R(comb(k + 6, 6))
                extra = (
                    R(10) ** 12 * (k + 1) ** 2 * H * wb**7 / (7 * V**7 * R.pi())
                    + H * (wb / V) ** 7 / 2
                )
            arr.append(231 * (small + extra) / beta)
        else:
            factor = 1 / s0**4 if typ == "global_Lambda" else R(1)
            arr.append(231 * factor * R(200000) / (4 * R.pi() * beta * V**4))
    return arr


def within_degrees(mode, external_degree, locality_degree):
    family, _, k, j = mode
    if family.endswith("_W"):
        return k + 2 * j <= 2 * external_degree
    return k + j <= locality_degree


class Data:
    def __init__(self, N, extra, external_degree=None, locality_degree=None):
        self.external_degree = N if external_degree is None else external_degree
        self.locality_degree = N if locality_degree is None else locality_degree
        if not all(0 <= degree <= N for degree in (self.external_degree, self.locality_degree)):
            raise ValueError("weight degrees must be between zero and the stored bank degree")
        self.keys = columns(N)
        self.d = len(self.keys)
        # Banks and archived witnesses use J_k = P_k^(0,1) on the full window.
        # P_k = ((k+1) J_k + k J_{k-1})/(2k+1) in the same argument.
        index = {mode: i for i, mode in enumerate(self.keys)}
        self.legendre_pairs = [
            (i, index[(family, patch, k - 1, j)], R(k) / (2 * k + 1))
            for i, (family, patch, k, j) in enumerate(self.keys)
            if family == "full_W" and k > 0
        ]
        self.linear_mass_index = index.get(("full_W", 0, 1, 0))
        self.mass = np.array(
            [f.endswith("_W") and k == j == 0 for f, p, k, j in self.keys], bool
        )
        self.null = self.keys.index(("global_Lambda", 0, 0, 0))
        self.policy = os.environ.get("SPLIT_POLICY", "full_only")
        if self.policy not in ("both", "full_only"):
            raise ValueError(self.policy)
        self.disabled = {
            i
            for i, mode in enumerate(self.keys)
            if not within_degrees(mode, self.external_degree, self.locality_degree)
            or (
                self.policy == "full_only"
                and (mode[0] == "cap_W" or (mode[0] == "panel_W" and mode[1] >= 3))
            )
        }
        self.free = [
            i
            for i in range(self.d)
            if i not in (0, self.null) and i not in self.disabled
        ]
        self.strip = []
        if strip_file := os.environ.get("SPLIT_STRIP_FILE"):
            for row in load(Path(strip_file)):
                mid = list(map(R, row["mid"][: self.d]))
                rad = list(map(R, row["rad"][: self.d]))
                self.strip.append((row["ell"], mid, rad))
        # Exact elimination at the negative auxiliary edge, which only the global chart touches.
        x = (2 * (5 * s0 / 3) - al - au) / (au - al)
        Q = [((x + 1) / (x - 1)).log() / 2]
        Q.append(x * Q[0] - 1)
        for k in range(1, N):
            Q.append(((2 * k + 1) * x * Q[-1] - k * Q[-2]) / (k + 1))
        self.edge = [
            (-1) ** j * Q[k] / Q[0] if f == "global_Lambda" else R(0)
            for f, p, k, j in self.keys
        ]
        self.units = [
            R(1000) if not f.endswith("_W") else R(1) for f, p, k, j in self.keys
        ]
        self.cells = []
        for row in load(Path("cells.json.gz")):
            self.cells.append(
                tuple(
                    self.reduced([R(z) for z in row[k][: self.d]]) for k in ("a", "b")
                )
            )
        pay = json.loads(Path("allowance.json").read_text())
        self.a_fee = list(map(R, pay["massive"][: self.d]))
        self.tail_fee = [R(z) / (R(257).sqrt() + 16) for z in pay["spin"][: self.d]]
        self.uv_fee = uv_allowance(self.keys)
        self.pools = []
        self.rows = []
        self.meta = []
        self.pos = []
        self.massive = load(Path("massive.json.gz"))
        if self.massive:
            X = np.asarray([z[: self.d] for z in self.massive], dtype=float)
            self.pools.append((None, len(X)))
            self.rows.append(X)
            self.meta.extend([("massive", 0, 0)] * len(X))
            self.pos.extend([(None, i) for i in range(len(X))])
        for base in [Path("guards-v2-packed")] + [Path(e) for e in extra]:
            for f in sorted(base.glob("*.npy")):
                X = np.load(f, mmap_mode="r")[:, : self.d]
                self.rows.append(X)
                self.meta.extend(json.loads(f.with_suffix(".meta").read_text()))
                self.pos.extend((f.with_suffix(".json.gz"), i) for i in range(len(X)))
        self.X = np.concatenate(self.rows)
        self.rows = None
        U = np.asarray(list(map(float, self.units)))
        off = self.X[:, self.null].copy()
        self.scale_modes = [i for i in range(len(columns(min(N, 3)))) if i not in (0, self.null)]
        common = self.scale_modes
        self.scale = np.maximum(
            1e-100,
            np.maximum(
                abs(self.X[:, 0]),
                np.max(
                    abs(
                        (
                            self.X[:, common]
                            - self.X[:, 0, None] * self.mass[common]
                            - off[:, None]
                            * np.array([float(self.edge[i]) for i in common])
                        )
                        * U[common]
                    ),
                    axis=1,
                ),
            ),
        )
        self.reserve = float(os.environ.get("SPLIT_GUARD_MARGIN", "2e-8"))
        self.margin = np.full(len(self.X), self.reserve)
        self.massive_margin = float(
            os.environ.get("SPLIT_MASSIVE_MARGIN", "2e-8" if pay.get("grid") == "two_panel_chebyshev" else "0")
        )
        self.margin[[i for i, z in enumerate(self.meta) if z[0] == "massive"]] = self.massive_margin
        # A zero column vector (such as a mathematically empty sign) carries no inequality.
        self.margin[np.max(abs(self.X), axis=1) == 0] = 0

    def reduced(self, v):
        # First eliminate normalization and the null edge in bank coordinates.
        bank = [
            value - (v[0] if self.mass[i] else 0) - v[self.null] * self.edge[i]
            for i, value in enumerate(v)
        ]
        legendre = bank.copy()
        for i, prev, ratio in self.legendre_pairs:
            legendre[i] += ratio * (bank[prev] - bank[i])
        return v[0], {
            k: legendre[i] * self.units[i]
            for k, i in enumerate(self.free)
            if legendre[i] != 0
        }

    def legendre_weights(self, pt, side):
        c = [R(0)] * self.d
        for k, i in enumerate(self.free):
            c[i] = R(pt[k]) * self.units[i]
        c[0] = side - sum(c[i] for i in self.free if self.mass[i])
        if self.linear_mass_index is not None:
            c[0] -= c[self.linear_mass_index] / 3
        c[self.null] = -sum(c[i] * self.edge[i] for i in self.free)
        return c

    def kernel_weights(self, legendre):
        """Represent the same witness in the stored kernel and replay coordinates."""
        bank = legendre.copy()
        for i, prev, ratio in self.legendre_pairs:
            change = ratio * legendre[i]
            bank[i] -= change
            bank[prev] += change
        return bank

    @lru_cache(maxsize=14)
    def read_rows(self, path):
        return load(path)

    def raw_guard(self, i):
        p, k = self.pos[i]
        return self.massive[k] if p is None else self.read_rows(p)[k]

    def score(self, c):
        return (self.X @ np.array(list(map(float, c)))) / self.scale - self.margin


class Program(Model):
    def __init__(self, data, side, ids):
        super().__init__(side, len(data.free))
        self.data = data
        self.account = []
        self.U = {}
        for i, key in enumerate(data.keys):
            if i in data.disabled:
                continue
            # Fixed numerical search boxes; retain every old column on refinement.
            cap = R(40) if key[0].endswith("_W") else R(2000000)
            vec = [R(0)] * data.d
            vec[i] = R(1)
            b, x = data.reduced(vec)
            for sg in (-1, 1):
                self.linear.append(
                    (1 + sg * side * b / cap, {j: sg * t / cap for j, t in x.items()})
                )
            fee = data.a_fee[i] + data.tail_fee[i] + data.uv_fee[i]
            if fee:
                u = self.var(0)
                self.U[i] = u
                self.q[u] = dec(fee * data.units[i])
                for sg in (-1, 1):
                    self.linear.append(
                        (
                            sg * side * b / data.units[i],
                            {**{j: sg * t / data.units[i] for j, t in x.items()}, u: 1},
                        )
                    )
        for ell, mid, rad in data.strip:
            b, x = data.reduced(mid)
            common = data.scale_modes
            sc = max(
                abs(b),
                max(
                    abs(
                        (
                            mid[i]
                            - (mid[0] if data.mass[i] else 0)
                            - mid[data.null] * data.edge[i]
                        )
                        * data.units[i]
                    )
                    for i in common
                ),
                R("1e-70"),
            )
            # Existing absolute-value epigraphs enclose all coefficientwise widths.
            for i, u in self.U.items():
                x[u] = -rad[i] * data.units[i]
            self.linear.append(
                (side * b / sc - R("2e-8"), {j: t / sc for j, t in x.items()})
            )
        for (a0, ax), (b0, bx) in data.cells:
            r = max(R(1), abs(b0), max(map(abs, bx.values()), default=R(0)))
            h = self.var(1)
            self.account.append(h)
            if not ax and a0 == 0:
                self.linear.append((0, {h: 1}))
                self.linear.append(
                    (
                        2 * side * b0 / r,
                        {**{j: 2 * z / r for j, z in bx.items()}, h: 1 / r},
                    )
                )
            else:
                self.cones.append(dict(SecondOrderConeT=3))
                # An exact diagonal rescaling of H(H+2B)>=A^2.
                self.row(
                    2 * side * b0 / r,
                    {**{j: 2 * z / r for j, z in bx.items()}, h: 1 + 1 / r},
                )
                self.row(
                    -2 * side * b0 / r,
                    {**{j: -2 * z / r for j, z in bx.items()}, h: 1 - 1 / r},
                )
                self.row(
                    2 * side * a0 / r.sqrt(),
                    {j: 2 * z / r.sqrt() for j, z in ax.items()},
                )
        for i in sorted(ids):
            b, x = data.reduced(list(map(R, data.raw_guard(i)[: data.d])))
            sc = R(str(data.scale[i]))
            self.linear.append(
                (
                    side * b / sc - R(str(data.margin[i])),
                    {j: t / sc for j, t in x.items()},
                )
            )

    def row(self, b, entries):
        index = len(self.rhs)
        self.rhs.append(dec(R(b)))
        for j, v in entries.items():
            if v != 0:
                self.columns[j].append((index, dec(-R(v))))

    def write(self, target):
        """Stream sparse columns to keep the pointwise-cone model within PBS memory."""
        from itertools import accumulate
        import gc

        self.cones.append(dict(NonnegativeConeT=len(self.linear)))
        for b, x in self.linear:
            self.row(b, x)
        self.linear.clear()
        n = len(self.q)
        m = len(self.rhs)

        def vector(outfile, which):
            first = True
            for col in self.columns:
                if not col:
                    continue
                if not first:
                    outfile.write(",")
                first = False
                outfile.write(
                    json.dumps([pair[which] for pair in col], separators=(",", ":"))[
                        1:-1
                    ]
                )

        with target.open("w") as file:
            file.write('{"P":')
            json.dump(dict(n=n, m=n, colptr=[0] * (n + 1), rowval=[], nzval=[]), file)
            file.write(',"q":')
            json.dump(self.q, file)
            file.write(',"b":')
            json.dump(self.rhs, file)
            file.write(',"A":{"n":%d,"m":%d,"colptr":' % (n, m))
            json.dump([0] + list(accumulate(map(len, self.columns))), file)
            file.write(',"rowval":[')
            vector(file, 0)
            file.write('],"nzval":[')
            vector(file, 1)
            file.write(']},"cones":')
            json.dump(self.cones, file)
            file.write("}")
        self.columns.clear()
        self.rhs.clear()
        self.cones.clear()
        gc.collect()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("N", type=int, help="degree of the stored kernel bank")
    p.add_argument("--external-degree", type=int, help="defaults to the bank degree")
    p.add_argument("--locality-degree", type=int, help="defaults to the bank degree")
    p.add_argument("side", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--seed", type=Path)
    p.add_argument("--warm", type=Path)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=False)
    d = Data(args.N, args.extra, args.external_degree, args.locality_degree)
    ids = set(range(0, len(d.X), max(1, len(d.X) // 460)))
    for i, (v, ell, sg) in enumerate(d.meta):
        if v != "massive" and (
            float(v) == 1
            and (ell <= 32 or ell % 16 == 0)
            or abs(float(v) - 3) < 0.001
            and 88 <= ell <= 104
        ):
            ids.add(i)
    if d.strip:
        # Activate leading poles immediately, with both spin parities at each selected energy.
        for i, (v, ell, sg) in enumerate(d.meta):
            if v == "massive" or ell <= 0:
                continue
            e = float(v) - 1
            if e == 0 and ell <= 48:
                ids.add(i)
            if (
                0 < e < 0.02
                and ell <= 180
                and (ell <= 32 or ell % 12 in (0, 2))
                and abs(np.log10(e) * 2 - round(np.log10(e) * 2)) < 0.08
            ):
                ids.add(i)
    if args.seed:
        old = json.loads(args.seed.read_text())
        ids.update(old["active"])
    if args.warm:
        old = json.loads(args.warm.read_text())
        c = list(map(R, old["coefficients"]))
        c += [R(0)] * (d.d - len(c))
        score = d.score(c)
        ids.update(int(i) for i in np.argsort(score)[:420] if score[i] < 0)
    log = []
    for it in range(1, 21):
        m = Program(d, args.side, ids)
        inp = out / "input.json"
        m.write(inp)
        pt = out / f"point-{it:02d}.json"
        with (out / f"solver-{it:02d}.log").open("w") as f:
            res = subprocess.run(
                [
                    os.environ["FIXEDA_SOLVER"],
                    str(inp),
                    "--precision",
                    "128",
                    "--threads",
                    "16",
                    "--settings",
                    "settings.json",
                    "--output",
                    str(pt),
                ],
                stdout=f,
                stderr=f,
            )
        if not pt.is_file():
            raise RuntimeError(f"solver exit {res.returncode}")
        s = json.loads(pt.read_text())
        if s["status"] not in ("Solved", "AlmostSolved"):
            raise RuntimeError(s["status"])
        legendre = d.legendre_weights(s["x"], args.side)
        c = d.kernel_weights(legendre)
        score = d.score(c)
        bad = np.flatnonzero(score < -3e-10)
        candidates = sorted(
            (int(i) for i in bad if i not in ids), key=lambda i: score[i]
        )
        report = dict(
            N=args.N,
            external_degree=d.external_degree,
            locality_degree=d.locality_degree,
            side=args.side,
            coefficients=list(map(dec, c)),
            coefficient_basis="kernel_bank",
            legendre_coefficients=list(map(dec, legendre)),
            active=sorted(ids),
            active_modes=len(d.keys) - len(d.disabled),
            stored_columns=len(d.keys),
            solver={
                k: s[k]
                for k in (
                    "status",
                    "objective",
                    "dual_objective",
                    "primal_residual",
                    "dual_residual",
                    "iterations",
                )
            },
            round=it,
            min_fit=float(min(score)),
            violations=len(bad),
            fresh=len(candidates),
            finite=dec(sum(R(s["x"][j]) for j in m.account)),
            charged={
                k: dec(sum(abs(z) * t for z, t in zip(c, fees)))
                for k, fees in [
                    ("large_scale", d.a_fee),
                    ("angular_tail", d.tail_fee),
                    ("fixed_uv", d.uv_fee),
                ]
            },
            max_external=max(
                abs(float(x)) for x, key in zip(c, d.keys) if key[0].endswith("_W")
            ),
            max_locality=max(
                abs(float(x)) for x, key in zip(c, d.keys) if not key[0].endswith("_W")
            ),
            certified=False,
            extra=args.extra,
            guard_margin=d.reserve,
            massive_margin=d.massive_margin,
            fit_rows=len(d.X),
            policy=d.policy,
            free_count=len(d.free),
            exact_strip_rows=len(d.strip),
        )
        print(it, s["status"], s["objective"], len(candidates), min(score), flush=True)
        (out / "progress.json").write_text(json.dumps(report))
        if not candidates:
            # Re-evaluate all tight rows in 256-bit arithmetic. Binary64 only selected cuts.
            borderline = np.flatnonzero(score < 1e-7)
            worst = R(1)
            for i in borderline:
                val = sum(z * R(v) for z, v in zip(c, d.raw_guard(int(i)))) / R(
                    str(d.scale[i])
                ) - R(str(d.margin[i]))
                worst = min(worst, val)
            report["close_rows_256bit"] = len(borderline)
            report["min_close_256bit"] = dec(worst)
            (out / "result.json").write_text(json.dumps(report, indent=2))
            break
        added = set(candidates[:70])
        groups = {}
        for i in candidates:
            v, ell, sg = d.meta[i]
            key = (
                int(ell) // 10,
                sg,
                -1000 if v == "massive" else int(5 * np.log(max(1e-12, float(v) - 1))),
            )
            if key not in groups:
                added.add(i)
                groups[key] = 1
            if len(added) >= 250:
                break
        ids.update(added)
    else:
        raise RuntimeError("exchange remains open")


if __name__ == "__main__":
    main()

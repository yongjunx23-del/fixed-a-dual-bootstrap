"""Nested trial-space and spectral-grid solves on one multiprecision kernel bank."""

import argparse, json, math, os, subprocess
from pathlib import Path
import numpy as np
from flint import arb_poly
from global_spectrum import R, Dc, Dr, ne, nm, external, local, modes, dec, s0
from optimize import Model, edge, cost
from endpoint_costs import polynomial, max_jacobi
from threshold_moments import moment_columns
from spin_tie import edge_rows
from uv_angular import allowance


def read(name):
    path = Path(name)
    if str(name) in ("zero.json", "strip.json", "uv.json") and not path.is_file():
        path = Path("endpoint-ref") / name
    return json.loads(path.read_text())


def number(v):
    return R(v.decode() if isinstance(v, bytes) else str(v))


def load(name):
    alternative = Path("verified-tables") / (name + ".npy")
    return np.load(
        alternative if alternative.exists() else name + ".npy", mmap_mode="r"
    )


class Program(Model):
    def __init__(self, side, dc, dr):
        self.ne = len(modes(dc))
        self.nl = len(modes(dr))
        self.nc = self.ne + self.nl
        self.ids = list(range(self.ne)) + list(range(ne, ne + self.nl))
        self.free = [j for j in range(1, self.nc) if j != self.ne]
        super().__init__(side, len(self.free))
        self.absvars = [self.var(0) for i in self.ids]
        self.accounts = {
            k: [] for k in ("finite", "threshold", "spin", "uv_fixed", "uv_band")
        }
        for j, u in enumerate(self.absvars):
            v = [R(0)] * self.nc
            v[j] = R(1)
            for sign in (-1, 1):
                self.linear.append(self.scaled(v, sign, {u: 1}))

    def expr(self, v):
        return self.side * v[0], {
            k: v[j] if j < self.ne else 1000 * (v[j] - edge[j - self.ne] * v[self.ne])
            for k, j in enumerate(self.free)
        }

    def pick(self, v):
        return [number(v[j]) for j in self.ids]

    def frozen(self, x):
        c = [R(0)] * self.nc
        c[0] = R(self.side)
        for k, j in enumerate(self.free):
            c[j] = number(x[k]) * (1 if j < self.ne else 1000)
        c[self.ne] = -sum(edge[j] * c[self.ne + j] for j in range(1, self.nl))
        return c

    def addcost(self, name, u, v):
        self.q[u] = dec(R(self.q[u]) + v)
        self.accounts[name].append((u, v))

    def row_enclosure(self, v, rad, margin=0, scale=None, weight=None, account=None):
        b, x = self.expr(v)
        if scale is None:
            scale = max([abs(b), R("1e-80")] + list(map(abs, x.values())))
        for u, er in zip(self.absvars, rad):
            x[u] = -er
        if weight is not None:
            h = self.var(0)
            x[h] = 1
            self.addcost(account, h, weight)
            self.linear.append((0, {h: 1}))
        self.linear.append((b / scale - margin, {k: z / scale for k, z in x.items()}))

    def addA(self, arr, name):
        for j, v in enumerate(arr[: self.ne]):
            self.addcost(name, self.absvars[j], number(v))

    def endpoints(self):
        zero = read("zero.json")
        self.row_enclosure(
            [number(v) for v in zero["mid"][: self.ne]] + [R(0)] * self.nl,
            [number(v) for v in zero["rad"][: self.ne]] + [R(0)] * self.nl,
            weight=number(zero["weight"]),
            account="threshold",
        )
        self.addA(zero["absA"], "threshold")
        for row in read("strip.json"):
            self.row_enclosure(self.pick(row["mid"]), self.pick(row["rad"]), R("1e-11"))
            self.addA(row["absA"], "threshold")
        for name, f in [("uv_fixed", "uv.json"), ("uv_band", "ray.json")]:
            for row in read(f):
                self.row_enclosure(
                    self.pick(row["mid"]),
                    self.pick(row["rad"]),
                    weight=number(row["weight"]),
                    account=name,
                )
                if "absA" in row:
                    self.addA(row["absA"], name)
        self.addA(allowance(), "uv_fixed")
        t = arb_poly([0, 1])
        prim = []
        for p, j in local[: self.nl]:
            h = polynomial(j, 0, 0, t).integral()
            prim.append(arb_poly([h(1)]) - h)
        for j in range(Dr + 1):
            vals = [
                -sum(
                    z[k] * math.comb(j, k) / math.comb(Dr + 1, k) for k in range(j + 1)
                )
                for z in prim
            ]
            self.linear.append(self.scaled([R(0)] * self.ne + vals, 1))
        v, plus, minus = edge_rows()
        for sg in (-1, 1):
            self.row_enclosure(
                [R(0)] * self.ne + [z + sg * w for z, w in zip(plus[: self.nl], minus)],
                [],
                R("1e-7"),
            )
        for n, col in enumerate(moment_columns(256), 1):
            if n < 19:
                continue
            vals = [R(0)] * self.ne + list(col[: self.nl])
            er = [
                13
                * max_jacobi(k, 2, 6)
                * max_jacobi(j, 2, 2)
                / (2 * s0 * R.pi() * 3**n)
                for k, j in external[: self.ne]
            ] + [z.rad().upper() + R("1e-63") for z in vals[self.ne :]]
            self.row_enclosure(vals, er, R("1e-9"))


def cells(prog, grid, L):
    meta = read("bank.meta.json")
    if meta["Dc"] != Dc or meta["Dr"] != Dr or meta["grid"] % grid:
        raise ValueError("incompatible common table")
    a, b = load("bank_a"), load("bank_b")
    width = meta["grid"] // grid
    for k in range(0, a.shape[0], width):
        for n in range(L // 2 + 1):
            av = [
                sum(number(x) for x in a[k : k + width, n, j]) for j in range(prog.ne)
            ] + [R(0)] * prog.nl
            bv = [sum(number(x) for x in b[k : k + width, n, j]) for j in prog.ids]
            # The class of each cell is chosen using the common (6,3) columns.
            # This preserves degree nesting on each fixed grid.
            base = max(
                max(abs(bv[j]) for j in range(28)),
                max(
                    1000 * abs(bv[prog.ne + j] - edge[j] * bv[prog.ne])
                    for j in range(1, 10)
                ),
            )
            ref = base * grid / 256
            r = max(R(1), base)
            if ref > R("1e18"):
                ratio = R(10)
                b0, x = prog.expr(bv)
                for i, z in enumerate(av[: prog.ne]):
                    x[prog.absvars[i]] = -ratio * abs(z)
                    prog.addcost(
                        "finite",
                        prog.absvars[i],
                        abs(z) / ((1 + ratio**2).sqrt() + ratio),
                    )
                prog.linear.append((b0 / r, {i: z / r for i, z in x.items()}))
            else:
                h = prog.var(0)
                prog.addcost("finite", h, R(1))
                prog.cones.append(dict(SecondOrderConeT=3))
                if ref > R("1e5"):
                    prog.row(*prog.scaled(bv, 1 / r, {h: 1}))
                    prog.row(*prog.scaled(bv, -1 / r, {h: 1}))
                    prog.row(*prog.scaled(av, (2 / r).sqrt()))
                    t, y = prog.scaled(bv, 1 / r)
                    prog.linear.append((t - R("1e-10"), y))
                else:
                    prog.row(*prog.scaled(bv, 2 / r, {h: 1 + 1 / r}))
                    prog.row(*prog.scaled(bv, -2 / r, {h: 1 - 1 / r}))
                    prog.row(*prog.scaled(av, 2 / r.sqrt()))


class GuardPool:
    def __init__(self, name, prog):
        self.name = name
        self.mid = load(name + ("_mid" if name == "corner" else "_b"))
        self.rad = load(name + "_rad") if name == "corner" else None
        self.v = np.asarray(load(name + "_v"), dtype=float)
        self.ell = np.asarray(load(name + "_ell"), dtype=int)
        self.M = np.asarray(self.mid[:, prog.ids], dtype=float)
        self.E = (
            np.asarray(self.rad[:, prog.ids], dtype=float)
            if self.rad is not None
            else None
        )
        # Scale the margin using the common low-degree reference columns.
        ext = np.max(abs(self.M[:, :28]), axis=1)
        dep = self.M[:, prog.ne, None]
        low = self.M[:, prog.ne + 1 : prog.ne + 10] - dep * np.array(
            list(map(float, edge[1:10]))
        )
        self.scale = np.maximum(1e-65, np.maximum(ext, 1000 * np.max(abs(low), axis=1)))
        self.mask = np.ones(len(self.v), dtype=bool)
        if name in ("inside", "threshold-focus"):
            with np.errstate(over="ignore", under="ignore"):
                norm = np.asarray(load(name + "_norm"), dtype=float)
                self.mask = self.scale * norm >= 1e7
                if name == "inside":
                    self.mask |= self.ell > 16
        self.margin = {
            "guards": 1e-8,
            "checks": 0,
            "inside": 1e-6,
            "corner": 1e-7,
            "ray-fit": 1e-8,
            "focus": 1e-7,
            "threshold-focus": 1e-6,
        }[name]
        self.active = set(
            np.where(self.mask)[0][:: max(1, len(self.v) // 550)].tolist()
        )

    def residual(self, c):
        x = np.array(list(map(float, c)))
        v = self.M @ x
        if self.E is not None:
            v -= self.E @ abs(x)
        return v / self.scale - self.margin

    def exact(self, prog, index):
        m = prog.pick(self.mid[index])
        rad = prog.pick(self.rad[index]) if self.rad is not None else []
        scale = max(
            R("1e-65"),
            max(abs(z) for z in m[:28]),
            max(
                1000 * abs(m[prog.ne + j] - edge[j] * m[prog.ne]) for j in range(1, 10)
            ),
        )
        return m, rad, scale

    def add(self, prog, indices):
        for i in indices:
            m, r, s = self.exact(prog, i)
            prog.row_enclosure(m, r, R(str(self.margin)), s)

    def separate(self, c):
        r = self.residual(c)
        idx = np.flatnonzero(self.mask & (r < -2e-10))
        unseen = [int(j) for j in idx if int(j) not in self.active]
        if not unseen:
            return [], float(r[self.mask].min())
        # Include diverse energies and both even-spin congruence classes.
        worst = sorted(unseen, key=lambda j: r[j])
        add = set(worst[:160])
        groups = {}
        for j in worst:
            key = (self.ell[j] % 4, int(8 * np.log(max(1e-13, self.v[j] - 1))))
            if groups.get(key, 0) < 3:
                add.add(j)
                groups[key] = groups.get(key, 0) + 1
        return sorted(add), float(r[self.mask].min())


def main():
    p = argparse.ArgumentParser()
    for name in ["dc", "dr", "grid", "spin", "side"]:
        p.add_argument(name, type=int)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    prog = Program(args.side, args.dc, args.dr)
    prog.endpoints()
    cells(prog, args.grid, args.spin)
    families = ["guards", "inside", "corner"]
    if os.environ.get("FIXEDA_RAY_ROWS") == "1":
        families.extend(["ray-fit", "focus"])
    if os.environ.get("FIXEDA_THRESHOLD_ROWS") == "1":
        families.append("threshold-focus")
    pools = [GuardPool(name, prog) for name in families]
    seed_path = Path("seed-guards.json")
    previous = read(seed_path) if seed_path.is_file() else {}
    for pool in pools:
        if pool.name in previous:
            keys = {(v, ell) for v, ell in previous[pool.name]}
            pool.active.update(
                i
                for i, (v, ell) in enumerate(zip(pool.v, pool.ell))
                if (v.hex(), int(ell)) in keys and pool.mask[i]
            )
        pool.add(prog, sorted(pool.active))
    fixed = len(prog.rhs)
    nnz = [len(col) for col in prog.columns]
    ncones = len(prog.cones)
    for iteration in range(1, 17):
        prog.write(args.out / "input.json")
        for col, sz in zip(prog.columns, nnz):
            del col[sz:]
        del prog.rhs[fixed:]
        del prog.cones[ncones:]
        pt = args.out / ("point-%02d.json" % iteration)
        with (args.out / ("solver-%02d.log" % iteration)).open("w") as f:
            res = subprocess.run(
                [
                    os.environ["FIXEDA_SOLVER"],
                    str(args.out / "input.json"),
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
        if not pt.exists():
            raise RuntimeError("missing point, exit " + str(res.returncode))
        sol = read(pt)
        status = sol["status"]
        if status not in ("Solved", "AlmostSolved"):
            raise RuntimeError("solver " + status)
        c = prog.frozen(sol["x"])
        separation = []
        total = 0
        for pool in pools:
            new, margin = pool.separate(c)
            separation.append((pool.name, margin, len(new)))
            pool.add(prog, new)
            pool.active.update(new)
            total += len(new)
        print(iteration, status, sol["objective"], separation, flush=True)
        if total == 0:
            break
    else:
        raise RuntimeError("exchange did not close")
    hold = GuardPool("checks", prog)
    scores = hold.residual(c)
    x = list(map(number, sol["x"]))
    costs = {
        k: dec(sum((x[i] * w for i, w in terms), R(0)))
        for k, terms in prog.accounts.items()
    }
    full = [R(0)] * nm
    for j, z in zip(prog.ids, c):
        full[j] = z
    report = dict(
        Dc=args.dc,
        Dr=args.dr,
        N=args.grid,
        L=args.spin,
        side=args.side,
        solver={
            k: sol[k]
            for k in [
                "status",
                "objective",
                "dual_objective",
                "primal_residual",
                "dual_residual",
                "iterations",
            ]
        },
        account=costs,
        exchange_rounds=iteration,
        violations=separation,
        holdout_negative=int(sum(scores < 0)),
        holdout_min=float(scores.min()),
        coefficients=list(map(dec, full)),
        cutoff_certified=False,
    )
    (args.out / "result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

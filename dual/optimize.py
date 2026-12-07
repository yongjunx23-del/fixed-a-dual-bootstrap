"""Build the two SDPX problems and replay the fixed coefficients.
The SOC blocks are cell estimates. Only endpoint_costs returns allowances.
"""

import argparse, json, math
from pathlib import Path
from itertools import accumulate
from global_spectrum import Dr, ne, nl, nm
from global_spectrum import R, s0, al, au, local, external, dec
from endpoint_costs import endpoint_data, polynomial, max_jacobi
from threshold_moments import moment_columns
from spin_tie import edge_rows
from uv_angular import allowance as uv_angular
from flint import arb_poly


def negative_edge():
    # Q_p(z) =(1/2) integral_-1^1 P_p(t)/(z-t) dt.
    alpha = 5 * s0 / 3
    z = (2 * alpha - al - au) / (au - al)
    q = [((z + 1) / (z - 1)).log() / 2]
    q.append(z * q[0] - 1)
    for p in range(1, Dr):
        q.append(((2 * p + 1) * z * q[p] - p * q[p - 1]) / (p + 1))
    return [(-1) ** j * q[p] / q[0] for p, j in local]


edge = negative_edge()
active = [i for i in range(1, nm) if i != ne]


def reduced(v):
    return [v[i] if i < ne else 1000 * (v[i] - edge[i - ne] * v[ne]) for i in active]


def frozen(point, side):
    c = [R(0)] * nm
    c[0] = R(side)
    for k, i in enumerate(active):
        c[i] = R(point["x"][k]) * (1 if i < ne else 1000)
    c[ne] = -sum(edge[i] * c[ne + i] for i in range(1, nl))
    return c


def load(path):
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            yield row, [R(v) for v in row["a"]], [R(v) for v in row["b"]]


def positive(x):
    return max(x, R(0))


def cost(a, b):
    # Rationalized form avoids losing precision for large positive B.
    return a * a / ((a * a + b * b).sqrt() + b) if b > 0 else (a * a + b * b).sqrt() - b


class Model:
    def __init__(self, side, free_count=None):
        self.side = side
        self.q = []
        self.columns = []
        self.rhs = []
        self.cones = []
        self.linear = []
        for _ in range(len(active) if free_count is None else free_count):
            self.var(0)

    def var(self, q):
        self.q.append(dec(R(q)))
        self.columns.append([])
        return len(self.q) - 1

    def row(self, b, x):
        i = len(self.rhs)
        self.rhs.append(dec(R(b)))
        for j, v in x.items():
            if v:
                self.columns[j].append((i, dec(-R(v))))

    def expr(self, v):
        return self.side * v[0], dict(enumerate(reduced(v)))

    def scaled(self, v, s, extras=None):
        b, x = self.expr(v)
        return b * s, {**{j: t * s for j, t in x.items()}, **(extras or {})}

    def write(self, target):
        self.cones.append(dict(NonnegativeConeT=len(self.linear)))
        for b, x in self.linear:
            self.row(b, x)
        n = len(self.q)
        mat = dict(
            n=n,
            m=len(self.rhs),
            colptr=[0] + list(accumulate(map(len, self.columns))),
            rowval=[i for col in self.columns for i, _ in col],
            nzval=[v for col in self.columns for _, v in col],
        )
        p = dict(n=n, m=n, colptr=[0] * (n + 1), rowval=[], nzval=[])
        target.write_text(
            json.dumps(
                dict(P=p, q=self.q, b=self.rhs, A=mat, cones=self.cones),
                separators=(",", ":"),
            )
        )


def centers(rows):
    return [v[0] for v in rows] + [R(0)] * nl


def threshold_A(ell):
    b0 = R(1) / 256
    e = 1 - (1 - b0 * b0) / (1 + b0 * b0 / 2)
    return [
        (2 * ell + 1)
        * 4
        * b0
        / (1 - b0 * b0) ** 2
        * 252
        / s0
        * e**2
        * max_jacobi(k, 2, 6)
        * max_jacobi(j, 2, 2)
        for k, j in external
    ]


def read_probes(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def build(args):
    model = Model(args.side)
    th, uv, weight = endpoint_data(args.boxes)
    # Shared epigraph for absolute external coefficients.
    aux = [model.var(0) for i in range(nm)]
    for i, j in enumerate(aux):
        v = [R(0)] * nm
        v[i] = R(1)
        for sign in (-1, 1):
            model.linear.append(model.scaled(v, sign, {j: 1}))

    def enclosure(data, factor, positive_only=False):
        mid, rad, absA = (
            [R(v) for v in data[field]] for field in ("mid", "rad", "absA")
        )
        s = 1 / max([R(1)] + list(map(abs, reduced(mid)))) if positive_only else R(1)
        b, x = model.scaled(mid, s)
        for j, r in zip(aux, rad):
            x[j] = -s * r
        if positive_only:
            # Positive margin also covers decimal serialization of the rows.
            model.linear.append((b - R("1e-11"), x))
        else:
            h = model.var(factor)
            model.linear.extend([(b, {**x, h: 1}), (0, {h: 1})])
        for j, d in zip(aux, absA):
            model.q[j] = dec((R(model.q[j]) + d).upper())

    enclosure(
        dict(
            mid=centers(th), rad=[v[1] for v in th] + [0] * nl, absA=[v[2] for v in th]
        ),
        weight.upper(),
    )
    for row in json.loads(args.strip.read_text()):
        enclosure({**row, "absA": threshold_A(row["ell"])}, 0, positive_only=True)
    for row in json.loads(args.uv.read_text()):
        enclosure(row, R(row["weight"]))
    for j, val in zip(aux, uv_angular()):
        model.q[j] = dec((R(model.q[j]) + val.upper()).upper())
    # A sufficient coefficient condition at the real edge: the primitive
    # int_t^1 Lambda(a_U,y)dy has nonpositive Bernstein coefficients.
    t = arb_poly([0, 1])
    prim = []
    for p, j in local:
        h = polynomial(j, 0, 0, t).integral()
        prim.append(arb_poly([h(1)]) - h)
    for j in range(Dr+1):
        v = [R(0)] * ne + [
            -sum(f[k] * math.comb(j, k) / math.comb(Dr+1, k) for k in range(j + 1))
            for f in prim
        ]
        model.linear.append(model.scaled(v, 1))
    for row in json.loads((args.data / "threshold.json").read_text())[1:]:
        v = list(map(R, row))
        scale = max(map(abs, reduced(v)))
        model.linear.append(model.scaled(v, 1 / scale))
    # Exact threshold moments up to ell=512. For n>=19 the entire
    # external contribution is enclosed by the geometric physical-node bound.
    for n, col in enumerate(moment_columns(256), 1):
        if n < 19:
            continue
        mid = [R(0)] * ne + [v.mid() for v in col]
        err = [
            R(13) * max_jacobi(k, 2, 6) * max_jacobi(j, 2, 2) / (2 * s0 * R.pi() * 3**n)
            for k, j in external
        ] + [v.rad().upper() + R("1e-65") for v in col]
        b, x = model.expr(mid)
        scale = 1 / max(map(abs, reduced(mid)))
        x = {j: t * scale for j, t in x.items()}
        for j, t in zip(aux, err):
            x[j] = -t.upper() * scale
        model.linear.append((b * scale - R("1e-9"), x))
    for row in read_probes(args.corner):
        mid = list(map(R, row["mid"]))
        r = max(map(abs, reduced(mid)))
        b, x = model.scaled(mid, 1 / r)
        for j, err in zip(aux, row["rad"]):
            x[j] = -R(err) / r
        model.linear.append((b - R("1e-7"), x))
    vcrit, real, imag = edge_rows()
    for sign in (-1, 1):
        v = [R(0)] * ne + [t + sign * z for t, z in zip(real, imag)]
        b, x = model.scaled(v, 1 / max(map(abs, reduced(v))))
        model.linear.append((b - R("1e-7"), x))
    # Coefficient guards at physical energies and integer spins. These
    # sample rows have no continuum quadrature weight.
    for row in read_probes(args.probes):
        v = list(map(R, row["b"]))
        r = max(map(abs, reduced(v)))
        if not r:
            continue
        b, x = model.scaled(v, 1 / r)
        model.linear.append((b - R("1e-8"), x))
    # Very large signed B can change sign within a positive-average cell.
    for row in read_probes(args.inside):
        mid = list(map(R, row["b"]))
        scale = max(map(abs, reduced(mid)))
        if row["ell"] <= 16 and scale * R(row["norm"]) < R("1e7"):
            continue
        b, x = model.scaled(mid, 1 / scale)
        model.linear.append((b - R("1e-6"), x))
    for row, a, b in load(args.data / "cells.jsonl"):
        if row["region"] == "uv":
            continue
        h = model.var(1)
        r = max(R(1), max(map(abs, reduced(b))), abs(b[0]))
        if r > R("1e20"):
            # On ill-scaled cell moments enforce B>=0; then |A| bounds the cone cost.
            model.linear.append(model.scaled(b, 1 / r))
            for s in (-1, 1):
                model.linear.append(model.scaled(a, s, {h: 1}))
        elif r > R("1e5"):
            # Young's upper bound on the integrated cost on B>0.
            model.cones.append(dict(SecondOrderConeT=3))
            model.row(*model.scaled(b, 1 / r, {h: 1}))
            model.row(*model.scaled(b, -1 / r, {h: 1}))
            model.row(*model.scaled(a, (2 / r).sqrt()))
            c0, cs = model.scaled(b, 1 / r)
            model.linear.append((c0 - R("1e-10"), cs))
        else:
            model.cones.append(dict(SecondOrderConeT=3))
            model.row(*model.scaled(b, 2 / r, {h: 1 + 1 / r}))
            model.row(*model.scaled(b, -2 / r, {h: 1 - 1 / r}))
            model.row(*model.scaled(a, 2 / r.sqrt()))
    model.write(args.output)
    print(
        "variables",
        len(model.q),
        "rows",
        len(model.rhs),
        "SOC",
        len(model.cones) - 1,
        flush=True,
    )


def replay(args):
    point = json.loads(args.point.read_text())
    c = frozen(point, args.side)
    th, uv, w = endpoint_data(args.boxes)

    def charge(data, factor):
        lo = sum(z[0] * x - z[1] * abs(x) for x, z in zip(c, data))
        return factor * positive(-lo) + sum(z[2] * abs(x) for x, z in zip(c, data))

    totals = {"finite": R(0), "spin": R(0), "uv": R(0)}
    where = {}
    corners = []
    for row, ac, bc in load(args.data / "cells.jsonl"):
        if row["region"] == "uv" and row["ell"] == 0:
            continue
        a = sum(v * x for v, x in zip(ac, c))
        b = sum(v * x for v, x in zip(bc, c))
        h = cost(a, b)
        totals[row["region"]] += h
        if row["region"] not in where or h > where[row["region"]][0]:
            where[row["region"]] = (h, row["cell"], row["ell"])
    for n, v in enumerate(json.loads((args.data / "threshold.json").read_text())):
        if n:
            corners.append(
                dec(
                    sum(x * R(t) for x, t in zip(c, v))
                    / ((R(9) / 4) ** n * math.comb(4 * n, 2 * n))
                )
            )
    report = dict(
        side=args.side,
        solver={
            k: point.get(k)
            for k in (
                "status",
                "iterations",
                "objective",
                "dual_objective",
                "primal_residual",
                "dual_residual",
                "precision_bits",
            )
        },
        coefficients=list(map(dec, c)),
        cell_estimates={k: dec(v) for k, v in totals.items()},
        largest_cell={k: [dec(h), i, l] for k, (h, i, l) in where.items()},
        threshold_spin0_allowance=dec(charge(th, w)),
        uv_spin0_allowance=dec(charge(uv, R(1))),
        threshold_normalized=corners,
        continuum_certified=False,
        impact_parameter_input=False,
    )
    strip = json.loads(args.strip.read_text())
    band = json.loads(args.uv.read_text())

    def lower(row):
        return sum(
            x * R(m) - abs(x) * R(r) for x, m, r in zip(c, row["mid"], row["rad"])
        )

    report["threshold_strip_margins"] = {row["ell"]: dec(lower(row)) for row in strip}
    report["threshold_allowance_through16"] = dec(
        charge(th, w)
        + sum(
            sum(abs(x) * v for x, v in zip(c, threshold_A(row["ell"])))
            for row in strip
            if row["ell"] <= 16
        )
    )
    report["spin18_20_threshold_allowance"] = dec(
        sum(
            sum(abs(x) * v for x, v in zip(c, threshold_A(row["ell"])))
            for row in strip
            if row["ell"] > 16
        )
    )
    report["uv_allowance_through20"] = dec(
        sum(
            R(row["weight"]) * positive(-lower(row))
            + sum(abs(x) * R(v) for x, v in zip(c, row["absA"]))
            for row in band
        )
    )
    report["uv_A_all_even_spins_above20"] = dec(
        sum(abs(x) * z for x, z in zip(c, uv_angular()))
    )
    report.pop("uv_spin0_allowance")
    vc, real, imag = edge_rows()
    val = sum(z * t for z, t in zip(c[ne:], real))
    alt = sum(z * t for z, t in zip(c[ne:], imag))
    report["finite_energy_spin_tie"] = {
        "v": dec(vc),
        "real_minus_abs_imag": dec(val - abs(alt)),
    }
    probe_stats = {}
    for label, pth in [("fit", args.probes), ("independent", args.checks)]:
        minima = None
        worst = None
        count = 0
        for row in read_probes(pth):
            v = list(map(R, row["b"]))
            y = sum(z * t for z, t in zip(c, v))
            scale = max(map(abs, reduced(v)))
            if minima is None or y / scale < minima[0]:
                minima = (y / scale, row["v"], row["ell"])
            if y < 0:
                count += 1
                raw = y * R(row["norm"])
                if worst is None or raw < worst[0]:
                    worst = (raw, row["v"], row["ell"])
        probe_stats[label] = dict(
            negative=count,
            normalized_min=[dec(minima[0]), minima[1], minima[2]],
            most_negative_B=(
                None if worst is None else [dec(worst[0]), worst[1], worst[2]]
            ),
        )
    report["extra_spin_probes"] = probe_stats
    smallest = None
    for row in read_probes(args.corner):
        t = lower(row)
        if smallest is None or t < smallest[0]:
            smallest = (t, row["v"], row["ell"])
    high_neg = 0
    worst = None
    for row in read_probes(args.inside_check):
        mid = list(map(R, row["b"]))
        scale = max(map(abs, reduced(mid)))
        rawscale = R(row["norm"])
        if row["ell"] <= 16 and scale * rawscale < R("1e7"):
            continue
        signed = sum(x * y for x, y in zip(c, mid))
        if signed < 0:
            high_neg += 1
            raw = signed * rawscale
            if worst is None or raw < worst[0]:
                worst = (raw, row["v"], row["ell"])
    report["within_cell_validation"] = {
        "negative_signs": high_neg,
        "worst_B": None if worst is None else [dec(worst[0]), worst[1], worst[2]],
    }
    report["corner_guard_min"] = [dec(smallest[0]), smallest[1], smallest[2]]
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "replay"])
    parser.add_argument("data", type=Path)
    parser.add_argument("side", type=int, choices=[-1, 1])
    parser.add_argument("output", type=Path)
    parser.add_argument("--inside", type=Path, default=Path("inside.jsonl"))
    parser.add_argument("--inside-check", type=Path, default=Path("inside-check.jsonl"))
    parser.add_argument("--corner", type=Path, default=Path("corner.jsonl"))
    parser.add_argument("--probes", type=Path, default=Path("probes.jsonl"))
    parser.add_argument("--checks", type=Path, default=Path("checks.jsonl"))
    parser.add_argument("--strip", type=Path, default=Path("strip.json"))
    parser.add_argument("--uv", type=Path, default=Path("uv.json"))
    parser.add_argument("--point", type=Path)
    parser.add_argument("--boxes", type=int, default=64)
    args = parser.parse_args()
    (build if args.action == "build" else replay)(args)

"""Independent pointwise spin-sum estimates beyond the optimized spin band."""

import argparse, json
from pathlib import Path
from multiprocessing import Pool
import spin_probes
from global_spectrum import R, Dc, dec, gauss, geometry, jacobi, waves, external, s0
from optimize import cost


def init(paths, order, nmax):
    global cs, limit
    limit = nmax
    cs = [list(map(R, json.loads(Path(p).read_text())["coefficients"])) for p in paths]
    spin_probes.prep(order)


def part(task):
    idx, l, h, k = task
    l, h = R(l), R(h)
    out = [[R(0), R(0)] for c in cs]
    bad = [None] * len(cs)
    nlist = list(range(11, limit + 1))
    for node, weight in gauss(k):
        beta = l + (h - l) * node
        q = (1 - beta * beta) / (1 + beta * beta / 2)
        sig = s0 / q
        delta = (1 - q) ** 2
        rows = spin_probes.spectrum(1 / q, limit, nlist)
        en = [252 * q**7 * (1 - q) ** 2 * j / sig for j in jacobi(q, Dc, 2, 6)]
        contact = [[R(0)] * len(nlist) for _ in cs]
        for ix, (t, w) in enumerate(spin_probes.model.theta):
            a = geometry(q, t)[1]
            r = (sig + 3 * a) / (sig - a) / delta
            pw = waves(r, R(1), limit)
            angular = spin_probes.model.ang[ix]
            for i, c in enumerate(cs):
                w0 = sum(z * en[p] * angular[j] for z, (p, j) in zip(c, external))
                for d, n in enumerate(nlist):
                    contact[i][d] += w0 * pw[n]
        for d, row in enumerate(rows):
            vals = list(map(R, row["b"]))
            norm = R(row["norm"])
            ell = row["ell"]
            for i, c in enumerate(cs):
                bv = norm * sum(x * y for x, y in zip(c, vals))
                av = contact[i][d]
                value = (2 * ell + 1) * 4 / (1 - beta * beta) ** 2 * cost(av, bv)
                out[i][0 if idx < 255 else 1] += (h - l) * weight * value
                if bv < 0 and (bad[i] is None or value > bad[i][0]):
                    bad[i] = (value, 1 / q, ell)
    return [list(map(dec, row)) for row in out], [
        None if w is None else [dec(w[0]), dec(w[1]), w[2]] for w in bad
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--order", type=int, default=48)
    p.add_argument("--cell", type=int, default=5)
    p.add_argument("--nmax", type=int, default=48)
    a = p.parse_args()
    tasks = [(k, dec(R(k) / 256), dec(R(k + 1) / 256), a.cell) for k in range(255)]
    cuts = [1 - R(1) / (256 * 2**k) for k in range(11)] + [R(1)]
    tasks.extend(
        (255 + j, dec(l), dec(h), a.cell + 2)
        for j, (l, h) in enumerate(zip(cuts, cuts[1:]))
    )
    out = [[R(0), R(0)] for _ in a.paths]
    w = [None] * len(a.paths)
    with Pool(a.workers, init, (a.paths, a.order, a.nmax)) as pool:
        for vals, bad in pool.imap_unordered(part, tasks):
            for i, row in enumerate(vals):
                for j, val in enumerate(row):
                    out[i][j] += R(val)
                if bad[i] and (w[i] is None or R(bad[i][0]) > R(w[i][0])):
                    w[i] = bad[i]
    a.output.write_text(
        json.dumps(
            [
                dict(
                    witness=f,
                    ell_range=[22, 2 * a.nmax],
                    energy_domain="entire cut, UV endpoint integrated in beta",
                    spin_below_UV=dec(o[0]),
                    uv=dec(o[1]),
                    worst_negative_B_cost_point=bad,
                )
                for f, o, bad in zip(a.paths, out, w)
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

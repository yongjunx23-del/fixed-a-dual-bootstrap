"""Independent high-spin probes, computed in the shifted-moment representation.
Only physical v and integer even spin index the rows. Normalize by the positive
value F(delta+scale); retain the scale for reproducing the physical spectrum.
"""

import json, argparse
from multiprocessing import Pool
from pathlib import Path
from flint import arb_mat
from global_spectrum import Dc, Dr, nl, nm
from global_spectrum import (
    R,
    Fields,
    s0,
    al,
    au,
    yl,
    yu,
    dec,
    external,
    local,
    geometry,
    jacobi,
    gauss,
)


def prep(order):
    global model
    model = Fields(order)


def spectrum(v, nmax, selected):
    q = 1 / v
    sig = s0 * v
    delta = (1 - q) ** 2
    scale = max(abs((sig + 3 * a) / (sig - a) - delta) for a in [al, au])
    scale = max(
        scale, abs(1 + 4 * yl / sig**3 - delta), abs(1 + 4 * yu / sig**3 - delta)
    )

    def shifted(a):
        return ((sig + 3 * a) / (sig - a) - delta) / scale

    def powers(x):
        vals = [R(1)]
        for i in range(nmax):
            vals.append(vals[-1] * x)
        return vals

    columns = []
    for w, a, xe in model.nodes:
        kern = (
            (2 * sig - 3 * a) * xe / (sig * (sig - w) * (sig**2 + sig * w + w**2 - xe))
        )
        columns.append([kern * p for p in powers(shifted(a))])
    ext = arb_mat(columns).transpose() * model.weights
    correction = (
        q / sig * ((1 - q).log() - q.log() - sum(w / (x - q) for x, w in model.xis))
    )
    contact = arb_mat(
        [powers(shifted(geometry(q, t)[1])) for t, w in model.theta]
    ).transpose() * arb_mat(model.ang)
    eng = [252 * q**6 * (1 - q) ** 2 * p for p in jacobi(q, Dc, 2, 6)]
    aa = arb_mat([powers(shifted(a)) for a, ws in model.aa]).transpose() * arb_mat(
        [[t / (sig - a) for t in ws] for a, ws in model.aa]
    )
    # Exact polynomial y moments even when n is larger than the angular order.
    ys = []
    ym = []
    for t, w in gauss((nmax + Dr + 2) // 2):
        ys.append(powers((1 + 4 * (yl + (yu - yl) * t) / sig**3 - delta) / scale))
        ym.append([w * z for z in jacobi(t, Dr, 0, 0)])
    yy = arb_mat(ys).transpose() * arb_mat(ym)
    # Orthogonality is exact for the affine y node, including displaced powers.
    for h in range(min(nmax + 1, Dr)):
        for j in range(h + 1, Dr + 1):
            yy[h, j] = 0
    one = (1 - delta) / scale
    cum = [R(0)] * nl
    ml = [[R(0)] * nl]
    for k in range(1, nmax + 1):
        f = [sum(aa[i, p] * yy[k - i - 1, j] for i in range(k)) for p, j in local]
        ml.append([(t / scale - 8 * z / scale**2) / sig**4 for t, z in zip(f, cum)])
        cum = [t + one * z for t, z in zip(f, cum)]
    moments = arb_mat(
        [
            [
                (ext[k, j] + correction * eng[p] * contact[k, l]) / R.pi()
                for j, (p, l) in enumerate(external)
            ]
            + [z / R.pi() for z in ml[k]]
            for k in range(nmax + 1)
        ]
    )
    weights = []
    norm = []
    for n in selected:
        co = [R(1)]
        for j in range(n):
            co.append(
                co[-1] * (n - j) * (n + R(1) / 2 + j) * scale / (delta * (j + 1) ** 2)
            )
        m = sum(co)
        norm.append(m)
        weights.append([z / m for z in co] + [R(0)] * (nmax - n))
    mat = arb_mat(weights) * moments
    return [
        dict(
            v=dec(v),
            ell=2 * n,
            norm=dec(norm[i]),
            b=[dec(mat[i, j]) for j in range(nm)],
        )
        for i, n in enumerate(selected)
    ]


def task(item):
    v, selected = item
    return spectrum(R(v), max(selected), selected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--order", type=int, default=48)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    tasks = []
    # A check uses midpoint-shifted velocities and extra odd/even spin pairs.
    for k in range(1, 255):
        b = (R(k) + (R("0.37") if args.check else R("0.5"))) / 256
        v = (1 + b * b / 2) / (1 - b * b)
        s = [9, 10]
        if k % 4 == (1 if args.check else 0):
            s += list(range(11, 31)) + (
                [39, 40, 51, 52, 63, 64] if args.check else [31, 32, 39, 40, 47, 48]
            )
        tasks.append((dec(v), s))
    for k in range(15):
        v = R(64) * 2 ** (R(k) / 2 + (R("0.27") if args.check else 0))
        s = [11, 12, 15, 16, 23, 24, 31, 32, 47, 48, 63, 64, 95, 96]
        tasks.append((dec(v), s))
    with Pool(args.workers, prep, (args.order,)) as pool, args.output.open("w") as f:
        for rows in pool.imap(task, tasks):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()

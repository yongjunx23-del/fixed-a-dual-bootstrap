"""Enclosures for near-threshold high spins from rational a- and y-moments.
B is scaled by delta^n/(p_2n M^n), M=r_(a_U); the external contribution
is bounded analytically. All bounds apply on the supplied v interval.
"""

import argparse, json, math
from pathlib import Path
from flint import arb_poly as Poly
from global_spectrum import Dc, Dr, ne, nl
from global_spectrum import R, s0, al, au, local, external, dec, leg_coefficients
from endpoint_costs import ball, polynomial, max_jacobi


def corner(v, nset):
    aL = al + R(0, "1e-65")
    width = au - aL
    sig = v * s0
    M = (sig + 3 * au) / (sig - au)
    d = 3 / M
    e = (v - 1) / v
    delta = e**2
    li = (sig + 3 * aL) / (sig - aL) / M
    tl, t1 = li + d, 1 + d
    x = Poly([0, 1])
    ap = [
        polynomial(j, 0, 0, (sig - aL) / width - (4 * sig / (M * width)) * x)
        for j in range(Dr + 1)
    ]
    yc = (v - 1) * (v * v + v + 1) / (v**3 * M)
    yr = 9 / (v**3 * M)
    ylo = yc - yr
    yhi = yc + yr
    yp = [polynomial(j, 0, 0, (1 + (x - yc) * (1 / yr)) * R("0.5")) for j in range(Dr + 1)]
    A = []
    Y = []
    rec = [1 - li, (t1 / tl).log()] + [
        (t1 ** (1 - h) - tl ** (1 - h)) / (1 - h) for h in range(2, Dr + 2)
    ]
    nmax = max(nset)
    for j in range(nmax + 1):
        A.append(
            [sum(p[h] * rec[h + 1] for h in range(p.degree() + 1)) / width for p in ap]
        )
        Y.append(
            [
                (
                    sum(
                        p[h] * (yhi ** (j + h + 1) - ylo ** (j + h + 1)) / (j + h + 1)
                        for h in range(p.degree() + 1)
                    )
                    / (2 * yr)
                    if j >= k
                    else R(0)
                )
                for k, p in enumerate(yp)
            ]
        )
        rec = [(1 - li ** (j + 2)) / (j + 2)] + [
            rec[h - 1] - d * rec[h] for h in range(1, Dr + 2)
        ]
    tab = [[R(0)] * nl]
    cum = [R(0)] * nl
    for h in range(1, nmax + 1):
        f = [sum(A[i][p] * Y[h - i - 1][j] for i in range(h)) for p, j in local]
        tab.append([(z / M - 8 * c / M**2) / (R.pi() * sig**4) for z, c in zip(f, cum)])
        cum = [z + c / M for z, c in zip(f, cum)]
    for n in nset:
        pol = leg_coefficients(n)
        co = [a / pol[-1] * (delta / M) ** (n - h) for h, a in enumerate(pol)]
        vals = [sum(a * vals[j] for a, vals in zip(co, tab)) for j in range(nl)]
        # At these energies |r_ext|<=3, |d r_ext/d xi|<=300.
        f = sum(abs(z) * (3 / M) ** h for h, z in enumerate(co)).abs_upper()
        hi = max(R("1e-70"), e.upper())
        # e^2 |log e| increases for e<exp(-1/2), throughout the chosen range.
        pref = (
            R(13) / 2
            + R(63) / 2 * hi
            + 252 * hi**2 * (7 + 2 * Dc - hi.log() - (1 - hi).log() + 100 * n)
        ) / (R.pi() * s0)
        ext = [
            pref * f * max_jacobi(k, 2, 6) * max_jacobi(j, 2, 2) for k, j in external
        ]
        yield dict(
            ell=2 * n,
            mid=[dec(R(0))] * ne + [dec(z.mid()) for z in vals],
            rad=[dec(z.upper() + R("1e-70")) for z in ext]
            + [dec(z.rad().upper() + R("1e-70")) for z in vals],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--cells", type=int, default=120)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    from multiprocessing import Pool

    with Pool(a.workers) as pool, a.output.open("w") as f:
        for rows in pool.imap(work, [(i, a.cells) for i in range(a.cells)]):
            for row in rows:
                f.write(json.dumps(row) + "\n")


def work(task):
    i, N = task
    # Narrow, fixed-width subintervals at a logarithmic sequence of offsets.
    # Only these intervals are covered; the gaps are tested independently.
    h = R(10) ** (-5 + R(4) * i / (N - 1))
    v = 1 + h
    w = min(R("1e-11"), h * R("1e-8"))
    return [
        dict(v=dec(v), halfwidth=dec(w), **row)
        for row in corner(
            R(v, w), list(range(20, 129)) + [151, 152, 191, 192, 255, 256]
        )
    ]


if __name__ == "__main__":
    main()

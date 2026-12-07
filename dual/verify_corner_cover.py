"""Validated Chebyshev cover of closed near-threshold energy panels at finite spins.
Locality is analytic in v near threshold. The external PV is bounded on
the real panel, separately from interpolation of the locality functional.
"""

import argparse, json
from pathlib import Path
from multiprocessing import Pool
from global_spectrum import Dc, ne
from global_spectrum import R, al, au, s0, leg_coefficients, dec, external
from endpoint_costs import max_jacobi
from corner import corner


def prepare(paths):
    global coefficients, ext_norm
    coefficients = [
        list(map(R, json.loads(Path(p).read_text())["coefficients"])) for p in paths
    ]
    ext_norm = [
        sum(
            abs(z) * max_jacobi(k, 2, 6) * max_jacobi(j, 2, 2)
            for z, (k, j) in zip(c, external)
        )
        for c in coefficients
    ]


def cover(spec):
    left, right, nset = spec
    left, right = R(left), R(right)
    center = (left + right) / 2
    hw = (right - left) / 2
    # On the Bernstein ellipse rho=8, |v-center| < 4.1*hw.
    rho = R(8)
    radius = hw * R("4.1")
    sigma = s0 * center
    siglo = s0 * (center - radius)
    M = (sigma + 3 * au) / (sigma - au)
    invM = (center - R(2) / 3 + radius) / (center + 2 - radius)
    # r_a(center) and r_y(center) lie between -M and M here.
    # |d r_a/dv|<=30, |d r_y/dv|<=31 on these complex discs.
    K = max(R(1), (M + 32 * radius) * invM)
    zeta = ((center - 1 + radius) / (center - radius)) ** 2 * invM
    pref = 1 / (R.pi() * siglo**4 * (siglo - au))
    hmax = (right - 1) / right
    realM = (s0 * right + 3 * au) / (s0 * right - au)
    Q = 16
    angles = [R.pi() * (j + R("0.5")) / Q for j in range(Q)]
    samples = [list(corner(center + hw * angle.cos(), nset)) for angle in angles]
    out = []
    for j, n in enumerate(nset):
        pol = leg_coefficients(n)
        f = R(0)
        major = R(0)
        for k, z in enumerate(pol):
            part = abs(z / pol[-1])
            f += part * (hmax**2 / realM) ** (n - k) * (3 / realM) ** k
            d = k * invM * K ** max(0, k - 1) + 4 * k * (k - 1) * invM**2 * K ** max(
                0, k - 2
            )
            major += part * zeta ** (n - k) * d
        # Degree Q-1 Chebyshev interpolation with Gauss roots: coefficient
        # decay <=2H*rho^-k and aliasing give error <=4H*rho^(1-Q)/(rho-1).
        rem = 4 * pref * major * rho ** (1 - Q) / (rho - 1)
        ext = (
            f
            * (
                R(13) / 2
                + R(63) / 2 * hmax
                + 252 * hmax**2 * (7 + 2 * Dc - hmax.log() - (1 - hmax).log() + 100 * n)
            )
            / (R.pi() * s0)
        )
        for index, c in enumerate(coefficients):
            vals = [
                sum(
                    z * R(m, e)
                    for z, m, e in zip(c[ne:], rows[j]["mid"][ne:], rows[j]["rad"][ne:])
                )
                for rows in samples
            ]
            coeff = [
                sum(y * (k * t).cos() for y, t in zip(vals, angles))
                * (1 if k == 0 else 2)
                / Q
                for k in range(Q)
            ]
            eb = ext * ext_norm[index]
            mn = (
                coeff[0]
                - sum(abs(y) for y in coeff[1:])
                - rem * sum(abs(y) for y in c[ne:])
                - eb
            ).lower()
            upper = min((y + eb).upper() for y in vals)
            out.append(
                dict(
                    side=index,
                    ell=2 * n,
                    lo=dec(left),
                    hi=dec(right),
                    lower=dec(mn),
                    sample_upper=dec(upper),
                )
            )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs=2)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    grid = [1 + R(i) / 4000 for i in range(41)]
    ns = list(range(20, 97)) + [127, 128, 151, 152, 191, 192, 255, 256]
    tasks = [(dec(l), dec(h), ns) for l, h in zip(grid, grid[1:])]
    with Pool(a.workers, prepare, (a.paths,)) as pool:
        result = [r for rows in pool.imap(cover, tasks) for r in rows]
    a.output.write_text(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()

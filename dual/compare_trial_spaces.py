"""Matched disk-cost quadrature for the archived panel and global polynomial witnesses."""

import argparse, json, math
from multiprocessing import Pool
from pathlib import Path
from flint import arb_mat
from global_spectrum import Fields, R, dec, gauss
from panel_witness import PanelWitness
from frozen_spectrum import FrozenSpectrum
from optimize import cost


def init(archive, current, order, spin):
    global panels, global_weights, n
    n = spin // 2
    panels = [PanelWitness(x, order, n) for x in archive]
    cs = arb_mat([list(map(R, r["coefficients"])) for r in current]).transpose()
    global_weights = FrozenSpectrum(Fields(order), cs, n)


def panel(task):
    idx, l, h, k = task
    l = R(l)
    h = R(h)
    sums = [[R(0)] * 11 for _ in range(6)]
    for x, w in gauss(k):
        beta = l + x * (h - l)
        a, b = global_weights.evaluate(beta)
        for i, old in enumerate(panels):
            pa, pb = old.evaluate(beta)
            for j in range(n + 1):
                region = 3 if idx == 3 else 2 if j > 16 else idx
                scale = w * (h - l) * 4 * (4 * j + 1) / (1 - beta**2) ** 2
                spectral_v = (1 + beta**2 / 2) / (1 - beta**2)
                energy_bin = 7 + (
                    0
                    if spectral_v < 2
                    else 1 if spectral_v < 5 else 2 if spectral_v < 32 else 3
                )
                spin_bin = 4 + (0 if j == 0 else 1 if j <= 2 else 2)
                for m, (A, B) in enumerate(
                    [
                        (pa[j, 0], pb[j, 0]),
                        ((pa[j, 0] + a[j, i]) / 2, (pb[j, 0] + b[j, i]) / 2),
                        (a[j, i], b[j, i]),
                    ]
                ):
                    val = scale * cost(A, B)
                    for bidx in (region, energy_bin, spin_bin):
                        sums[3 * i + m][bidx] += val
    return [[dec(z) for z in row] for row in sums]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("oldlo", type=Path)
    p.add_argument("oldhi", type=Path)
    p.add_argument("newlo", type=Path)
    p.add_argument("newhi", type=Path)
    p.add_argument("--angular", type=int, required=True)
    p.add_argument("--energy", type=int, required=True)
    p.add_argument("--spin", type=int, required=True)
    p.add_argument("--panels", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    archive = [json.loads(f.read_text()) for f in (a.oldlo, a.oldhi)]
    globalw = [json.loads(f.read_text()) for f in (a.newlo, a.newhi)]

    def beta(v):
        return ((v - 1) / (v + R(1) / 2)).sqrt()

    def v(b):
        return (1 + b**2 / 2) / (1 - b**2)

    start = v(R(3) / 4)
    uv = v(R(255) / 256)
    cuts = [R(k) / 256 for k in range(193)]
    for lo, hi in [(start, uv), (uv, uv * 256)]:
        length = (hi / lo).log()
        count = math.ceil(float(length / R(2).log()) * a.panels)
        cuts += [beta(lo * (length * k / count).exp()) for k in range(1, count + 1)]
    cuts.extend([1 - (1 - beta(uv * 256)) / 2**k for k in range(1, 6)] + [R(1)])
    for d in archive:
        for cen, h, k in d["energy_modes"]:
            if not k:
                lo, hi = R(cen) - R(h), R(cen) + R(h)
                if lo > 1 + R("1e-50"):
                    cuts.append(beta(lo))
                cuts.append(beta(hi))
    good = []
    for z in sorted(cuts, key=float):
        if not good or z - good[-1] > R("1e-45"):
            good.append(z)
    tasks = [
        (
            1 if (l + h) / 2 < R(1) / 256 else 3 if (l + h) / 2 > R(255) / 256 else 0,
            dec(l),
            dec(h),
            a.energy,
        )
        for l, h in zip(good, good[1:])
    ]
    sums = [[R(0)] * 11 for _ in range(6)]
    with Pool(48, init, (archive, globalw, a.angular, a.spin)) as pool:
        for rows in pool.imap_unordered(panel, tasks):
            for i, row in enumerate(rows):
                for j, z in enumerate(row):
                    sums[i][j] += R(z)
    a.output.write_text(
        json.dumps(
            dict(
                angular=a.angular,
                energy=a.energy,
                panels_per_octave=a.panels,
                spin=a.spin,
                common_region_cutoff=32,
                current=[str(a.newlo), str(a.newhi)],
                old=[d["source"] for d in archive],
                results=[
                    dict(
                        side=side,
                        trial=trial,
                        total=dec(sum(row[:4])),
                        by_spin={
                            s: dec(z)
                            for s, z in zip(["ell0", "ell2_4", "ell6plus"], row[4:7])
                        },
                        by_v={
                            s: dec(z)
                            for s, z in zip(["1_2", "2_5", "5_32", "32plus"], row[7:11])
                        },
                        regions={
                            s: dec(z)
                            for s, z in zip(["finite", "threshold", "spin", "uv"], row)
                        },
                    )
                    for row, (side, trial) in zip(
                        sums,
                        [
                            (s, t)
                            for s in ["lower", "upper"]
                            for t in ["archived", "half_mixture", "global"]
                        ],
                    )
                ],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Evaluate archived compact-panel witnesses directly in the present disk functional."""

import argparse, json
from pathlib import Path
from flint import arb_mat
from global_spectrum import R, dec, gauss, s0, waves
from frozen_spectrum import powers


def export_archive(folder, side, round_id, out):
    info = json.loads((folder / "summary.json").read_text())
    audit = json.loads(
        (folder / f"round-{round_id:02d}" / side / "audit.json").read_text()
    )
    if info.get("infinite_cap") or info.get("fill_energy_gap"):
        raise ValueError("only separated compact panels")
    modes = info["external_modes"]
    ne = len(modes)
    coeff = list(map(R, audit["coefficients"]))
    plain = [R(0)] * ne
    for c, t in zip(coeff, info["external_transform"]):
        for i, z in enumerate(t):
            plain[i] += c * R(z)
    data = {
        k: info[k]
        for k in (
            "basis",
            "external_modes",
            "energy_modes",
            "cap_breaks",
            "cap_fraction",
            "cap_alpha_limit",
            "locality_cells",
            "locality_modes",
        )
    }
    data.update(
        external_coefficients=list(map(dec, plain)),
        local_coefficients=list(map(dec, coeff[ne:])),
        source=folder.name,
        side=side,
        round=round_id,
        L=32,
    )
    out.write_text(json.dumps(data))


class PanelWitness:
    def __init__(self, info, quad, n, check_mass=True):
        self.n = n
        self.info = info
        self.theta = gauss(quad)
        self.Q = quad
        d, dr = info["basis"]
        self.d = d
        self.dr = dr
        caps = list(map(R, info["cap_breaks"]))
        self.limit = R(info["cap_alpha_limit"])
        self.frac = R(info["cap_fraction"])
        energy = [(R(b), R(h), int(k)) for b, h, k in info["energy_modes"]]
        self.panels = []
        for center, half, k in energy:
            if k == 0:
                self.panels.append(
                    (center, half, center > caps[0], arb_mat(d + 1, d // 2 + 1))
                )
        self.fullrows = [
            [w * t.legendre_p(j) for j in range(0, d + 1, 2)] for t, w in self.theta
        ]
        self.caprows = [
            [
                w * 30 * t**2 * (1 - t) ** 2 * (1 - 2 * t).jacobi_p(j // 2, 2, 2)
                for j in range(0, d + 1, 2)
            ]
            for t, w in self.theta
        ]
        for z, (k, j) in zip(info["external_coefficients"], info["external_modes"]):
            self.panels[k // (d + 1)][3][energy[k][2], j // 2] = R(z)
        self.nodes = []
        self.quads = []
        for center, half, cap, c in self.panels:
            xs = []
            for t, wgt in gauss(quad):
                angle = R.pi() * t
                w = center - half * angle.cos()
                dw = wgt * half * R.pi() * angle.sin()
                E = [
                    2 * ((k + 1) * (R.pi() - angle)).sin() / (R.pi() * half)
                    for k in range(d + 1)
                ]
                xs.append((w, [dw * x for x in E]))
                W = (
                    arb_mat([E])
                    * c
                    * arb_mat(self.caprows if cap else self.fullrows).transpose()
                )
                for j, alpha in enumerate(self.alpha(w, cap)):
                    self.nodes.append((w, alpha, w**3 / (w + alpha), dw * W[0, j]))
            self.quads.append(xs)
        ax, yx = [list(map(R, a)) for a in info["locality_cells"]]
        self.locs = []
        cells = {}
        for z, (i, j, k, l) in zip(info["local_coefficients"], info["locality_modes"]):
            m = cells.setdefault((i, j), arb_mat(dr + 1, dr + 1))
            m[k, l] = R(z) * R((2 * k + 1) * (2 * l + 1)).sqrt()
        for (i, j), c in cells.items():
            grid = gauss(quad)
            yg = gauss((n + dr + 2) // 2)
            A = [ax[i] + (ax[i + 1] - ax[i]) * t for t, w in grid]
            Y = [yx[j] + (yx[j + 1] - yx[j]) * t for t, w in yg]
            aw = arb_mat(
                [
                    [w * (1 - 2 * t).legendre_p(k) for k in range(dr + 1)]
                    for t, w in grid
                ]
            )
            yw = arb_mat(
                [[w * (1 - 2 * t).legendre_p(k) for k in range(dr + 1)] for t, w in yg]
            )
            self.locs.append((A, Y, aw * c, yw))
        self.ones = arb_mat([[1] * len(self.nodes)])
        self.mass = sum(w for _, _, _, w in self.nodes)
        if check_mass and abs(self.mass - (1 if info["side"] == "hi" else -1)) > R("1e-20"):
            raise ValueError("external normalization " + str(self.mass))

    def alpha(self, w, cap):
        if cap:
            fw = w * (2 * w - 1) / (4 * w * w - 2 * w + 1)
            return [fw + (self.limit - fw) * self.frac * t for t, wt in self.theta]
        return [
            w * (w * w - ((w - 1) * t) ** 2) / (3 * w * w + ((w - 1) * t) ** 2)
            for t, wt in self.theta
        ]

    def evaluate(self, beta):
        v = (1 + beta**2 / 2) / (1 - beta**2)
        delta = (1 - 1 / v) ** 2
        n = self.n

        def r(a):
            return (v - 3 * a) / (v + a)

        # Choose a positive scaling whose product with the inverse transform cancels exactly.
        scale = max(
            abs(r(R("-.6665")) - delta),
            abs(r(R(5)) - delta),
            abs(1 + 8 / v**3 - delta),
            abs(1 - 8 / v**3 - delta),
        )

        def u(a):
            return (r(a) - delta) / scale

        ext = arb_mat(
            [
                [
                    w
                    * (2 * v + 3 * a)
                    * xe
                    / (v * (v - s) * (v * v + v * s + s * s - xe))
                    * z
                    for z in powers(u(a), n)
                ]
                for s, a, xe, w in self.nodes
            ]
        )
        contract = self.ones * ext
        m = [contract[0, h] for h in range(n + 1)]
        A = [R(0)] * (n + 1)
        for (center, half, cap, c), grid in zip(self.panels, self.quads):
            t = (v - center) / half
            if abs(t) > R("1.35"):
                continue
            E = [R(0)] * (self.d + 1)
            if abs(t) < 1:
                theta = t.acos()
                H = [2 * ((k + 1) * theta).cos() / half for k in range(self.d + 1)]
                E = [
                    2 * ((k + 1) * theta).sin() / (R.pi() * half)
                    for k in range(self.d + 1)
                ]
            else:
                z = 1 / (t + (1 if t > 0 else -1) * (t * t - 1).sqrt())
                H = [2 * z ** (k + 1) / half for k in range(self.d + 1)]
            for w, ed in grid:
                for k, ew in enumerate(ed):
                    H[k] -= ew / (v - w)
            angular = arb_mat(self.caprows if cap else self.fullrows)
            wcorr = angular * c.transpose() * arb_mat([H]).transpose()
            alpha = self.alpha(v, cap)
            corr = arb_mat([powers(u(a), n) for a in alpha]).transpose() * wcorr
            for h in range(n + 1):
                m[h] += corr[h, 0]
            if abs(t) < 1:
                vals = arb_mat([E]) * c
                if not cap:
                    for j in range(min(n, self.d // 2) + 1):
                        A[j] += vals[0, j] / (4 * j + 1)
                else:
                    wa = angular * vals.transpose()
                    pw = (
                        arb_mat(
                            [waves(r(a) / delta, R(1), n) for a in alpha]
                        ).transpose()
                        * wa
                    )
                    for j in range(n + 1):
                        A[j] += pw[j, 0]
        for ax, yx, ac, yw in self.locs:
            am = (
                arb_mat(
                    [[z / (v + a) for z in powers(u(a), n)] for a in ax]
                ).transpose()
                * ac
            )
            ym = (
                arb_mat(
                    [powers((1 - 4 * y / v**3 - delta) / scale, n) for y in yx]
                ).transpose()
                * yw
            )
            for h in range(min(n + 1, self.dr)):
                for j in range(h + 1, self.dr + 1):
                    ym[h, j] = 0
            conv = am * ym.transpose()
            cum = R(0)
            for h in range(1, n + 1):
                f = sum(conv[i, h - 1 - i] for i in range(h))
                m[h] += (f / scale - 8 * cum / scale**2) / v**4
                cum = f + (1 - delta) * cum / scale
        B = []
        for j in range(n + 1):
            c = R(1)
            z = m[0]
            for k in range(j):
                c *= (j - k) * (j + R(1) / 2 + k) * scale / (delta * (k + 1) ** 2)
                z += c * m[k + 1]
            B.append(z / (R.pi() * s0))
        return arb_mat([[a / s0] for a in A]), arb_mat([[z] for z in B])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("side", choices=["lo", "hi"])
    p.add_argument("round", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    export_archive(a.folder, a.side, a.round, a.out)

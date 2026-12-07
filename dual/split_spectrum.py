"""Physical A and scaled B on both charts, including inherited compact modes."""

from flint import arb_mat, arb_poly
from global_spectrum import R, gauss, jacobi, s0, al, au, yl, yu
from nested_smearing import columns, geometry, cap_geometry
from endpoint_costs import polynomial


def waves(r, d, n):
    # A midpoint recurrence is used only for numerical quadrature. Long
    # interval recurrences overestimate their dependency near z=1.
    r, d = r.mid(), d.mid()
    prev, value = R(0), R(1)
    result = [value]
    for ell in range(2 * n):
        prev, value = (
            value,
            (
                ((2 * ell + 1) * (r if ell % 2 else 1) * value - ell * d * prev)
                / (ell + 1)
            ).mid(),
        )
        if ell % 2:
            result.append(value)
    return result


class ExternalChart:
    def __init__(self, kind, patch, level, order):
        self.kind, self.patch, self.level = kind, patch, level
        panels, meta = geometry()
        self.limit, self.frac = R(meta["cap_alpha_limit"]), R(meta["cap_fraction"])
        self.wb = -3 * al / s0
        self.d = 2 * level
        self.compact = kind == "panel_W"
        self.full = kind == "full_W" or (self.compact and patch < 3)
        self.ab = (R(1), self.wb) if self.full else (self.wb, None)
        if self.compact:
            self.center, self.half = map(R, panels[patch])
            self.ab = self.center - self.half, self.center + self.half
        self.grid = gauss(order)
        self.angular = arb_mat(
            [[wt * z for z in self.angles(x)] for x, wt in self.grid]
        )
        self.energy = []
        self.nodes = []
        for x, wt in self.grid:
            if self.compact:
                theta = R.pi() * x
                w = self.center - self.half * theta.cos()
                E = [
                    2 * wt * theta.sin() * ((k + 1) * (R.pi() - theta)).sin()
                    for k in range(self.d + 1)
                ]
            elif self.full:
                w = 1 + (self.wb - 1) * x * x
                E = [2 * wt * x * z for z in jacobi(x, self.d, 0, 1)]
            else:
                u = 1 - x * x
                w = self.wb / u
                E = [14 * wt * x * u**6 * z for z in jacobi(u, self.d, 0, 6)]
            self.energy.append((w, E))
            self.nodes.append([(a, w**3 / (w + a)) for a in self.alpha(w)])
        self.en = arb_mat([E for w, E in self.energy])
        self.poly = (
            [
                polynomial(k, 0, 1 if self.full else 6, arb_poly([0, 1]))
                for k in range(self.d + 1)
            ]
            if not self.compact
            else []
        )

    def angles(self, x):
        if self.full:
            return [x.legendre_p(2 * j) for j in range(self.level + 1)]
        if self.compact:
            return [
                30 * x * x * (1 - x) ** 2 * (1 - 2 * x).jacobi_p(j, 2, 2)
                for j in range(self.level + 1)
            ]
        return [2 * x * z for z in jacobi(x, self.level, 0, 1)]

    def alpha(self, w):
        if self.compact and not self.full:
            f = w * (2 * w - 1) / (4 * w * w - 2 * w + 1)
            return [f + self.frac * (self.limit - f) * x for x, _ in self.grid]
        if self.full:
            cs, d = R(0), R(1)
        else:
            cs, d = cap_geometry(R(4) / 3 + s0 * w)
        # Write 1-g*z^2 as 1-g + g*(1-z)*(1+z) for large w.
        g = (1 - 1 / w) ** 2
        out = []
        for x, _ in self.grid:
            dz = d * (1 - x)
            z = 1 - dz
            out.append(w * ((2 - 1 / w) / w + g * dz * (1 + z)) / (3 + g * z * z))
        return out

    def energy_contact(self, v):
        d = self.d
        e = [R(0)] * (d + 1)
        if self.compact:
            t = (v - self.center) / self.half
            if abs(t) > R("1.35"):
                return None, e
            if abs(t) < 1:
                th = t.acos()
                h = [2 * ((k + 1) * th).cos() / self.half for k in range(d + 1)]
                e = [
                    2 * ((k + 1) * th).sin() / (R.pi() * self.half)
                    for k in range(d + 1)
                ]
            else:
                r = 1 / (t + (1 if t > 0 else -1) * (t * t - 1).sqrt())
                h = [2 * r ** (k + 1) / self.half for k in range(d + 1)]
        elif self.full:
            y = (v - 1) / (self.wb - 1)
            if y > R("1.35"):
                return None, e
            t = y.sqrt()
            m = [abs((1 + t) / (1 - t)).log() / (2 * t), abs(y / (1 - y)).log() / 2]
            for k in range(2, d + 2):
                m.append(y * m[k - 2] - R(1) / (k - 1))
            h = [
                2 * sum(p[j] * m[j + 1] for j in range(p.degree() + 1)) / (self.wb - 1)
                for p in self.poly
            ]
            if y < 1:
                e = [z / (self.wb - 1) for z in jacobi(t, d, 0, 1)]
        else:
            u = self.wb / v
            if u > R("1.35"):
                return None, e
            m = [abs((1 - u) / u).log()]
            for k in range(1, d + 8):
                m.append(R(1) / k + u * m[-1])
            h = [
                7 / v * sum(p[j] * m[j + 7] for j in range(p.degree() + 1))
                for p in self.poly
            ]
            if u < 1:
                e = [7 * u**7 / v * z for z in jacobi(u, d, 0, 6)]
        pole = arb_mat([[1 / (v - w) for w, E in self.energy]]) * self.en
        return [z - pole[0, k] for k, z in enumerate(h)], e

    def rows(self, v, indices, delta, M, refs):
        n = max(indices)
        nj = self.level + 1
        proj = []
        for (w, E), nodes in zip(self.energy, self.nodes):
            wt = []
            for a, xe in nodes:
                r = (v - 3 * a) / (v + a)
                k = (2 * v + 3 * a) * xe / (v * (v - w) * (v * v + v * w + w * w - xe))
                f = waves(r / M, delta / M, n)
                wt.append([k * f[i] for i in indices])
            block = arb_mat(wt).transpose() * self.angular
            proj.append([block[h, j] for h in range(len(indices)) for j in range(nj)])
        fields = arb_mat(proj).transpose() * self.en
        a0 = [R(0)] * (self.d + 1)
        pole = None
        if v != 1:
            pole, a0 = self.energy_contact(v)
        ang = arb_mat(len(indices), nj)
        corrected = arb_mat(len(indices), nj)
        if pole is not None:
            if self.full:
                for h, i in enumerate(indices):
                    if i < nj:
                        ang[h, i] = R(1) / (4 * i + 1)
                        corrected[h, i] = (delta / M) ** i * ang[h, i]
            else:
                contact = max(v, self.wb) if not self.compact else v
                # Cap chart continued from its edge on the low-energy side.
                roots = self.alpha(contact)
                vals = [waves((v - 3 * a) / ((v + a) * M), delta / M, n) for a in roots]
                corrected = (
                    arb_mat([[f[i] for i in indices] for f in vals]).transpose()
                    * self.angular
                )
                if any(z != 0 for z in a0):
                    # Direct A wave has a real physical angle. Do not divide a tiny
                    # spectral scale out of a continued wave.
                    vals = [
                        waves((v - 3 * a) / ((v + a) * delta), R(1), n) for a in roots
                    ]
                    ang = (
                        arb_mat([[f[i] for i in indices] for f in vals]).transpose()
                        * self.angular
                    )
        return [
            [
                (
                    a0[k] * ang[h, j] / s0,
                    (
                        fields[h * nj + j, k]
                        + (pole[k] * corrected[h, j] if pole is not None else 0)
                    )
                    / (refs[h] * R.pi() * s0),
                )
                for k, j in self.kj
            ]
            for h, i in enumerate(indices)
        ]


class SplitFields:
    def __init__(self, level, order, *, full_window_only=False):
        self.level = level
        self.order = order
        self.keys = columns(level)
        self.charts = []
        self.locs = []
        for kind, p in [("full_W", 0), ("cap_W", 0)] + [
            ("panel_W", i) for i in range(6)
        ]:
            if full_window_only and (kind == "cap_W" or (kind == "panel_W" and p >= 3)):
                continue
            ch = ExternalChart(kind, p, level, order)
            ids = [i for i, c in enumerate(self.keys) if c[:2] == (kind, p)]
            ch.kj = [self.keys[i][2:] for i in ids]
            self.charts.append((ch, ids))
        ap, yp = geometry()[1]["locality_cells"]
        for cell in range(-1, 3):
            if cell < 0:
                a, b = -au / s0, -al / s0
                y, z = -yu / s0**3, -yl / s0**3
                factor = 1 / s0**4
                family = ("global_Lambda", 0)
            else:
                a, b = map(R, ap[cell : cell + 2])
                y, z = map(R, yp[1:3])
                factor = R(1)
                family = ("cell_Lambda", cell)
            ids = [i for i, c in enumerate(self.keys) if c[:2] == family]
            self.locs.append((a, b, y, z, factor, cell, ids))
        self.local_cache = {}

    def local_rule(self, order):
        if order not in self.local_cache:
            self.local_cache[order] = arb_mat(
                [
                    [w * (1 - 2 * t).legendre_p(j) for j in range(self.level + 1)]
                    for t, w in gauss(order)
                ]
            )
        return self.local_cache[order]

    def locality(self, v, inds, delta, M, refs):
        n = max(inds)
        q = self.order + (self.order % 2)
        level = self.level
        # The y rule integrates polynomials of degree n-1+level exactly.
        qy = max(q, (n + level + 2) // 2)
        qy += qy % 2
        aw = self.local_rule(q)
        yw = self.local_rule(qy)
        result = []
        one = waves(1 / M, delta / M, n)
        for lo, hi, y0, y1, fac, cell, ids in self.locs:
            aa = [lo + (hi - lo) * t for t, w in gauss(q)]
            ys = [1 - 4 * (y0 + (y1 - y0) * t) / v**3 for t, w in gauss(qy)]
            xs = [(v - 3 * a) / (v + a) for a in aa]
            # Split the two divided differences at the distinct Gauss nodes.
            # Exact confluent points are avoided by the even y rule on each cell.
            mat = arb_mat(
                [
                    [(1 - 8 / (x - 1)) / ((x - y) * (v + a)) for y in ys]
                    for a, x in zip(aa, xs)
                ]
            )
            ca = mat * yw
            cb = aw.transpose() * mat
            c0 = [
                sum(
                    aw[i, p] * 8 / ((x - 1) * (v + a))
                    for i, (x, a) in enumerate(zip(xs, aa))
                )
                for p in range(level + 1)
            ]
            bx = arb_mat(
                [[f[i] for i in inds] for f in (waves(x / M, delta / M, n) for x in xs)]
            ).transpose()
            by = arb_mat(
                [[f[i] for i in inds] for f in (waves(y / M, delta / M, n) for y in ys)]
            ).transpose()
            deriv = (
                arb_mat(
                    [
                        [(by[h, j] - one[i]) / (y - 1) for j, y in enumerate(ys)]
                        for h, i in enumerate(inds)
                    ]
                )
                * yw
            )
            pairs = [self.keys[k][2:] for k in ids]
            Xa = arb_mat([[aw[i, p] * ca[i, k] for p, k in pairs] for i in range(q)])
            Ya = arb_mat([[yw[i, k] * cb[p, i] for p, k in pairs] for i in range(qy)])
            sums = bx * Xa - by * Ya
            vals = []
            for h, i in enumerate(inds):
                vals.append(
                    [
                        (
                            (sums[h, j] + c0[p] * deriv[h, k])
                            * fac
                            * (R((2 * p + 1) * (2 * k + 1)).sqrt() if cell >= 0 else 1)
                            / (R.pi() * s0 * v**4 * refs[h])
                            if i > k
                            else R(0)
                        )
                        for j, (p, k) in enumerate(pairs)
                    ]
                )
            result.append((ids, vals))
        return result

    def rows(self, v, inds):
        v = R(v)
        delta = (1 - 1 / v) ** 2
        M = max(
            (v + 3 * au / s0) / (v - au / s0),
            1 + 4 * yu / (s0**3 * v**3),
            delta - (1 + 4 * yl / (s0**3 * v**3)),
            delta - (v + 3 * al / s0) / (v - al / s0),
        )
        ref = waves(R(1), delta / M, max(inds))
        refs = [ref[i] for i in inds]
        result = [([R(0)] * len(self.keys), [R(0)] * len(self.keys)) for i in inds]
        for ch, ids in self.charts:
            vals = ch.rows(v, inds, delta, M, refs)
            for (a, b), row in zip(result, vals):
                for j, (ac, bc) in zip(ids, row):
                    a[j] = ac
                    b[j] = bc
        for ids, vals in self.locality(v, inds, delta, M, refs):
            for (a, b), row in zip(result, vals):
                for j, bc in zip(ids, row):
                    b[j] = bc
        return [
            (a, b, (ref[i] * (M / delta) ** i if v != 1 else R(1)))
            for i, (a, b) in zip(inds, result)
        ]

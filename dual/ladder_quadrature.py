"""Exchange pointwise disk-support planes and dangerous total-spectrum inequalities."""

import numpy as np

from global_spectrum import R, al, au, s0, dec
from nested_smearing import columns

from split_solve import uv_allowance
from split_pack import load


class Coordinates:
    def __init__(self, level, side, bank):
        self.all = columns(level)
        self.ids = [
            i
            for i, (f, p, k, j) in enumerate(self.all)
            if f != "cap_W" and not (f == "panel_W" and p >= 3)
        ]
        self.keys = [self.all[i] for i in self.ids]
        pos = {k: i for i, k in enumerate(bank["indices"])}
        self.where = [pos[i] for i in self.ids]
        self.null = self.keys.index(("global_Lambda", 0, 0, 0))
        self.free = [i for i in range(len(self.keys)) if i not in (0, self.null)]
        self.units = np.array(
            [1.0 if name.endswith("_W") else 1000.0 for name, *_ in self.keys]
        )
        self.mass = np.array(
            [int(f.endswith("_W") and k == j == 0) for f, p, k, j in self.keys]
        )
        x = (2 * (5 * s0 / 3) - al - au) / (au - al)
        q = [((x + 1) / (x - 1)).log() / 2]
        q.append(x * q[0] - 1)
        for k in range(1, level):
            q.append(((2 * k + 1) * x * q[-1] - k * q[-2]) / (k + 1))
        self.edge = [
            (-1) ** j * q[k] / q[0] if f == "global_Lambda" else R(0)
            for f, p, k, j in self.keys
        ]
        self.side = side
        self.G = np.eye(len(self.keys))[:, self.free] * self.units[self.free]
        self.G[0] = -self.mass[self.free] * self.units[self.free]
        self.G[self.null] = (
            -np.array(list(map(float, self.edge)))[self.free] * self.units[self.free]
        )
        self.box = np.array(
            [40 if self.keys[i][0].endswith("_W") else 2000 for i in self.free]
        )
        self.fee = np.array(list(map(float, uv_allowance(self.keys))))

    def physical(self, u):
        c = self.G @ u
        c[0] += self.side
        return c

    def freeze(self, x):
        c = [R(0)] * len(self.keys)
        for k, i in enumerate(self.free):
            c[i] = R(str(x[k])) * int(self.units[i])
        c[0] = self.side - sum(c[i] for i in self.free if self.mass[i])
        c[self.null] = -sum(self.edge[i] * c[i] for i in self.free)
        full = ["0"] * len(self.all)
        for i, v in zip(self.ids, c):
            full[i] = dec(v)
        return full


def normalize(a, units):
    s = np.max(np.abs(a) * units, axis=1)
    keep = s > 1e-90
    return a[keep] / s[keep, None]


def split_point_weights(a, b, regular, betas, weights, radius):
    """Split a positive-weight node symmetrically along the local energy derivative."""
    ids = np.flatnonzero(regular)
    interior = ids[(ids > 0) & (ids < len(weights) - 1)]
    points = interior[regular[interior - 1] & regular[interior + 1]]
    if not len(points):
        return a[ids], b[ids]
    gaps = np.diff(betas)
    scale = (
        radius
        * np.maximum(gaps[points - 1], gaps[points])
        / np.maximum(gaps[points - 1] + gaps[points], 1.0e-100)
    )
    split = np.isin(ids, points)
    out = []
    for vec in (a, b):
        half = np.repeat(vec[ids], 1 + split.astype(int), axis=0)
        offsets = np.cumsum(1 + split.astype(int))[split] - 2
        diff = (
            scale[:, None]
            * weights[points, None]
            * (
                vec[points + 1] / weights[points + 1, None]
                - vec[points - 1] / weights[points - 1, None]
            )
        )
        half[offsets] = (vec[points] - diff) * 0.5
        half[offsets + 1] = (vec[points] + diff) * 0.5
        out.append(half)
    return out


def disk_planes(A, B, starts, w):
    a, b = A @ w, B @ w
    length = np.hypot(a, b)
    value = np.where(
        b > 0,
        np.divide(a * a, length + b, out=np.zeros_like(a), where=length + b > 0),
        length - b,
    )
    # The stable derivative d/dB is -payoff/hypot even for positive large B.
    da = np.divide(a, length, out=np.zeros_like(a), where=length > 0)
    db = np.divide(-value, length, out=np.zeros_like(b), where=length > 0)
    slopes = np.add.reduceat(da[:, None] * A + db[:, None] * B, starts, axis=0)
    return np.add.reduceat(value, starts), slopes


class Integral:
    def __init__(
        self,
        folder,
        coord,
        robust=True,
        first_spin=0,
        spin_order=False,
        slope_radius=0.0,
    ):
        get = lambda k: np.load(folder / (k + ".npy"), mmap_mode="r")
        bins = get("vs")
        high = get("high")
        logs = get("logs")
        bn = get("b")
        aa = get("a")
        M, L, D = bn.shape
        if slope_radius:
            import json
            from numerical_ladder_bank import nodes

            info = json.loads((folder / "manifest.json").read_text())
            weights = np.array(
                [
                    float(w)
                    for v, w in nodes(info["count"], info["q"], info.get("density", 0))
                ]
            )
            betas = np.sqrt((bins - 1) / (bins + 0.5))
            assert len(weights) == M and spin_order
        self.guard = []
        self.a = []
        self.b = []
        self.groups = []
        # Each cut bounds a subtotal on a group of neighboring energies and spins.
        for n in range(first_spin // 2, L):
            a = (
                aa[:, n, :][:, coord.where].copy()
                if n < aa.shape[1]
                else np.zeros((M, len(coord.keys)))
            )
            b = bn[:, n, :][:, coord.where].copy()
            mask = high[:, n]
            gscale = np.maximum(1e-100, np.max(np.abs(b) * coord.units, axis=1))
            if mask.any():
                h = b / gscale[:, None]
                ab = a * np.exp(-np.minimum(744, logs[:, n, None])) / gscale[:, None]
                for sg in ([1, -1] if np.any(a[mask]) else [0]):
                    vals = h + sg * 1000 * ab
                    self.guard.append(vals[mask])
                    if robust:
                        # Interior cubic Hermite controls based on neighboring slopes in log(v-1).
                        # Short stencils suppress negative pockets between nearby positive nodes.
                        t = np.log(np.maximum(bins - 1, 1e-16))
                        d = np.diff(t)
                        ok = np.where(
                            mask[:-2]
                            & mask[1:-1]
                            & mask[2:]
                            & (d[:-1] > 0)
                            & (d[1:] > 0)
                        )[0]
                        if len(ok):
                            ratio = (d[:-1] / np.maximum(d[:-1] + d[1:], 1e-100))[ok]
                            diff = (vals[ok + 2] - vals[ok]) / 3
                            self.guard.extend(
                                [
                                    vals[ok + 1] - ratio[:, None] * diff,
                                    vals[ok + 1] + (1 - ratio[:, None]) * diff,
                                ]
                            )
            if (~mask).any():
                if slope_radius and n >= 2:
                    local_a, local_b = split_point_weights(
                        a, b, ~mask, betas, weights, slope_radius
                    )
                else:
                    local_a, local_b = a[~mask], b[~mask]
                self.a.append(local_a)
                self.b.append(local_b)
                group_energy = np.minimum(23, np.arange(M) * 24 // M)
                self.groups.append(
                    np.full(len(local_a), n)
                    if spin_order
                    else (group_energy * 4 + min(n, 3))[~mask]
                )
        self.guard = np.vstack(self.guard)
        self.a = np.vstack(self.a)
        self.b = np.vstack(self.b)
        gs = np.concatenate(self.groups)
        perm = np.argsort(gs, kind="stable")
        self.a = self.a[perm]
        self.b = self.b[perm]
        gs = gs[perm]
        self.starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
        self.row_groups = gs

    def planes(self, c):
        return disk_planes(self.a, self.b, self.starts, c)


def legacy(root, c):
    dense = root / "contiguous"
    if (dense / "manifest.json").is_file():
        import json

        meta = json.loads((dense / "manifest.json").read_text())
        mapping = {i: j for j, i in enumerate(meta["indices"])}
        where = [mapping[i] for i in c.ids]
        get = lambda name: np.load(dense / (name + ".npy"), mmap_mode="r")[
            :, where
        ].copy()
        mid, rad = get("mid"), get("rad")
        scale = np.maximum(np.max(abs(mid) * c.units, axis=1), 1e-100)
        return (
            normalize(get("guard"), c.units),
            mid / scale[:, None],
            rad / scale[:, None],
        )
    mats = []
    for folder in ["guards-v2-packed", "audit-guards", "edge-fit"]:
        for pp in sorted((root / folder).glob("*.npy")):
            x = np.load(pp, mmap_mode="r")
            mats.append(normalize(x[:, c.ids], c.units))
    data = load(root / "threshold-strip.json.gz")
    mid = np.array([[float(r["mid"][i]) for i in c.ids] for r in data])
    rad = np.array([[float(r["rad"][i]) for i in c.ids] for r in data])
    scale = np.maximum(np.max(abs(mid) * c.units, axis=1), 1e-100)
    return np.vstack(mats), mid / scale[:, None], rad / scale[:, None]

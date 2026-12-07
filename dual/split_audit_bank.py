"""Independent positive-weight quadrature of the unfolded disk, and local spin probes."""

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
from global_spectrum import R, dec, gauss, al, s0
from nested_smearing import geometry
from split_bank import velocity, energy
from split_spectrum import SplitFields
from split_tail import contact


def mesh(tag):
    if tag.startswith("focus"):
        n = int(tag[-1])
        # Includes the original point and offset energies on both sides.
        for i in range(-33, 34):
            v = R(3) + (R(i) + (R(0) if i == 0 else R(n) / 7)) / 70
            yield "focus", v, R(0), list(range(37, 63))
        return
    seed = int(tag[-1])
    threshold = R(1) / 256
    boundaries = [R(0), threshold, 1 - threshold, R(1), velocity(-3 * al / s0)]
    for c, h in geometry()[0]:
        for w in [R(c) - R(h), R(c) + R(h)]:
            if w > 1:
                boundaries.append(velocity(w))
    # A separate rule in sqrt(v-1) below threshold, then logarithmic in energy.
    k = 17 + 4 * seed
    boundaries += [threshold * (R(i) / k) ** 2 for i in range(1, k)]
    for v0, v1, step in [
        ("1.00003", "1.3", 6),
        ("1.3", "14.7", 61),
        ("14.7", "110", 34),
        ("110", "7000000", 36),
    ]:
        if v0 == "1.00003":
            boundaries += [
                velocity(1 + R("0.00003") * R(10000) ** (R(i) / (step + 3 * seed)))
                for i in range(step + 3 * seed + 1)
            ]
        else:
            boundaries += [
                velocity(R(v0) * (R(v1) / R(v0)) ** (R(i) / (step + 3 * seed)))
                for i in range(step + 3 * seed + 1)
            ]
    boundaries = sorted(boundaries, key=float)
    for l, r in zip(boundaries, boundaries[1:]):
        if r - l < R("1e-62"):
            continue
        for t, w in gauss(1 + seed):
            b = l + (r - l) * t
            yield (
                "threshold"
                if b < threshold
                else "uv" if b > 1 - threshold else "finite"
            ), energy(b), w * (r - l) * 4 / (1 - b * b) ** 2, list(
                range(0, {1: 65, 2: 81, 3: 97}[seed])
            )


def init(order):
    global F
    F = SplitFields(7, order)


def run(item):
    file, (tag, v, w, ns) = item
    if file.exists():
        return
    v, w = R(v), R(w)
    a_tail = contact(v, ns, F.charts)
    rows = F.rows(v, ns)
    for h, n in enumerate(ns):
        if n > F.level:
            # Full-angle profiles have exactly finite angular support. The cap
            # projection uses its own angular rule of adequate polynomial order.
            A = rows[h][0]
            for i in range(len(A)):
                A[i] = a_tail[i][h] if i in a_tail else R(0)
    data = dict(
        v=dec(v),
        weight=dec(w),
        zone=tag,
        n=ns,
        a=[[(i, dec(z)) for i, z in enumerate(a) if z != 0] for a, b, d in rows],
        b=[[dec(z) if z != 0 else "0" for z in b] for a, b, d in rows],
        norm=[dec(d) for a, b, d in rows],
    )
    tmp = file.with_suffix(".tmp")
    with gzip.open(tmp, "wt", compresslevel=2) as out:
        json.dump(data, out, separators=(",", ":"))
    tmp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("order", type=int)
    p.add_argument("shard", type=int)
    p.add_argument("shards", type=int)
    p.add_argument("workers", type=int)
    args = p.parse_args()
    path = Path(args.tag)
    path.mkdir(exist_ok=True)
    items = [
        (path / f"{i:05d}.json.gz", (zone, dec(v), dec(w), ns))
        for i, (zone, v, w, ns) in enumerate(mesh(args.tag))
        if i % args.shards == args.shard
    ]
    with Pool(args.workers, init, (args.order,)) as pool:
        for done in pool.imap_unordered(run, items):
            pass
    (path / f"done-{args.shard}").write_text(
        json.dumps(dict(points=len(items), order=args.order))
    )

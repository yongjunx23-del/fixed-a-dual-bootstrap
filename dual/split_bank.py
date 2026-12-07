"""Independent fit, separation and holdout rules on the open physical cut."""

import argparse, gzip, json, os
from multiprocessing import Pool
from pathlib import Path
from global_spectrum import R, gauss, dec, s0, al
from nested_smearing import geometry
from split_spectrum import SplitFields


def velocity(v):
    return ((v - 1) / (v + R(1) / 2)).sqrt()


def energy(b):
    return (1 + b * b / 2) / (1 - b * b)


def mesh(tag):
    # Changes in angular support and all compact-window boundaries are explicit endpoints.
    sw = -3 * al / s0
    fences = [R(0), R(1), velocity(sw), velocity(R(11) / 2), velocity(R(23) / 2)]
    for c, h in geometry()[0]:
        la, hi = R(c) - R(h), R(c) + R(h)
        if la > 1 + R("1e-60"):
            fences.append(velocity(la))
        fences.append(velocity(hi))
    review = tag.startswith("review")
    if tag == "cost" or review:
        seed = 0 if not review else int(tag[-1])
        grid = [256, 303, 361, 419][seed]
        xmax = R(3) / 4
        cuts = [R(k) / grid for k in range(int(float(xmax) * grid) + 1)]
        cuts += [xmax]
        # Finite crossing and impact bands occupy a tiny interval in velocity.
        start = energy(xmax)
        octaves = 15
        steps = [7, 10, 12, 14][seed]
        cuts += [
            velocity(start * R(2) ** (R(i) / steps)) for i in range(octaves * steps + 1)
        ]
        cuts += [1 - (1 - cuts[-1]) / 2**i for i in range(1, 7)]
        cuts = sorted(cuts + fences, key=float)
        edges = []
        for z in cuts:
            if not edges or z - edges[-1] > R("1e-50"):
                edges.append(z)
        for m, (lo, hi) in enumerate(zip(edges, edges[1:])):
            for q, (t, w) in enumerate(gauss(2 if not review else 2 + (seed % 2))):
                b = lo + (hi - lo) * t
                v = energy(b)
                weight = w * (hi - lo) * 4 / (1 - b * b) ** 2
                # Fit the UV impact band up to high spins via separate charged rows as needed.
                yield (
                    m,
                    dec(v),
                    dec(weight),
                    list(range(0, (72 if review else 10) + 1)),
                )
        return
    if tag not in ("guards", "blind", "repair", "independent"):
        raise ValueError(tag)
    seed = {"guards": 0, "blind": 1, "repair": 2, "independent": 3}[tag]
    energies = [(R(1), "threshold")]
    offset = R(seed) / 8
    energies += [
        (1 + R(10) ** (-10 + (i + offset) * R(10) / 40), "corner") for i in range(40)
    ]
    energies += [(R("1.4") + (i + offset) * R("0.12"), "finite") for i in range(94)]
    energies += [(R(10) * R(2) ** ((i + offset) / 5), "high") for i in range(76)]
    energies += [(3 + (i + offset) / R(80), "old-pocket") for i in range(-40, 41)]
    for m, (v, kind) in enumerate(energies):
        if kind == "threshold":
            ns = list(range(1, 193 + 16 * seed))
        elif kind == "old-pocket":
            ns = list(range(32 + seed % 2, 89 + 4 * seed))
        else:
            ns = sorted(
                set(
                    list(range(1, 21))
                    + list(range(21 + seed % 3, 65, 3))
                    + list(range(68 + seed, 145 + seed, 8))
                    + [95 + seed, 96 + seed, 129 + seed, 192 + seed]
                )
            )
        yield (m, dec(v), "0", ns)


def init(level, order):
    global fields
    fields = SplitFields(level, order)


def build(item):
    index, (cell, v, w, ns), path = item
    file = path / f"{index:05d}.json.gz"
    if file.exists():
        return
    rows = fields.rows(R(v), ns)
    data = dict(
        v=v,
        weight=w,
        cell=cell,
        n=ns,
        b=[[dec(z) for z in b] for a, b, d in rows],
        norm=[dec(d) for a, b, d in rows],
    )
    if w != "0":
        data["a"] = [[dec(z) if z else "0" for z in a] for a, b, d in rows]
    temp = file.with_suffix(".partial")
    with gzip.open(temp, "wt", compresslevel=1) as f:
        json.dump(data, f, separators=(",", ":"))
    temp.replace(file)


def main():
    p = argparse.ArgumentParser()
    for k in ["tag", "level", "order", "shard", "shards", "workers"]:
        p.add_argument(k, type=str if k == "tag" else int)
    a = p.parse_args()
    path = Path(a.tag)
    path.mkdir(exist_ok=True)
    tasks = list(mesh(a.tag.split("-")[0]))
    with Pool(a.workers, init, (a.level, a.order)) as pool:
        for _ in pool.imap_unordered(
            build,
            [(i, t, path) for i, t in enumerate(tasks) if i % a.shards == a.shard],
        ):
            pass
    (path / f"done-{a.shard}").write_text(
        json.dumps(
            dict(level=a.level, order=a.order, tasks=len(tasks), shards=a.shards)
        )
    )


if __name__ == "__main__":
    main()

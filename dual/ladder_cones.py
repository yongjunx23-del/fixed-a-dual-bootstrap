"""Optimize the pointwise quadrature using disk cones and column-scaled sign cuts."""

import argparse, json, os, subprocess
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from ladder_quadrature import Coordinates, Integral, legacy


def model(c, A, B, ids, guards, strips, feeplanes, box_factor=1.0):
    ar = A[ids]
    br = B[ids]
    side = c.side
    # All quantities in every point cone include its positive integration weight.
    ax = ar @ c.G
    bx = br @ c.G
    a0 = side * ar[:, 0]
    b0 = side * br[:, 0]
    r = np.maximum(1, np.maximum(abs(b0), np.max(abs(bx), axis=1)))
    real = np.any(ar != 0, axis=1)
    # Variable order: physical free coordinates, one local payoff per node, UV payoff.
    nf = len(c.free)
    nc = len(ids)
    sz = nf + nc + 1
    chunks = []
    rhs = []
    cones = []
    non = np.where(~real)[0]
    soc = np.where(real)[0]
    q = np.r_[np.zeros(nf), np.ones(nc + 1)]
    last = sp.csr_matrix((1, sz))

    def block(left, slack, uv):
        return sp.hstack(
            [sp.csr_matrix(left), slack, sp.csr_matrix(uv[:, None])], format="csr"
        )

    if len(soc):
        j = soc
        n = len(j)
        row = np.arange(n) * 3
        l = np.empty((3 * n, nf))
        l[::3] = 2 * bx[j] / r[j, None]
        l[1::3] = -l[::3]
        l[2::3] = 2 * ax[j] / np.sqrt(r[j, None])
        b = np.empty(3 * n)
        b[::3] = 2 * b0[j] / r[j]
        b[1::3] = -b[::3]
        b[2::3] = 2 * a0[j] / np.sqrt(r[j])
        sl = sp.coo_matrix(
            (np.r_[1 + 1 / r[j], 1 - 1 / r[j]], (np.r_[row, row + 1], np.r_[j, j])),
            shape=(3 * n, nc),
        )
        chunks.append(block(l, sl, np.zeros(3 * n)))
        rhs.append(b)
        cones.extend([{"SecondOrderConeT": 3}] * n)

    def linear(l, b, sl=None, uv=None):
        lt = np.asarray(l)
        k = len(b)
        chunks.append(
            block(
                lt,
                sp.csr_matrix((k, nc)) if sl is None else sl,
                np.zeros(k) if uv is None else uv,
            )
        )
        rhs.append(np.asarray(b))

    if len(non):
        j = non
        k = len(j)
        sl = sp.coo_matrix((np.ones(k), (np.arange(k), j)), shape=(k, nc))
        linear(np.zeros((k, nf)), np.zeros(k), sl)
        linear(2 * bx[j] / r[j, None], 2 * b0[j] / r[j], sp.diags(1 / r[j]) @ sl)
    box = box_factor * np.where(c.units == 1, 40.0, 2e6)
    roots = np.zeros(len(c.keys))
    roots[0] = side
    linear(c.G / box[:, None], 1 + roots / box)
    linear(-c.G / box[:, None], 1 - roots / box)
    for mat, res in [(guards, 2e-7), (strips, 2e-8)]:
        if len(mat):
            linear(mat @ c.G, side * mat[:, 0] - res)
    planes = np.array(feeplanes)
    linear(-planes @ c.G, -side * planes[:, 0], uv=np.ones(len(planes)))
    m = sp.vstack(chunks, format="csc")
    m.eliminate_zeros()
    m.sort_indices()
    rhs = np.concatenate(rhs)
    nlin = len(rhs) - 3 * len(soc)
    cones.append({"NonnegativeConeT": nlin})
    return -m, rhs, q, cones


def run_sdpx(out, mat, b, q, cones, settings, iteration):
    nv = mat.shape[1]
    po = {"m": nv, "n": nv, "colptr": [0] * (nv + 1), "rowval": [], "nzval": []}
    # Raw point kernels are evaluated in 256-bit arithmetic. Matrix screening
    # uses binary64 and the resulting cone is solved at 128 bits.
    obj = {
        "P": po,
        "q": [str(x) for x in q],
        "b": [str(x) for x in b],
        "cones": cones,
        "A": dict(
            m=mat.shape[0],
            n=nv,
            colptr=mat.indptr.tolist(),
            rowval=mat.indices.tolist(),
            nzval=[str(x) for x in mat.data],
        ),
    }
    inp = out / "master.json"
    inp.write_text(json.dumps(obj, separators=(",", ":")))
    dst = out / f"solution-{iteration:02d}.json"
    with (out / f"solver-{iteration:02d}.log").open("w") as f:
        subprocess.run(
            [
                os.environ["FIXEDA_SOLVER"],
                str(inp),
                "--settings",
                str(settings),
                "--precision",
                "128",
                "--threads",
                os.environ.get("DREF_THREADS", "16"),
                "--output",
                str(dst),
            ],
            stdout=f,
            stderr=f,
            check=True,
        )
    result = json.loads(dst.read_text())
    if result["status"] not in ("Solved", "AlmostSolved"):
        raise RuntimeError(result["status"])
    return result


def payoff(a, b):
    h = np.hypot(a, b)
    pos = b > 0
    return np.where(
        pos, np.divide(a * a, h + b, out=np.zeros_like(a), where=h + b > 0), h - b
    )


def solve(a):
    p = a.folder / "packed"
    meta = json.loads((p / "manifest.json").read_text())
    c = Coordinates(a.degree, a.side, meta)
    integ = Integral(p, c)
    ext, mid, rad = legacy(a.legacy, c)
    g = np.vstack([integ.guard, ext])
    del integ.guard, ext
    A, B = integ.a, integ.b
    nf = len(c.free)
    res = 2e-7
    prev = json.loads(a.warm.read_text())["coefficients"]
    cp = np.array([float(prev[i]) if i < len(prev) else 0.0 for i in c.ids])
    # Every angular contact contributes a rotating disk constraint.
    idset = set(np.where(np.any(A != 0, axis=1))[0].tolist())
    ords = np.arange(len(g))
    chosen = set(ords[:: max(1, len(g) // 360)].tolist())
    # Choose active high-spin rows in neighborhoods throughout the full scan.
    slopes = []
    fees = [np.zeros(len(cp))]
    stripset = set()
    a.out.mkdir(exist_ok=False)
    for it in range(1, 61):
        score = g @ cp
        strip = mid @ cp - rad @ abs(cp)
        bad = ords[score < res - 1e-10]
        delta = [int(k) for k in bad[np.argsort(score[bad])] if int(k) not in chosen]
        if delta:
            chosen.update(delta[:220])
            chosen.update(delta[:: max(1, len(delta) // 100)][:100])
        key = np.sign(cp).tobytes()
        for k in np.argsort(strip)[:50]:
            if strip[k] < 2e-8 - 1e-10 and (k, key) not in stripset:
                slopes.append(mid[k] - rad[k] * np.sign(cp))
                stripset.add((k, key))
        v = payoff(A @ cp, B @ cp)
        missing = np.ones(len(A), bool)
        missing[list(idset)] = False
        new = np.where(missing & (v > 1e-12))[0]
        if len(new):
            idset.update(new[np.argsort(v[new])[-500:]].tolist())
        fees.append(c.fee * np.sign(cp))
        ids = np.array(sorted(idset))
        gs = np.array(sorted(chosen))
        print(
            "assemble",
            it,
            len(ids),
            len(gs),
            len(slopes),
            "screened cost",
            sum(v) + abs(cp) @ c.fee,
            flush=True,
        )
        m, b, q, cones = model(c, A, B, ids, g[gs], np.array(slopes), fees)
        pt = run_sdpx(a.out, m, b, q, cones, a.settings, it)
        x = np.asarray(pt["x"][:nf], dtype=float)
        cp = c.physical(x)
        s = g @ cp
        sm = mid @ cp - rad @ abs(cp)
        v = payoff(A @ cp, B @ cp)
        exact = float(sum(v) + abs(cp) @ c.fee)
        miss = np.ones(len(A), bool)
        miss[ids] = False
        gap = exact - float(pt["objective"])
        data = dict(
            N=a.degree,
            side=a.side,
            coefficients=c.freeze(pt["x"][:nf]),
            point_cost=exact,
            master=float(pt["objective"]),
            min_guard=float(min(s)),
            min_strip=float(min(sm)),
            missing_payoff=float(sum(v[miss])),
            iterations=it,
            solver={
                k: pt[k]
                for k in ["status", "objective", "primal_residual", "dual_residual"]
            },
        )
        (a.out / "progress.json").write_text(json.dumps(data, indent=2))
        print(
            "frozen",
            it,
            exact,
            gap,
            min(s),
            min(sm),
            data["missing_payoff"],
            flush=True,
        )
        if min(s) > res - 3e-9 and min(sm) > 2e-8 - 3e-9 and abs(gap) < 5e-5:
            (a.out / "result.json").write_text(json.dumps(data, indent=2))
            return
    raise RuntimeError("exchange failed to close")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "legacy", "out", "settings", "warm"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--side", type=int, choices=(-1, 1), required=True)
    p.add_argument("--polish", action="store_true")
    solve(p.parse_args())

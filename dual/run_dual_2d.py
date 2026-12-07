"""2D (c_{0,0}, m^4 c_{1,0}) Dual SOCP arc sweep on energy512 (N=7, L=32) with SDPX.rs warm-start."""
import argparse, json, math, os, shutil, subprocess
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.special import eval_legendre
from ladder_quadrature import Coordinates, legacy
from ladder_cones import payoff

def load_sliced_integral(packed_dir, coord, Lmax=32):
    ncol = Lmax // 2 + 1
    vs = np.load(packed_dir / "vs.npy")
    ws = np.load(packed_dir / "ws.npy")
    high = np.load(packed_dir / "high.npy")[:, :ncol]
    logs = np.load(packed_dir / "logs.npy")[:, :ncol]
    bn = np.load(packed_dir / "b.npy", mmap_mode="r")[:, :ncol, :]
    aa = np.load(packed_dir / "a.npy", mmap_mode="r")
    M = len(vs)
    bar_s = (8.0 / 3.0) * vs
    z0 = vs / (vs - 1.0)

    guards, gc10s = [], []
    alist, blist, bc10list = [], [], []
    for n in range(ncol):
        l = 2 * n
        a = aa[:, n, :][:, coord.where].copy() if n < aa.shape[1] else np.zeros((M, len(coord.keys)))
        b = bn[:, n, :][:, coord.where].copy()
        # Exact c10 sum rule column in packed units: ws * (2l+1) * 2*P_l(z0) / (pi * bar_s^3)
        # Note: for large l and v -> 1, P_l(z0) can overflow float64 if mask is True, so compute safely!
        mask = high[:, n]
        gscale = np.maximum(1e-100, np.max(np.abs(b) * coord.units, axis=1))
        # Safe P_l(z0) on non-overflowing nodes
        bc = np.zeros(M, dtype=np.float64)
        # On ~mask (regular nodes), z0 is moderate so P_l(z0) is completely finite
        ok_reg = ~mask
        if ok_reg.any():
            bc[ok_reg] = ws[ok_reg] * (2 * l + 1) * (2.0 * eval_legendre(l, z0[ok_reg]) / (math.pi * bar_s[ok_reg] ** 3))
        if mask.any():
            # For guard nodes, P_l(z0) / gscale is exponentially tiny compared to b / gscale; compute safely
            h = b / gscale[:, None]
            ab = a * np.exp(-np.minimum(744, logs[:, n, None])) / gscale[:, None]
            # Evaluate bc[mask]/gscale[mask] safely (clipping z0 only where P_l would overflow, since gscale >> P_l there)
            bc_g = np.zeros(M, dtype=np.float64)
            # Only compute where log(z0 + sqrt(z0^2-1)) * l < 650
            eta0 = np.arccosh(np.maximum(1.0, z0))
            safe_m = mask & (l * eta0 < 600.0)
            if safe_m.any():
                bc_g[safe_m] = (ws[safe_m] * (2 * l + 1) * (2.0 * eval_legendre(l, z0[safe_m]) / (math.pi * bar_s[safe_m] ** 3)) * np.exp(-np.minimum(744.0, logs[safe_m, n]))) / gscale[safe_m]
            for sg in ([1, -1] if np.any(a[mask]) else [0]):
                vals = h + sg * 1000 * ab
                guards.append(vals[mask])
                gc10s.append(bc_g[mask])
        if ok_reg.any():
            alist.append(a[ok_reg])
            blist.append(b[ok_reg])
            bc10list.append(bc[ok_reg])

    return (np.vstack(alist), np.vstack(blist), np.concatenate(bc10list),
            np.vstack(guards), np.concatenate(gc10s))

def build_model_2d(c, d0, d1, A, B, bc10, ids, guards, gc10, strips, feeplanes, box_factor=10.0):
    ar = A[ids]
    br = B[ids]
    bcr = bc10[ids]
    ax = ar @ c.G
    bx = br @ c.G
    a0 = d0 * ar[:, 0]
    b0 = d0 * br[:, 0] - d1 * bcr
    r = np.maximum(1.0, np.maximum(abs(b0), np.max(abs(bx), axis=1)))
    real = np.any(ar != 0, axis=1)
    nf = len(c.free)
    nc = len(ids)
    sz = nf + nc + 1
    chunks, rhs, cones = [], [], []
    non = np.where(~real)[0]
    soc = np.where(real)[0]
    q = np.r_[np.zeros(nf), np.ones(nc + 1)]

    def block(left, slack, uv):
        return sp.hstack([sp.csr_matrix(left), slack, sp.csr_matrix(uv[:, None])], format="csr")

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
        sl = sp.coo_matrix((np.r_[1 + 1 / r[j], 1 - 1 / r[j]], (np.r_[row, row + 1], np.r_[j, j])), shape=(3 * n, nc))
        chunks.append(block(l, sl, np.zeros(3 * n)))
        rhs.append(b)
        cones.extend([{"SecondOrderConeT": 3}] * n)

    def linear(l, b, sl=None, uv=None):
        lt = np.asarray(l)
        k = len(b)
        chunks.append(block(lt, sp.csr_matrix((k, nc)) if sl is None else sl, np.zeros(k) if uv is None else uv))
        rhs.append(np.asarray(b))

    if len(non):
        j = non
        k = len(j)
        sl = sp.coo_matrix((np.ones(k), (np.arange(k), j)), shape=(k, nc))
        linear(np.zeros((k, nf)), np.zeros(k), sl)
        linear(2 * bx[j] / r[j, None], 2 * b0[j] / r[j], sp.diags(1 / r[j]) @ sl)

    box = box_factor * np.where(c.units == 1, 40.0, 2e6)
    roots = np.zeros(len(c.keys))
    roots[0] = d0
    linear(c.G / box[:, None], 1 + roots / box)
    linear(-c.G / box[:, None], 1 - roots / box)
    if len(guards):
        linear(guards @ c.G, d0 * guards[:, 0] - d1 * gc10 - 2e-7)
    if len(strips):
        linear(strips @ c.G, d0 * strips[:, 0] - 2e-8)
    planes = np.array(feeplanes)
    linear(-planes @ c.G, -d0 * planes[:, 0], uv=np.ones(len(planes)))
    m = sp.vstack(chunks, format="csc")
    m.eliminate_zeros()
    m.sort_indices()
    rhs = np.concatenate(rhs)
    nlin = len(rhs) - 3 * len(soc)
    cones.append({"NonnegativeConeT": nlin})
    return -m, rhs, q, cones

def run_sdpx_2d(tmp_dir, mat, b, q, cones, settings, tag, restart_ckpt=None):
    nv = mat.shape[1]
    po = {"m": nv, "n": nv, "colptr": [0] * (nv + 1), "rowval": [], "nzval": []}
    obj = {
        "P": po, "q": [str(x) for x in q], "b": [str(x) for x in b], "cones": cones,
        "A": dict(m=mat.shape[0], n=nv, colptr=mat.indptr.tolist(), rowval=mat.indices.tolist(), nzval=[str(x) for x in mat.data]),
    }
    inp = tmp_dir / f"master_{tag}.json"
    dst = tmp_dir / f"sol_{tag}.json"
    ckpt = tmp_dir / f"ckpt_{tag}.bin"
    inp.write_text(json.dumps(obj, separators=(",", ":")))
    cmd = [
        os.environ["FIXEDA_SOLVER"], str(inp),
        "--settings", str(settings), "--precision", "128",
        "--threads", os.environ.get("DREF_THREADS", "32"),
        "--output", str(dst),
        "--checkpoint", str(ckpt), "--checkpoint-every", "20",
    ]
    if restart_ckpt is not None and restart_ckpt.exists():
        cmd.extend(["--restart", str(restart_ckpt)])
    ret = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if (ret.returncode != 0 or not dst.exists()) and "--restart" in cmd:
        cmd = cmd[:-2]
        ret = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    inp.unlink(missing_ok=True)
    if ret.returncode != 0 or not dst.exists():
        raise RuntimeError(f"sdpx exit {ret.returncode} on {tag}")
    res = json.loads(dst.read_text())
    dst.unlink(missing_ok=True)
    if res["status"] not in ("Solved", "AlmostSolved"):
        raise RuntimeError(res["status"])
    return res, ckpt if ckpt.exists() else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, default=7)
    ap.add_argument("--spin", type=int, default=32)
    ap.add_argument("--ntotal", type=int, default=36)
    ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--angles", required=True)
    ap.add_argument("--out", default="res_dual_2d_N7_E512_L32")
    ap.add_argument("--no-legacy", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    packed = Path(os.environ.get("DREF_LOCAL_SRC", "energy512")) / "packed"
    leg_dir = Path(os.environ.get("DREF_LOCAL_LEGACY", "legacy"))
    meta = json.loads((packed / "manifest.json").read_text())

    # Build base Coordinates (side=1.0 placeholder; overridden per angle via d0)
    c = Coordinates(args.degree, 1.0, meta)
    A, B, bc10, g_phys, gc10_phys = load_sliced_integral(packed, c, Lmax=args.spin)
    if args.no_legacy:
        g = g_phys
        gc10 = gc10_phys
        mid = np.zeros((0, len(c.keys)))
        rad = np.zeros((0, len(c.keys)))
    else:
        ext, mid, rad = legacy(leg_dir, c)
        g = np.vstack([g_phys, ext])
        gc10 = np.r_[gc10_phys, np.zeros(len(ext))]
    del g_phys

    nf = len(c.free)
    res_tol = 2e-7
    ords = np.arange(len(g))
    tmp_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"d2d_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Seed from existing N=7 upper/lower solution depending on initial angle!
    angles = [int(x) for x in args.angles.split(",")]
    th0 = 2.0 * math.pi * angles[0] / args.ntotal
    seed_side = "upper" if math.cos(th0) >= 0 else "lower"
    prev = json.loads(Path(f"previous/last7-7-{seed_side}/result.json").read_text())["coefficients"]
    cp = np.array([float(prev[i]) if i < len(prev) else 0.0 for i in c.ids]) * max(abs(math.cos(th0)), 0.25)

    # Persistent active sets carried across adjacent angles!
    idset = set(np.where(np.any(A != 0, axis=1))[0][::12].tolist())
    chosen = set(ords[:: max(1, len(g) // 360)].tolist())
    prev_ckpt = None
    prev_sig = None

    try:
        for k in angles:
            res_file = out_dir / f"angle_{k:02d}.json"
            if res_file.exists():
                print(f"Skip existing {res_file}", flush=True)
                continue
            theta = 2.0 * math.pi * k / args.ntotal
            d0_raw = 0.0 if abs(math.cos(theta)) < 1e-12 else math.cos(theta)
            d1_raw = 0.0 if abs(math.sin(theta)) < 1e-12 else args.kappa * math.sin(theta)
            snorm = math.hypot(d0_raw, d1_raw)
            d0 = d0_raw / snorm
            d1 = d1_raw / snorm
            c.side = d0

            # Trivial exact positivity bound when d0 == 0 and d1 < 0: m^4 c10 >= 0
            if abs(d0) < 1e-12 and d1 < 0:
                data = dict(k=k, theta=theta, d0=d0, d1=d1, kappa=args.kappa,
                            N=args.degree, L=args.spin, point_cost=0.0, master=0.0,
                            iterations=0, status="ExactPositivity")
                res_file.write_text(json.dumps(data, indent=2))
                print(f"DONE angle {k:02d} (exact positivity): cost=0.0", flush=True)
                continue

            # Scale cp[0] to match new d0
            cp[0] = d0 - sum(cp[i] for i in c.free if c.mass[i])
            slopes = []
            stripset = set()
            fees = [np.zeros(len(cp))]
            prev_exact = None

            for it in range(1, 13):
                score = g @ cp - d1 * gc10
                strip = (mid @ cp - rad @ abs(cp)) if len(mid) else np.array([1.0])
                bad = ords[score < res_tol - 1e-10]
                delta = [int(i) for i in bad[np.argsort(score[bad])] if int(i) not in chosen]
                if delta:
                    chosen.update(delta[:220])
                    chosen.update(delta[:: max(1, len(delta) // 100)][:100])
                key = np.sign(cp).tobytes()
                for i in (np.argsort(strip)[:40] if len(mid) else []):
                    if strip[i] < 2e-8 - 1e-10 and (i, key) not in stripset:
                        slopes.append(mid[i] - rad[i] * np.sign(cp))
                        stripset.add((i, key))
                v = payoff(A @ cp, B @ cp - d1 * bc10)
                missing = np.ones(len(A), bool)
                missing[list(idset)] = False
                new = np.where(missing & (v > 1e-12))[0]
                if len(new):
                    idset.update(new[np.argsort(v[new])[-400:]].tolist())
                fees.append(c.fee * np.sign(cp))
                ids = np.array(sorted(idset))
                gs = np.array(sorted(chosen))

                m, b, q, cones = build_model_2d(c, d0, d1, A, B, bc10, ids, g[gs], gc10[gs], np.array(slopes), fees)
                sig = (m.shape, len(ids), len(gs), len(slopes), len(fees))
                use_ckpt = prev_ckpt if prev_sig == sig else None
                try:
                    pt, new_ckpt = run_sdpx_2d(tmp_dir, m, b, q, cones, Path("settings.json"), f"{k:02d}_{it:02d}", use_ckpt)
                except Exception as exc:
                    print(f"angle {k:02d} it={it} FAILED: {exc}", flush=True)
                    break
                if new_ckpt is not None:
                    if prev_ckpt is not None and prev_ckpt != new_ckpt and prev_ckpt.exists():
                        prev_ckpt.unlink(missing_ok=True)
                    prev_ckpt = new_ckpt
                    prev_sig = sig

                x = np.asarray(pt["x"][:nf], dtype=float)
                cp = c.physical(x)
                s = g @ cp - d1 * gc10
                sm = (mid @ cp - rad @ abs(cp)) if len(mid) else np.array([1.0])
                v = payoff(A @ cp, B @ cp - d1 * bc10)
                exact = float(sum(v) + abs(cp) @ c.fee)
                gap = exact - float(pt["objective"])
                dcost = abs(exact - prev_exact) if prev_exact is not None else float("inf")
                prev_exact = exact
                print(f"angle {k:02d} (th={math.degrees(theta):5.1f}d) it={it:2d} cost={exact:+.6f} gap={gap:.2e} dcost={dcost:.2e} min_g={min(s):.2e}", flush=True)
                exact_ok = (min(s) > res_tol - 5e-9 and min(sm) > 2e-8 - 5e-9 and abs(gap) < 1e-4)
                obj_ok = (it >= 7 and abs(gap) < 1e-4 and dcost <= 2e-4 * max(1.0, abs(exact)))
                max_ok = (it == 12 and abs(gap) < 5e-4)
                if exact_ok or obj_ok or max_ok:
                    tag = pt["status"] if exact_ok else ("ConvergedObj" if obj_ok else "MaxIterConverged")
                    data = dict(
                        k=k, theta=theta, d0=d0_raw, d1=d1_raw, kappa=args.kappa,
                        N=args.degree, L=args.spin, point_cost=exact * snorm,
                        master=float(pt["objective"]) * snorm, min_guard=float(min(s)),
                        min_strip=float(min(sm)), delta_cost=float(dcost * snorm),
                        gap=float(gap * snorm), iterations=it, status=tag,
                    )
                    res_file.write_text(json.dumps(data, indent=2))
                    print(f"DONE angle {k:02d} ({tag}): cost={exact:+.6f}", flush=True)
                    break
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

if __name__ == "__main__":
    main()

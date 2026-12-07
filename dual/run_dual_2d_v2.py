"""2D (c_{0,0}, m^4 c_{1,0}) Dual SOCP sweep with exact d1-adaptive guards & impact rays.

Key improvements over run_dual_2d.py:
  1. Exact d1-aware physical guards (g_phys, gc10_phys) across ALL even spins up to
     L_guard (default 48 in quick/packed), with overflow-safe log-space P_l(z0) * exp(-logs).
  2. Exact d1-aware impact-parameter rays C(b) >= 0 from legacy/edge-fit/00001..00154.npy:
       gc10_ray(k) = (9/32) * i0e(2*sqrt(2k)) / i0e(2*sqrt(14k/3)) * exp(2*sqrt(2k)-2*sqrt(14k/3)) / scale
     eliminating the artificial d1=0 C_0^{(W)} >= 0 obstruction in the d0<0, d1<0 quadrant.
  3. Preserves exact d1-independent real-edge sign constraints (legacy/edge-fit/00000.npy)
     and high-spin threshold strip (legacy/threshold-strip.json.gz, ell=32..2048, where
     c10 enters at <= (1/9)^16 ~ 5e-16).
  4. Removes un-meta'd d1=0 legacy finite-spin guards (guards-v2-packed, audit-guards),
     which are superseded by the exact d1-aware g_phys up to L_guard=48.
  5. Supports arbitrary explicit degree angles (--deg-list "260,240,220,280") and clean
     objective-convergence stopping.
"""
import argparse, gzip, json, math, os, shutil, subprocess
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.special import eval_legendre, i0e
from ladder_quadrature import Coordinates
from ladder_cones import payoff


def safe_log_legendre(l, z0_arr):
    """Accurate log(P_l(z0)) for z0 > 1 without float64 overflow."""
    eta = np.arccosh(np.maximum(1.0, z0_arr))
    out = np.empty_like(z0_arr, dtype=np.float64)
    small = (l * eta) < 500.0
    if small.any():
        val = eval_legendre(l, z0_arr[small])
        out[small] = np.log(np.maximum(1e-300, val))
    if (~small).any():
        e_big = eta[~small]
        # Exact large-argument / large-l asymptotic: P_l(cosh e) ~ exp((l+0.5)*e) / sqrt(2*pi*l*sinh(e))
        # log(sinh(e)) = e - log(2) + log(1 - exp(-2e))
        log_sinh = e_big - math.log(2.0) + np.log(np.maximum(1e-300, 1.0 - np.exp(-2.0 * e_big)))
        out[~small] = (l + 0.5) * e_big - 0.5 * (math.log(2.0 * math.pi * max(1, l)) + log_sinh)
    return out


def load_dual_2d_system(packed_dir, leg_dir, coord, L_socp=16, L_guard=48):
    """Load cell-spin SOCP (L<=L_socp) + exact d1-adaptive guards (L<=L_guard) + exact edge/ray/strip."""
    vs = np.load(packed_dir / "vs.npy")
    ws = np.load(packed_dir / "ws.npy")
    high = np.load(packed_dir / "high.npy")
    logs = np.load(packed_dir / "logs.npy")
    bn = np.load(packed_dir / "b.npy", mmap_mode="r")
    aa = np.load(packed_dir / "a.npy", mmap_mode="r")
    M = len(vs)
    ncol_socp = min(L_socp // 2 + 1, bn.shape[1])
    ncol_guard = min(L_guard // 2 + 1, bn.shape[1])
    bar_s = (8.0 / 3.0) * vs
    z0 = vs / (vs - 1.0)

    alist, blist, bc10list = [], [], []
    guards, gc10s = [], []

    for n in range(ncol_guard):
        l = 2 * n
        a = aa[:, n, :][:, coord.where].copy() if n < aa.shape[1] else np.zeros((M, len(coord.keys)))
        b = bn[:, n, :][:, coord.where].copy()
        mask = high[:, n]
        gscale = np.maximum(1e-100, np.max(np.abs(b) * coord.units, axis=1))

        # Regular cell-spin SOCP rows (only up to L_socp)
        if n < ncol_socp:
            ok_reg = ~mask
            if ok_reg.any():
                bc = np.zeros(M, dtype=np.float64)
                bc[ok_reg] = (
                    ws[ok_reg] * (2 * l + 1)
                    * (2.0 * eval_legendre(l, z0[ok_reg]) / (math.pi * bar_s[ok_reg] ** 3))
                )
                alist.append(a[ok_reg])
                blist.append(b[ok_reg])
                bc10list.append(bc[ok_reg])

        # Exact d1-adaptive high-guard rows across ALL spins up to L_guard
        if mask.any():
            h = b / gscale[:, None]
            ab = a * np.exp(-np.minimum(744.0, logs[:, n, None])) / gscale[:, None]
            bc_g = np.zeros(M, dtype=np.float64)
            log_p = safe_log_legendre(l, z0[mask])
            log_pref = np.log(ws[mask] * (2 * l + 1) * 2.0 / (math.pi * bar_s[mask] ** 3))
            log_val = log_pref + log_p - logs[mask, n] - np.log(gscale[mask])
            # Clamp below -700 to 0; above +500 should never occur since logs dominates log_p
            valid = log_val > -700.0
            if valid.any():
                idx_m = np.flatnonzero(mask)[valid]
                bc_g[idx_m] = np.exp(np.minimum(500.0, log_val[valid]))
            for sg in ([1, -1] if np.any(a[mask]) else [0]):
                vals = h + sg * 1000.0 * ab
                guards.append(vals[mask])
                gc10s.append(bc_g[mask])

    # 1. Exact d1-independent real-edge sign constraints: legacy/edge-fit/00000.npy
    ef_dir = leg_dir / "edge-fit"
    e0_raw = np.load(ef_dir / "00000.npy")[:, coord.ids]
    s0_norm = np.max(np.abs(e0_raw) * coord.units, axis=1)
    keep0 = s0_norm > 1e-90
    guards.append(e0_raw[keep0] / s0_norm[keep0, None])
    gc10s.append(np.zeros(int(keep0.sum()), dtype=np.float64))

    # 2. Exact d1-adaptive impact-parameter rays C(b) >= 0: legacy/edge-fit/00001..00154.npy
    ks = [(k / 8.0) ** 2 for k in range(105)] + [(13.0 + k / 2.0) ** 2 for k in range(1, 50)]
    ray_rows, ray_c10 = [], []
    for i, kv in enumerate(ks):
        fp = ef_dir / f"{i + 1:05d}.npy"
        if not fp.is_file():
            continue
        r_raw = np.load(fp)[:, coord.ids]  # shape (1, nkeys)
        sc = float(np.max(np.abs(r_raw) * coord.units))
        if sc <= 1e-90:
            continue
        x1 = 2.0 * math.sqrt(2.0 * kv)
        x2 = 2.0 * math.sqrt((14.0 / 3.0) * kv)
        # (9/32) * I_0(x1) / I_0(x2) = (9/32) * (i0e(x1)/i0e(x2)) * exp(x1 - x2)
        ratio = (9.0 / 32.0) * (float(i0e(x1)) / float(i0e(x2))) * math.exp(max(-700.0, x1 - x2))
        ray_rows.append(r_raw[0] / sc)
        ray_c10.append(ratio / sc)
    if ray_rows:
        guards.append(np.asarray(ray_rows, dtype=np.float64))
        gc10s.append(np.asarray(ray_c10, dtype=np.float64))

    # 3. Exact d1-independent high-spin threshold strip (ell=32..2048, c10 <= (1/9)^16 ~ 5e-16)
    with gzip.open(leg_dir / "threshold-strip.json.gz", "rt") as f:
        sdata = json.load(f)
    mid = np.array([[float(r["mid"][i]) for i in coord.ids] for r in sdata], dtype=np.float64)
    rad = np.array([[float(r["rad"][i]) for i in coord.ids] for r in sdata], dtype=np.float64)
    sscale = np.maximum(np.max(np.abs(mid) * coord.units, axis=1), 1e-100)
    mid /= sscale[:, None]
    rad /= sscale[:, None]

    return (
        np.vstack(alist), np.vstack(blist), np.concatenate(bc10list),
        np.vstack(guards), np.concatenate(gc10s), mid, rad
    )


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
        "--threads", os.environ.get("DREF_THREADS", "16"),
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
    ap.add_argument("--degree", type=int, default=6)
    ap.add_argument("--spin", type=int, default=16)
    ap.add_argument("--guard-spin", type=int, default=48)
    ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--deg-list", required=True, help="comma-separated angles in degrees, e.g. 260,240,220")
    ap.add_argument("--out", default="res_dual_2d_v2_N6")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    packed = Path(os.environ.get("DREF_LOCAL_SRC", "quick")) / "packed"
    leg_dir = Path(os.environ.get("DREF_LOCAL_LEGACY", "legacy"))
    meta = json.loads((packed / "manifest.json").read_text())

    c = Coordinates(args.degree, 1.0, meta)
    A, B, bc10, g, gc10, mid, rad = load_dual_2d_system(
        packed, leg_dir, c, L_socp=args.spin, L_guard=args.guard_spin
    )
    print(f"Loaded Dual 2D v2: A={A.shape}, g={g.shape}, mid={mid.shape}, max_gc10={gc10.max():.3e}", flush=True)

    nf = len(c.free)
    res_tol = 2e-7
    ords = np.arange(len(g))
    tmp_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"d2dv2_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    deg_list = [float(x) for x in args.deg_list.split(",")]
    try:
        for deg in deg_list:
            tag_deg = f"{deg:05.1f}".replace(".", "p")
            res_file = out_dir / f"deg_{tag_deg}.json"
            if res_file.exists():
                print(f"SKIP deg={deg:.1f} (already done)", flush=True)
                continue

            theta = math.radians(deg)
            d0_raw = 0.0 if abs(math.cos(theta)) < 1e-12 else math.cos(theta)
            d1_raw = 0.0 if abs(math.sin(theta)) < 1e-12 else args.kappa * math.sin(theta)
            snorm = math.hypot(d0_raw, d1_raw)
            d0 = d0_raw / snorm
            d1 = d1_raw / snorm
            c.side = d0

            if abs(d0) < 1e-12 and d1 < 0:
                data = dict(
                    deg=deg, theta=theta, d0=d0_raw, d1=d1_raw, kappa=args.kappa,
                    N=args.degree, L=args.spin, L_guard=args.guard_spin,
                    point_cost=0.0, master=0.0, iterations=0, status="ExactPositivity",
                )
                res_file.write_text(json.dumps(data, indent=2))
                print(f"DONE deg={deg:.1f} (exact positivity): cost=0.0", flush=True)
                continue

            cp = np.zeros(len(c.keys), dtype=float)
            cp[0] = d0
            idset = set(np.arange(0, len(A), 12).tolist())
            # Seed chosen with ALL edge-fit & impact-ray rows (the tail of g) + strided g_phys
            n_tail = 200
            chosen = set(np.linspace(0, max(0, len(g) - n_tail - 1), min(300, max(1, len(g) - n_tail)), dtype=int).tolist())
            chosen.update(range(max(0, len(g) - n_tail), len(g)))
            slopes = []
            stripset = set()
            fees = [np.zeros(len(cp))]
            prev_ckpt = None
            prev_sig = None
            prev_exact = None

            for it in range(1, 11):
                score = g @ cp - d1 * gc10
                strip = mid @ cp - rad @ abs(cp)
                bad = ords[score < res_tol - 1e-10]
                delta = [int(i) for i in bad[np.argsort(score[bad])] if int(i) not in chosen]
                if delta:
                    chosen.update(delta[:220])
                    chosen.update(delta[:: max(1, len(delta) // 100)][:100])
                key = np.sign(cp).tobytes()
                for i in np.argsort(strip)[:120]:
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
                    pt, new_ckpt = run_sdpx_2d(tmp_dir, m, b, q, cones, Path("settings.json"), f"{tag_deg}_{it:02d}", use_ckpt)
                except Exception as exc:
                    print(f"deg={deg:5.1f} it={it} FAILED: {exc}", flush=True)
                    break
                if new_ckpt is not None:
                    if prev_ckpt is not None and prev_ckpt != new_ckpt and prev_ckpt.exists():
                        prev_ckpt.unlink(missing_ok=True)
                    prev_ckpt = new_ckpt
                    prev_sig = sig

                x = np.asarray(pt["x"][:nf], dtype=float)
                cp = c.physical(x)
                s = g @ cp - d1 * gc10
                sm = mid @ cp - rad @ abs(cp)
                v = payoff(A @ cp, B @ cp - d1 * bc10)
                exact = float(sum(v) + abs(cp) @ c.fee)
                gap = exact - float(pt["objective"])
                dcost = abs(exact - prev_exact) if prev_exact is not None else float("inf")
                prev_exact = exact
                print(
                    f"deg={deg:5.1f} it={it:2d} cost={exact*snorm:+.6f} gap={gap*snorm:.2e} "
                    f"dcost={dcost*snorm:.2e} min_g={min(s):.2e} min_sm={min(sm):.2e}",
                    flush=True,
                )
                exact_ok = (min(s) > res_tol - 5e-9 and min(sm) > 2e-8 - 5e-9 and abs(gap) < 1e-4)
                obj_ok = (it >= 7 and abs(gap) < 1e-4 and dcost <= 2e-4 * max(1.0, abs(exact)) and min(s) > -1e-2 and min(sm) > -1e-2)
                max_ok = (it == 10 and abs(gap) < 1e-3)
                if exact_ok or obj_ok or max_ok:
                    tag = pt["status"] if exact_ok else ("ConvergedObj" if obj_ok else "MaxIterConverged")
                    data = dict(
                        deg=deg, theta=theta, d0=d0_raw, d1=d1_raw, kappa=args.kappa,
                        N=args.degree, L=args.spin, L_guard=args.guard_spin,
                        point_cost=exact * snorm, master=float(pt["objective"]) * snorm,
                        min_guard=float(min(s)), min_strip=float(min(sm)),
                        delta_cost=float(dcost * snorm), gap=float(gap * snorm),
                        iterations=it, status=tag,
                    )
                    res_file.write_text(json.dumps(data, indent=2))
                    print(f"DONE deg={deg:5.1f} ({tag}): cost={exact*snorm:+.6f}", flush=True)
                    break
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

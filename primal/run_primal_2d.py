"""2D (c_{0,0}, m^4 c_{1,0}) Primal SOCP arc sweep with active-set + SDPX.rs warm-start."""
import argparse, gzip, json, math, os, shutil, subprocess
from pathlib import Path
import numpy as np
from flint import arb as R, arb_mat, acb, ctx
from primal_arb_bank import PREFIX, dec, modes
from primal_arb_socp import Problem

ctx.prec = 256

def build_c10_cost(D):
    sc = (PREFIX + [R(1)] * D)[:D]
    pairs = [(i, j) for i in range(D) for j in range(i, D) if i + j + 2 <= D]
    q0, q1, q2 = R(1), -R(3)/16, -R(9)/512
    def mul2(a, b):
        return (a[0]*b[0], a[0]*b[1] + a[1]*b[0], a[0]*b[2] + a[1]*b[1] + a[2]*b[0])
    def inv2(a):
        r0 = 1/a[0]; r1 = -a[1]*r0*r0; r2 = (a[1]*a[1]*r0 - a[2])*r0*r0
        return (r0, r1, r2)
    pref = (R(1), R(0), R(0))
    Bs = []
    for a in sc:
        b = tuple(a * v for v in inv2((a + q0, q1, q2)))
        Bs.append(mul2(b, pref))
        pref = mul2(pref, (2*b[0] - 1, 2*b[1], 2*b[2]))
    Bth = inv2((q0, q1, q2))
    return ([2 * b[2] for b in Bs]
            + [2*Bs[i][0]*Bs[j][2] + 2*Bs[i][2]*Bs[j][0] - Bs[i][1]*Bs[j][1] for i, j in pairs]
            + [2 * Bth[2]])

class Primal2D(Problem):
    def __init__(self, D, L):
        super().__init__(D, L)
        self.cost_c00 = list(self.cost)
        self.cost_c10 = build_c10_cost(D)

    def assemble_bank(self, folder, expected):
        self.impact(False)
        paths = sorted(Path(folder).glob("*.json.gz"))
        if len(paths) != expected:
            raise RuntimeError(f"{folder}: found {len(paths)}, expected {expected}")
        for path in paths:
            with gzip.open(path, "rt") as f:
                r = json.load(f)
            self.point(r, self.L)
        for k in ["lin", "y", "re", "im"]:
            setattr(self, k, arb_mat(getattr(self, k)))
        self.offset = arb_mat([[v] for v in self.offset])

    def sweep(self, out_dir, angles_idx, n_total, kappa):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        T, trace = self.coordinates()
        n = self.n
        threads = os.environ.get("PRIMAL_THREADS", "16")
        tmp_base = Path(os.environ.get("TMPDIR", "/tmp")) / f"p2d_{os.getpid()}"
        tmp_base.mkdir(parents=True, exist_ok=True)

        # Precompute transformed c00 and c10 costs once
        q_c00 = (arb_mat([self.cost_c00]) * T).entries()
        q_c10 = (arb_mat([self.cost_c10]) * T).entries()

        # Row-level 256-bit cache for transformed rows & formatted decimals
        lin_cache = {}
        soc_cache = {}
        def get_lin(idx):
            if idx not in lin_cache:
                row = (arb_mat([[self.lin[idx, j] for j in range(n)]]) * T).entries()
                lin_cache[idx] = [dec(-v) if v != 0 else None for v in row]
            return lin_cache[idx]
        def get_soc(idx):
            if idx not in soc_cache:
                yy = (arb_mat([[self.y[idx, j] for j in range(n)]]) * T).entries()
                rr = (arb_mat([[self.re[idx, j] for j in range(n)]]) * T).entries()
                ii = (arb_mat([[self.im[idx, j] for j in range(n)]]) * T).entries()
                # Rescaled Q_3 cone: (1 + y - beta*im, 1 - y - beta*im, 2*r) -> wait use exact Problem.solve Q_3 or Q_4!
                # Check if self.wscale exists in upgraded primal_arb_socp.py!
                soc_cache[idx] = (
                    [dec(-v) if v != 0 else None for v in yy],
                    [dec(v) if v != 0 else None for v in yy],
                    [dec(-2*v) if v != 0 else None for v in rr],
                    [dec(-2*v) if v != 0 else None for v in ii],
                )
            return soc_cache[idx]

        # Initialize active set once and carry across adjacent angles!
        active_l = set(range(3 + self.L // 2)) | set(range(0, self.lin.nrows(), 5))
        active_s = set(range(1, self.y.nrows(), self.L // 2 + 1)) | set(range(0, self.y.nrows(), max(3, self.y.nrows() // (2 * n))))
        active_s.add(0)
        prev_ckpt = None
        prev_struct = None

        try:
            for k in angles_idx:
                res_file = out_dir / f"angle_{k:02d}.json"
                if res_file.exists():
                    print(f"Skip existing {res_file}", flush=True)
                    continue
                theta = 2.0 * math.pi * k / n_total
                d0 = R(str(math.cos(theta)))
                d1 = R(str(kappa * math.sin(theta)))
                # Maximize d0*c00 + d1*c10 => minimize -(d0*c00 + d1*c10)
                q_vec = [dec(-(d0 * u + d1 * v)) for u, v in zip(q_c00, q_c10)]
                box = R(100)
                unboxed = False
                best_rep = None

                for it in range(180):
                    lin = sorted(active_l)
                    soc = sorted(active_s)
                    nl = len(lin) + (0 if unboxed else 2 * n)
                    struct_sig = (unboxed, tuple(lin), tuple(soc))

                    ptr = [0]; ids = []; vals = []
                    lin_rows = [get_lin(i) for i in lin]
                    soc_rows = [get_soc(i) for i in soc]
                    for col in range(n):
                        if not unboxed:
                            ids.extend([col, n + col]); vals.extend(["1", "-1"])
                        for kk, lr in enumerate(lin_rows):
                            v = lr[col]
                            if v is not None:
                                ids.append((0 if unboxed else 2 * n) + kk); vals.append(v)
                        for kk, (s0, s1, s2, s3) in enumerate(soc_rows):
                            off = nl + 4 * kk
                            for h, v in enumerate((s0[col], s1[col], s2[col], s3[col])):
                                if v is not None:
                                    ids.append(off + h); vals.append(v)
                        ptr.append(len(ids))

                    b = ([] if unboxed else [dec(box)] * (2 * n)) + [dec(self.offset[i, 0]) for i in lin] + ["1", "1", "0", "0"] * len(soc)
                    inp = dict(
                        P=dict(m=n, n=n, colptr=[0]*(n+1), rowval=[], nzval=[]),
                        A=dict(m=len(b), n=n, colptr=ptr, rowval=ids, nzval=vals),
                        b=b, q=q_vec,
                        cones=[{"NonnegativeConeT": nl}] + [{"SecondOrderConeT": 4} for _ in soc],
                    )
                    src = tmp_base / f"prob_{k}_{it}.json"
                    dst = tmp_base / f"pt_{k}_{it}.json"
                    ckpt = tmp_base / f"ckpt_{k}_{it}.bin"
                    src.write_text(json.dumps(inp, separators=(",", ":")))
                    del inp, ids, vals

                    cmd = [
                        os.environ["FIXEDA_SOLVER"], str(src),
                        "--settings", "settings.json", "--precision", "128",
                        "--threads", threads, "--output", str(dst),
                        "--checkpoint", str(ckpt), "--checkpoint-every", "20",
                    ]
                    if prev_ckpt is not None and prev_ckpt.exists() and prev_struct == struct_sig:
                        cmd.extend(["--restart", str(prev_ckpt)])

                    ret = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    src.unlink(missing_ok=True)
                    if ret.returncode or not dst.exists():
                        # Retry once without restart if warm-start failed
                        if "--restart" in cmd:
                            cmd = cmd[:-2]
                            ret = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        if ret.returncode or not dst.exists():
                            print(f"angle {k:02d} it={it} solver exit {ret.returncode}", flush=True)
                            break

                    pt = json.loads(dst.read_text())
                    dst.unlink(missing_ok=True)
                    if ckpt.exists():
                        if prev_ckpt is not None and prev_ckpt != ckpt and prev_ckpt.exists():
                            prev_ckpt.unlink(missing_ok=True)
                        prev_ckpt = ckpt
                        prev_struct = struct_sig

                    c = (T * arb_mat([[R(str(v))] for v in pt["x"]])).entries()
                    err_l, err_s = self.residuals(c)
                    c00_v = float(sum(u * v for u, v in zip(c, self.cost_c00)))
                    c10_v = float(sum(u * v for u, v in zip(c, self.cost_c10)))
                    obj_v = float(d0) * c00_v + float(d1) * c10_v
                    ml, ms = float(max(err_l)), float(max(err_s))
                    best_rep = dict(
                        k=k, theta=theta, d0=float(d0), d1=float(d1), kappa=kappa,
                        D=self.D, L=self.L, iteration=it, status=pt["status"],
                        c00=c00_v, c10=c10_v, value=obj_v,
                        max_linear_violation=ml, max_disk_violation=ms,
                    )
                    if it % 10 == 0 or max(ml, ms) < 1e-7:
                        print(f"angle {k:02d} (th={math.degrees(theta):5.1f}d) it={it:3d} c00={c00_v:+.5f} c10={c10_v:+.5f} disk={ms:.2e} lin={ml:.2e}", flush=True)

                    if max(ml, ms) < 1e-8:
                        if not unboxed:
                            if max(abs(R(str(v))) for v in pt["x"]) < box * R(".94"):
                                unboxed = True
                            else:
                                box *= 10
                            continue
                        res_file.write_text(json.dumps(best_rep, indent=2))
                        print(f"DONE angle {k:02d}: c00={c00_v:+.6f}, m^4 c10={c10_v:+.6f}", flush=True)
                        break

                    # Add up to 256 worst violated constraints per iter
                    added = 0
                    for err, active in [(err_l, active_l), (err_s, active_s)]:
                        new_ids = [int(i) for i in np.argsort(err)[-256:] if err[i] > 1e-9 and int(i) not in active]
                        active.update(new_ids)
                        added += len(new_ids)
                    if added == 0:
                        res_file.write_text(json.dumps(best_rep, indent=2))
                        print(f"CONVERGED(no new cuts) angle {k:02d}: c00={c00_v:+.6f}, c10={c10_v:+.6f}", flush=True)
                        break
                else:
                    if best_rep is not None:
                        (out_dir / f"angle_{k:02d}_partial.json").write_text(json.dumps(best_rep, indent=2))
        finally:
            shutil.rmtree(tmp_base, ignore_errors=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=44)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--bank", default="bank_n400_D52")
    ap.add_argument("--expected", type=int, default=600)
    ap.add_argument("--ntotal", type=int, default=36)
    ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--angles", required=True, help="comma-separated angle indices")
    ap.add_argument("--out", default="res_primal_2d_D44_L64")
    args = ap.parse_args()
    idx = [int(x) for x in args.angles.split(",")]
    p = Primal2D(args.D, args.L)
    p.assemble_bank(args.bank, args.expected)
    p.sweep(args.out, idx, args.ntotal, args.kappa)

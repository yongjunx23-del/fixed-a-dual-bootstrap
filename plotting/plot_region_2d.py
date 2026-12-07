import glob, json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull, HalfspaceIntersection

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.85,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/region_2d"
FIG_DIR = ROOT / "figures"

# 1. Load ALL 47 Primal 2D points -> smooth convex hull polygon (no scatter points!)
p_files = sorted(glob.glob(str(DATA_DIR / "primal/angle_*.json")))
p_pts = np.asarray([[float(r["c00"]), float(r["c10"])] for r in (json.loads(Path(f).read_text()) for f in p_files)], dtype=float)
p_poly = p_pts[ConvexHull(p_pts).vertices]

# 2. Load ALL 40 uniform d1-adaptive Dual 2D v2 halfspaces -> outer polygon
d_files = sorted(glob.glob(str(DATA_DIR / "dual_v2/deg_*.json")))
hs = np.asarray([[float(r["d0"]), float(r["d1"]), -float(r["point_cost"])] for r in (json.loads(Path(f).read_text()) for f in d_files)], dtype=float)
hsi = HalfspaceIntersection(hs, np.array([0.0, 0.2]))
d_verts = hsi.intersections
cen = d_verts.mean(axis=0)
d_poly = d_verts[np.argsort(np.arctan2(d_verts[:, 1] - cen[1], d_verts[:, 0] - cen[0]))]

# 3. Load 2D Fixed-t Dual boundary from arXiv:2605.06613 (Elias Miro, Guerrieri, Gumus)
#    Already rescaled to our convention: m^4 c_{1,0}^{ours} = 2 * c_{1,0}^{2605}
ft = json.loads((DATA_DIR / "fixed_t_dual_2605.json").read_text())
ft_upper = list(ft["upper_curve_ours"])
ft_lower = list(ft["lower_curve_ours"])
# Close the right tip smoothly at the linear extrapolation intersection (~2.728, 0.121)
# (matching Guerrieri-Sever 1D fixed-t bound c_{0,0} <= 2.7272)
u1, u2 = np.array(ft_upper[-2]), np.array(ft_upper[-1])
l1, l2 = np.array(ft_lower[-2]), np.array(ft_lower[-1])
su = (u2[1] - u1[1]) / (u2[0] - u1[0])
sl = (l2[1] - l1[1]) / (l2[0] - l1[0])
x_tip = (l2[1] - u2[1] + su * u2[0] - sl * l2[0]) / (su - sl)
y_tip = u2[1] + su * (x_tip - u2[0])
ft_poly = np.asarray(ft_lower + [[x_tip, y_tip]] + list(reversed(ft_upper)), dtype=float)

COL_DUAL = "#0f766e"
COL_PRIM = "#1f5a8a"
COL_FIXT = "#b91c1c"

fig, ax = plt.subplots(1, 1, figsize=(8.2, 5.0), constrained_layout=False)
fig.subplots_adjust(left=0.10, right=0.975, bottom=0.125, top=0.84)

# Layer 1 (outermost background): Excluded by Fixed-t dual (and also by Fixed-a dual)
ax.set_facecolor("#f9d6d5")

# Layer 2 (inside Fixed-t dual, outside Fixed-a dual): NEWLY excluded by Fixed-a dual!
ax.add_patch(Polygon(ft_poly, closed=True, facecolor="#b8ebe4", edgecolor=COL_FIXT,
                     lw=1.7, ls="--", zorder=2))

# Layer 3 (inside Fixed-a dual): White allowed region (primal-dual gap)
ax.add_patch(Polygon(d_poly, closed=True, facecolor="white", edgecolor=COL_DUAL,
                     lw=2.1, ls="-", zorder=3))

# Re-stroke Fixed-t dashed contour on top of white where they kiss near c10=0 (zorder=3.5)
ax.add_patch(Polygon(ft_poly, closed=True, facecolor="none", edgecolor=COL_FIXT,
                     lw=1.55, ls="--", zorder=3.5))

# Layer 4 (innermost): Primal feasible island in soft blue (no scatter dots!)
ax.add_patch(Polygon(p_poly, closed=True, facecolor="#93c5fd", edgecolor=COL_PRIM,
                     lw=1.95, ls="-", alpha=0.84, zorder=4))

ax.axhline(0.0, color="#666666", ls=":", lw=0.8, zorder=1)
ax.axvline(0.0, color="#888888", ls=":", lw=0.7, zorder=1)
ax.grid(True, ls=":", lw=0.55, alpha=0.45, zorder=0)

ax.set_xlim(-8.55, 3.25)
ax.set_ylim(-0.08, 2.32)
ax.set_xlabel(r"$c_{0,0}$")
ax.set_ylabel(r"$m^4 c_{1,0}$")

# Clean minimalist region labels (zero overlap with curves!)
ax.text(-2.75, 0.72, "Primal feasible\n" + r"($N_{\max}=44,\,\ell_{\max}=64$)",
        color="#163d61", fontsize=9.4, ha="center", fontweight="bold", zorder=5)
ax.text(-0.65, 1.96, "Fixed-$t$ dual excluded\n(Elias Miró, Guerrieri, Gümüş)",
        color="#8b1414", fontsize=9.2, ha="center", fontweight="bold", zorder=5)
ax.annotate("Additional region excluded\nby fixed-$a$ dual ($N=6$)",
            xy=(-6.15, 1.43), xytext=(-6.55, 0.48),
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0b5550",
            arrowprops=dict(arrowstyle="->", color="#0b5550", lw=1.35, connectionstyle="arc3,rad=-0.12"),
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#0f766e", lw=0.85, alpha=0.94),
            zorder=6)

handles = [
    Polygon([[0, 0]], closed=True, facecolor="#f9d6d5", edgecolor=COL_FIXT, lw=1.6, ls="--",
            label=r"Fixed-$t$ dual excluded (arXiv:2605.06613)"),
    Polygon([[0, 0]], closed=True, facecolor="#b8ebe4", edgecolor=COL_DUAL, lw=2.0, ls="-",
            label=r"Fixed-$a$ dual excluded ($N=6$)"),
    Polygon([[0, 0]], closed=True, facecolor="#93c5fd", edgecolor=COL_PRIM, lw=1.9, alpha=0.85,
            label=r"Primal feasible ($N_{\max}=44,\,\ell_{\max}=64$)"),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.985),
           ncol=2, frameon=True, fancybox=True, framealpha=0.96, edgecolor="#cccccc",
           columnspacing=1.2, handlelength=2.1)

fig.savefig(FIG_DIR / "c00_c10_2d_region.pdf")
plt.close(fig)
print("Saved 2D fixed-a vs fixed-t dual comparison c00_c10_2d_region.pdf!")

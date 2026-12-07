import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.85,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = str(ROOT / "data/cross_sections_D48_N10.json")
FIG_DIR = str(ROOT / "figures")

d = json.load(open(DATA))
sp = np.asarray(d["primal"]["s"], dtype=float)
sd = np.asarray(d["dual"]["s"], dtype=float)
s_b = 40.34503457

ord_p = np.argsort(sp)
sp = sp[ord_p]
st_u = np.asarray(d["primal"]["upper"]["sig_tot"], dtype=float)[ord_p]
st_l = np.asarray(d["primal"]["lower"]["sig_tot"], dtype=float)[ord_p]
dst_u = np.asarray(d["dual"]["upper"]["sig_tot"], dtype=float)
dst_l = np.asarray(d["dual"]["lower"]["sig_tot"], dtype=float)

COL_UP   = "#c55a11"
COL_LO   = "#1f5a8a"
COL_DUAL = "#c01c28"
COL_UNIT = "#777777"

fig, (ax_u, ax_l) = plt.subplots(1, 2, figsize=(11.2, 4.25), constrained_layout=False)
fig.subplots_adjust(left=0.08, right=0.985, bottom=0.145, top=0.81, wspace=0.17)

s_ref = np.geomspace(4.05, 160.0, 400)
sig_swave_max = 32.0 * np.pi / (s_ref - 4.0)
mp = (sp >= 4.05) & (sp <= 155.0)

# --- Panel (a): Upper bound ---
ax_u.axvspan(s_b, 170.0, color="#ececec", zorder=0)
ax_u.axvline(s_b, color="#666666", ls="-.", lw=0.95, zorder=1)
ax_u.plot(s_ref, sig_swave_max, color=COL_UNIT, ls=":", lw=1.3, zorder=2)
ax_u.plot(sp[mp], st_u[mp], color=COL_UP, lw=2.15, ls="-", zorder=4)
ax_u.plot(sd, dst_u, color=COL_DUAL, lw=1.85, ls="--", dashes=(4.5, 2.2), zorder=6, path_effects=[pe.Stroke(linewidth=2.8, foreground="white", alpha=0.85), pe.Normal()])

ax_u.text(14.0, 14.5, r"$S$-wave ceiling $\frac{8\pi}{p_{\rm cm}^2}$",
          color="#555555", fontsize=8.8, rotation=-18)
ax_u.text(44.5, 0.06, r"$s>s_b$", color="#555555", fontsize=8.5)
ax_u.set_title(r"(a) Upper bound ($\max\,c_{0,0}$)", pad=8)
ax_u.set_ylabel(r"Total cross section $m^2\sigma_{\rm tot}(s)$")

# --- Panel (b): Lower bound ---
ax_l.axvspan(s_b, 170.0, color="#ececec", zorder=0)
ax_l.axvline(s_b, color="#666666", ls="-.", lw=0.95, zorder=1)
ax_l.plot(s_ref, sig_swave_max, color=COL_UNIT, ls=":", lw=1.3, zorder=2)
ax_l.plot(sp[mp], st_l[mp], color=COL_LO, lw=2.15, ls="-", zorder=4)
ax_l.plot(sd, dst_l, color=COL_DUAL, lw=1.85, ls="--", dashes=(4.5, 2.2), zorder=6, path_effects=[pe.Stroke(linewidth=2.8, foreground="white", alpha=0.85), pe.Normal()])

ax_l.annotate(r"$\ell=4$ peak", xy=(10.5, st_l[np.argmin(np.abs(sp - 10.5))]),
              xytext=(11.5, 360.0), color="#1b4f72", fontsize=8.8, fontweight="bold",
              arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.9))
ax_l.annotate(r"$\ell=6$ peak", xy=(20.2, st_l[np.argmin(np.abs(sp - 20.2))]),
              xytext=(24.5, 220.0), color="#1b4f72", fontsize=8.8, fontweight="bold",
              arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.9))
ax_l.text(12.5, 2.4, r"$S$-wave ceiling $\frac{8\pi}{p_{\rm cm}^2}$",
          color="#555555", fontsize=8.5, rotation=-18)
ax_l.annotate(r"Dual $\sigma_{\rm tot}^\star$ ($s<s_b$)", xy=(31.5, 34.0), xytext=(15.5, 11.5),
              color=COL_DUAL, fontsize=8.8, fontweight="bold",
              arrowprops=dict(arrowstyle="->", color=COL_DUAL, lw=1.0))
ax_l.text(44.5, 0.06, r"$s>s_b$", color="#555555", fontsize=8.5)
ax_l.set_title(r"(b) Lower bound ($\min\,c_{0,0}$)", pad=8)

for ax in (ax_u, ax_l):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4.05, 150.0)
    ax.set_ylim(0.035, 2200.0)
    ax.set_xticks([4, 10, 40, 100])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel(r"$s/m^2$")
    ax.grid(True, which="major", ls=":", lw=0.55, alpha=0.55)

handles = [
    Line2D([0], [0], color=COL_UP, lw=2.15, label=r"Primal $\sigma_{\rm tot}$ (upper)"),
    Line2D([0], [0], color=COL_LO, lw=2.15, label=r"Primal $\sigma_{\rm tot}$ (lower)"),
    Line2D([0], [0], color=COL_DUAL, lw=1.6, ls="--", dashes=(4.2, 2.2), label=r"Dual $\sigma_{\rm tot}^\star$ ($s<s_b$)"),
    Line2D([0], [0], color=COL_UNIT, lw=1.3, ls=":", label=r"$S$-wave ceiling $8\pi/p_{\rm cm}^2$"),
    Patch(facecolor="#ececec", edgecolor="#666666", ls="-.", lw=0.8, label=r"$s>s_b\simeq 40.35\,m^2$"),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.525, 0.985),
           ncol=5, frameon=True, fancybox=True, framealpha=0.95, edgecolor="#cccccc",
           columnspacing=0.95, handlelength=1.9)

fig.savefig(f"{FIG_DIR}/extremal_cross_section.pdf")
plt.close(fig)
print("Saved total-only extremal_cross_section.pdf!")

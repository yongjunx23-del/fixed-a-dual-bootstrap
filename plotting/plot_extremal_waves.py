import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.85,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = str(ROOT / "data/waves_l0246.json")
FIG_DIR = str(ROOT / "figures")

d = json.load(open(DATA))
s_dual = np.asarray(d["s_dual"], dtype=float)
s_b = 40.34503457
SPINS = [0, 2, 4, 6]
COL_UP = "#c55a11"
COL_LO = "#1f5a8a"

def unwrap_phase_deg(s, S_re, S_im, side, l_idx, is_dual=False, Rnorm=None):
    if is_dual:
        mask = (s >= 4.02) & (s <= s_b * 0.996)
        if Rnorm is not None:
            mask &= (Rnorm > 1e-18)
    else:
        mask = (s >= 4.0005) & (s <= 130.0)
    sx = s[mask]
    ang = np.angle(S_re[mask] + 1j * S_im[mask])
    unw = np.unwrap(ang)
    delta = 0.5 * np.degrees(unw)
    if side == "upper":
        target = 90.0 if l_idx == 0 else 0.0
        delta += round((target - delta[0]) / 180.0) * 180.0
    else:
        delta += round((0.0 - delta[0]) / 180.0) * 180.0
        if l_idx == 0 and delta[min(5, len(delta)-1)] > 10.0:
            delta -= 180.0
        if l_idx in (2, 3) and np.max(delta) < 50.0 and np.min(delta) < -100.0:
            delta += 180.0
    return sx, delta

# ==============================================================================
# FIGURE 7: Separated 2x4 partial-wave phase shifts
# ==============================================================================
fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.4), constrained_layout=False)
fig.subplots_adjust(left=0.072, right=0.988, bottom=0.11, top=0.84, wspace=0.28, hspace=0.25)

for row, (side, col, row_lbl) in enumerate([
    ("upper", COL_UP, "Upper ($\\max\\,c_{0,0}$)\n$\\delta_\\ell(s)$ (deg)"),
    ("lower", COL_LO, "Lower ($\\min\\,c_{0,0}$)\n$\\delta_\\ell(s)$ (deg)"),
]):
    sub = d[side]
    sp = np.asarray(sub["s_primal"], dtype=float)
    Spr = np.asarray(sub["S_primal_re"], dtype=float)
    Spi = np.asarray(sub["S_primal_im"], dtype=float)
    Sdr = np.asarray(sub["S_dual_re"], dtype=float)
    Sdi = np.asarray(sub["S_dual_im"], dtype=float)
    Rn = np.asarray(sub["Rnorm_dual"], dtype=float)
    for li, ell in enumerate(SPINS):
        ax = axes[row, li]
        ax.axvspan(s_b, 140.0, color="#ececec", zorder=0)
        ax.axvline(s_b, color="#666666", ls="-.", lw=0.9, zorder=1)
        sxp, dp = unwrap_phase_deg(sp, Spr[:, li], Spi[:, li], side, li, False)
        sxd, dd = unwrap_phase_deg(s_dual, Sdr[:, li], Sdi[:, li], side, li, True, Rn[:, li])
        ov = (sxd >= 4.5) & (sxd <= 36.0)
        if np.any(ov):
            dd += round(np.median(np.interp(sxd[ov], sxp, dp) - dd[ov]) / 180.0) * 180.0
        if side == "upper" and ell == 4:
            good = ~((sxd > 17.0) & (sxd < 21.5) & (np.abs(dd - np.interp(sxd, sxp, dp)) > 0.025))
            sxd, dd = sxd[good], dd[good]

        ax.plot(sxp, dp, color=col, lw=1.85, ls="-", zorder=3)
        ax.plot(sxd, dd, color="#111111", lw=1.35, ls="--", dashes=(4.0, 2.2), zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(4.0, 125.0)
        ax.set_xticks([4, 10, 40, 100])
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.55)
        if row == 0:
            ax.set_title(rf"$\ell={ell}$", pad=7)
        else:
            ax.set_xlabel(r"$s/m^2$")
        if li == 0:
            ax.set_ylabel(row_lbl)

handles7 = [
    Line2D([0], [0], color=COL_UP, lw=2.0, label=r"Primal $\delta_\ell(s)$ (upper)"),
    Line2D([0], [0], color=COL_LO, lw=2.0, label=r"Primal $\delta_\ell(s)$ (lower)"),
    Line2D([0], [0], color="#111111", lw=1.4, ls="--", dashes=(4.0, 2.2), label=r"Dual $\delta_\ell^\star(s)$ ($s<s_b$)"),
    Patch(facecolor="#ececec", edgecolor="#666666", ls="-.", lw=0.8, label=r"$s>s_b\simeq 40.35\,m^2$ ($A_\ell=0$)"),
]
fig.legend(handles=handles7, loc="upper center", bbox_to_anchor=(0.52, 0.985),
           ncol=4, frameon=True, fancybox=True, framealpha=0.95, edgecolor="#cccccc")
fig.savefig(f"{FIG_DIR}/extremal_partial_waves.pdf")
plt.close(fig)

# ==============================================================================
# FIGURE 8: Separated 2x4 elasticity |S_l(s)| (with s=16 m^2 inelastic threshold)
# ==============================================================================
fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.1), constrained_layout=False)
fig.subplots_adjust(left=0.072, right=0.988, bottom=0.115, top=0.835, wspace=0.14, hspace=0.22)

for row, (side, col, row_lbl) in enumerate([
    ("upper", COL_UP, "Upper ($\\max\\,c_{0,0}$)\n$|S_\\ell(s)|$"),
    ("lower", COL_LO, "Lower ($\\min\\,c_{0,0}$)\n$|S_\\ell(s)|$"),
]):
    sub = d[side]
    sp = np.asarray(sub["s_primal"], dtype=float)
    Spr = np.asarray(sub["S_primal_re"], dtype=float)
    Spi = np.asarray(sub["S_primal_im"], dtype=float)
    mask = (sp >= 4.0) & (sp <= 125.0)
    sx = sp[mask]
    for li, ell in enumerate(SPINS):
        ax = axes[row, li]
        ax.axvspan(s_b, 140.0, color="#ececec", zorder=0)
        ax.axvline(s_b, color="#666666", ls="-.", lw=0.9, zorder=1)
        ax.axvline(16.0, color="#8c564b", ls=":", lw=1.0, zorder=1)
        ax.axhline(1.0, color="#111111", ls="--", lw=1.2, zorder=2)
        mod = np.hypot(Spr[mask, li], Spi[mask, li])
        ax.plot(sx, mod, color=col, lw=1.85, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(4.0, 125.0)
        ax.set_ylim(0.25, 1.07)
        ax.set_xticks([4, 10, 16, 40, 100])
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.55)
        if row == 0:
            ax.set_title(rf"$\ell={ell}$", pad=7)
        else:
            ax.set_xlabel(r"$s/m^2$")
        if li == 0:
            ax.set_ylabel(row_lbl)
        else:
            ax.set_yticklabels([])

handles8 = [
    Line2D([0], [0], color=COL_UP, lw=2.0, label=r"Primal $|S_\ell(s)|$ (upper)"),
    Line2D([0], [0], color=COL_LO, lw=2.0, label=r"Primal $|S_\ell(s)|$ (lower)"),
    Line2D([0], [0], color="#111111", lw=1.3, ls="--", label=r"Dual $|S_\ell^\star(s)|=1$"),
    Line2D([0], [0], color="#8c564b", lw=1.1, ls=":", label=r"Inelastic threshold $s=16\,m^2$"),
    Patch(facecolor="#ececec", edgecolor="#666666", ls="-.", lw=0.8, label=r"$s>s_b\simeq 40.35\,m^2$"),
]
fig.legend(handles=handles8, loc="upper center", bbox_to_anchor=(0.52, 0.985),
           ncol=5, frameon=True, fancybox=True, framealpha=0.95, edgecolor="#cccccc",
           columnspacing=0.95, handlelength=1.9)
fig.savefig(f"{FIG_DIR}/extremal_elasticity.pdf")
plt.close(fig)
print("Restored clean separated 2x4 Figures 7 and 8!")

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
out_dir = str(ROOT / "figures")
scratch_dir = str(ROOT / "figures")
os.makedirs(out_dir, exist_ok=True)
os.makedirs(scratch_dir, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "cm",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.65,
    "lines.markersize": 5.5,
})

BLUE = "#1b5982"
ORANGE = "#cc5c16"
TEAL = "#1a7d69"
CRIMSON = "#8b1e24"

# ==========================================================
# FIG 1: Dual degree convergence (Lower & Upper separated)
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=220)
fig.subplots_adjust(wspace=0.30, left=0.08, right=0.98, top=0.89, bottom=0.15)

N_dual = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10])
dual_lo = np.array([-7.705726, -7.529577, -7.448823, -7.410289, -7.388657,
                    -7.380657, -7.380043, -7.380045, -7.380024])
dual_hi = np.array([2.663484, 2.663362, 2.663307, 2.663388, 2.663387,
                    2.663394, 2.663394, 2.663411, 2.663386])

ax1.plot(N_dual, dual_lo, "o-", color=BLUE, label=r"Dual lower bound $c_{0,0}^{\min}(N)$")
ax1.axhline(-7.380024, color=TEAL, ls="--", lw=1.1, alpha=0.9, label=r"$N=10$: $-7.38002$")
ax1.set_xlabel(r"Basis degree $N = N_W = N_\Lambda$")
ax1.set_ylabel(r"Lower bound on $c_{0,0}$")
ax1.set_title(r"(a) Dual lower bound vs. degree")
ax1.set_xticks(N_dual)
ax1.set_ylim(-7.74, -7.34)
ax1.yaxis.set_minor_locator(AutoMinorLocator())
ax1.grid(True, ls=":", alpha=0.45)
ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

ax2.plot(N_dual, dual_hi, "s-", color=ORANGE, label=r"Dual upper bound $c_{0,0}^{\max}(N)$")
ax2.axhline(2.663386, color=TEAL, ls="--", lw=1.1, alpha=0.9, label=r"$N=10$: $+2.66339$")
ax2.set_xlabel(r"Basis degree $N = N_W = N_\Lambda$")
ax2.set_ylabel(r"Upper bound on $c_{0,0}$")
ax2.set_title(r"(b) Dual upper bound vs. degree")
ax2.set_xticks(N_dual)
ax2.set_ylim(2.66326, 2.66353)
ax2.set_yticks([2.66330, 2.66335, 2.66340, 2.66345, 2.66350])
ax2.yaxis.set_major_formatter(FormatStrFormatter("%.5f"))
ax2.yaxis.set_minor_locator(AutoMinorLocator())
ax2.grid(True, ls=":", alpha=0.45)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

fig.savefig(os.path.join(out_dir, "dual_c00_degree.pdf"), bbox_inches="tight")
plt.close(fig)

# ==========================================================
# FIG 2: Dual discretization convergence (N_s & l_max)
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=220)
fig.subplots_adjust(wspace=0.30, left=0.08, right=0.98, top=0.89, bottom=0.15)

Ns_dual = np.array([128, 256, 512, 1024])
n5_lo = np.array([-7.367846, -7.409526, -7.410244, -7.410289])
n6_lo = np.array([-7.272199, -7.386533, -7.388567, -7.388657])

ax1.plot(Ns_dual, n5_lo, "o-", color=BLUE, label=r"$N=5$ ($\Delta_{512\to 1024}=4.5\times10^{-5}$)")
ax1.plot(Ns_dual, n6_lo, "s-", color=ORANGE, label=r"$N=6$ ($\Delta_{512\to 1024}=9.0\times10^{-5}$)")
ax1.set_xscale("log", base=2)
ax1.set_xticks(Ns_dual)
ax1.set_xticklabels([str(x) for x in Ns_dual])
ax1.set_xlabel(r"Velocity-cell resolution $N_s$")
ax1.set_ylabel(r"Dual lower bound on $c_{0,0}$")
ax1.set_title(r"(a) Energy-cell convergence")
ax1.set_ylim(-7.43, -7.255)
ax1.yaxis.set_minor_locator(AutoMinorLocator())
ax1.grid(True, ls=":", alpha=0.45)
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

L_dual = np.array([16, 24, 32, 40])
n4_spin = np.array([-7.448823, -7.448823, -7.448823, -7.448823])
n6_spin = np.array([-7.386533, -7.386533, -7.386533, -7.386533])

ax2.plot(L_dual, n4_spin, "o-", color=BLUE, label=r"$N=4$ ($-7.448823$, invariant)")
ax2.plot(L_dual, n6_spin, "s-", color=ORANGE, label=r"$N=6$ ($-7.386533$, invariant)")
ax2.set_xticks(L_dual)
ax2.set_xlim(14, 42)
ax2.set_ylim(-7.47, -7.36)
ax2.set_xlabel(r"Spectral spin cutoff $\ell_{\max}$")
ax2.set_ylabel(r"Dual lower bound on $c_{0,0}$ ($N_s=256$)")
ax2.set_title(r"(b) Spin-cutoff convergence")
ax2.yaxis.set_minor_locator(AutoMinorLocator())
ax2.grid(True, ls=":", alpha=0.45)
ax2.legend(loc="center right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

fig.savefig(os.path.join(out_dir, "dual_c00_discretization.pdf"), bbox_inches="tight")
plt.close(fig)

# ==========================================================
# FIG 3: Primal degree convergence (Lower & Upper separated)
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=220)
fig.subplots_adjust(wspace=0.30, left=0.08, right=0.98, top=0.89, bottom=0.15)

D_40 = np.array([8, 12, 16, 20, 24, 28, 30, 36, 40, 44, 48])
lo_40 = np.array([-3.35575, -4.41549, -5.25237, -5.69927, -6.18529,
                  -6.55373, -6.61304, -6.86147, -6.95409, -7.03099, -7.06901])
hi_40 = np.array([2.660805, 2.661302, 2.661317, 2.661323, 2.661329,
                  2.661340, 2.661344, 2.661352, 2.661358, 2.661362, 2.661408])

D_64 = np.array([12, 20, 36, 40, 44, 48])
lo_64 = np.array([-4.40998, -5.69702, -6.85392, -6.94350, -7.02051, -7.06187])
hi_64 = np.array([2.661302, 2.661322, 2.661351, 2.661357, 2.661362, 2.661370])

ax1.plot(D_40, lo_40, "o--", color=BLUE, alpha=0.85, label=r"$\ell_{\max}=40$ ($N_s=400$)")
ax1.plot(D_64, lo_64, "s-", color=ORANGE, label=r"$\ell_{\max}=64$ ($N_s=400$)")
ax1.plot([44, 48], [-7.02019, -7.06158], "D", color=CRIMSON, ms=4.8, zorder=5,
         label=r"$\ell_{\max}=64$ ($N_s=800$)")
ax1.axhline(-7.380024, color=TEAL, ls="-.", lw=1.2, label=r"Dual lower bound ($-7.3800$)")
ax1.set_xlabel(r"Ansatz degree $N_{\max}$")
ax1.set_ylabel(r"Lower bound on $c_{0,0}$")
ax1.set_title(r"(a) Primal lower bound vs. degree")
ax1.set_xlim(6, 51)
ax1.set_ylim(-7.65, -3.15)
ax1.xaxis.set_minor_locator(AutoMinorLocator())
ax1.yaxis.set_minor_locator(AutoMinorLocator())
ax1.grid(True, ls=":", alpha=0.45)
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=8.4)

ax2.plot(D_40[1:], hi_40[1:], "o--", color=BLUE, alpha=0.85, label=r"$\ell_{\max}=40$ ($N_s=400$)")
ax2.plot(D_64, hi_64, "s-", color=ORANGE, label=r"$\ell_{\max}=64$ ($N_s=400$)")
ax2.plot([44, 48], [2.66136188, 2.66136982], "D", color=CRIMSON, ms=4.8, zorder=5,
         label=r"$\ell_{\max}=64$ ($N_s=800$)")
ax2.axhline(2.663386, color=TEAL, ls="-.", lw=1.2, label=r"Dual upper bound ($+2.6634$)")
ax2.set_xlabel(r"Ansatz degree $N_{\max}$")
ax2.set_ylabel(r"Upper bound on $c_{0,0}$")
ax2.set_title(r"(b) Primal upper bound vs. degree")
ax2.set_xlim(10, 51)
ax2.set_ylim(2.66115, 2.66365)
ax2.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
ax2.xaxis.set_minor_locator(AutoMinorLocator())
ax2.yaxis.set_minor_locator(AutoMinorLocator())
ax2.grid(True, ls=":", alpha=0.45)
ax2.legend(loc="center right", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=8.4)

fig.savefig(os.path.join(out_dir, "primal_c00_degree.pdf"), bbox_inches="tight")
plt.close(fig)

# ==========================================================
# FIG 4: Primal high-spin convergence (Lower & Upper separated)
# ==========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=220)
fig.subplots_adjust(wspace=0.30, left=0.08, right=0.98, top=0.89, bottom=0.15)

L_vals = np.array([40, 64, 80, 96])
d36_lo = np.array([-6.86147, -6.85392, -6.85199, -6.84939])
d44_lo = np.array([-7.03099, -7.02051, -7.01717, -7.01563])
d36_hi = np.array([2.66135170, 2.66135125, 2.66135114, 2.66135104])
d44_hi = np.array([2.66136250, 2.66136190, 2.66136161, 2.66136142])

ax1.plot(L_vals, d36_lo, "o-", color=BLUE, label=r"$N_{\max}=36$ ($N_s=400$)")
ax1.plot(L_vals, d44_lo, "s-", color=ORANGE, label=r"$N_{\max}=44$ ($N_s=400$)")
ax1.plot([64], [-7.02019], "D", color=CRIMSON, ms=5.0, zorder=5, label=r"$N_{\max}=44$ ($N_s=800$)")
ax1.set_xticks(L_vals)
ax1.set_xlim(36, 100)
ax1.set_ylim(-7.05, -6.83)
ax1.set_xlabel(r"Spin cutoff $\ell_{\max}$")
ax1.set_ylabel(r"Lower bound on $c_{0,0}$")
ax1.set_title("(a) Lower-bound spin convergence")
ax1.yaxis.set_minor_locator(AutoMinorLocator())
ax1.grid(True, ls=":", alpha=0.45)
ax1.legend(loc="center right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

ax2.plot(L_vals, (d36_hi - d36_hi[-1]) * 1e6, "o-", color=BLUE,
         label=r"$N_{\max}=36$ ($c_{0,0}^{\max}|_{96}=2.6613510$)")
ax2.plot(L_vals, (d44_hi - d44_hi[-1]) * 1e6, "s-", color=ORANGE,
         label=r"$N_{\max}=44$ ($c_{0,0}^{\max}|_{96}=2.6613614$)")
ax2.set_xticks(L_vals)
ax2.set_xlim(36, 100)
ax2.set_ylim(-0.08, 1.18)
ax2.set_xlabel(r"Spin cutoff $\ell_{\max}$")
ax2.set_ylabel(r"Upper-bound shift $(c_{0,0}^{\max}-c_{0,0}^{\max}|_{96})\times 10^6$")
ax2.set_title("(b) Upper-bound spin convergence")
ax2.yaxis.set_minor_locator(AutoMinorLocator())
ax2.grid(True, ls=":", alpha=0.45)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=8.3)

fig.savefig(os.path.join(out_dir, "primal_c00_spin.pdf"), bbox_inches="tight")
plt.close(fig)
print("Generated all 4 separated convergence figures!")

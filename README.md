# Crossing-Symmetric Dispersive Dual Bounds on the 4D Scalar $S$-Matrix

Code, final numerical datasets, and figure-reproduction scripts accompanying:

> **Yongjun Xu**, *Crossing-Symmetric Dispersive Dual Bounds on the 4D Scalar $S$-Matrix* (2026).

This repository provides:
- **`dual/`**: Manifestly crossing-symmetric fixed-$a$ Auberson–Khuri dispersive dual solver (1D $c_{0,0}$ bounds, convergence checks, extremal partial-wave reconstruction, and the $d_1$-adaptive 2D $(c_{0,0}, m^4 c_{1,0})$ scan `run_dual_2d_v2.py`).
- **`primal/`**: Re-implementation of the crossing-symmetric two-channel Blaschke primal bootstrap (1D $c_{0,0}$ convergence, 2D $(c_{0,0}, m^4 c_{1,0})$ scan `run_primal_2d.py`, and high-precision partial-wave/cross-section extraction).
- **`data/`**: All final numerical datasets used to produce every plot in the paper:
  - `data/region_2d/dual_v2/` — 40 adaptive-angle fixed-$a$ dual supporting half-spaces ($N=6, N_s=256, \ell_{\max}=16$).
  - `data/region_2d/primal/` — 47 feasible two-channel primal boundary points ($N_{\max}=44, \ell_{\max}=64$).
  - `data/region_2d/fixed_t_dual_2605.json` — 2D fixed-$t$ dual boundary from Elias Miró, Guerrieri, and Gümüş (arXiv:2605.06613), converted to our convention $c_{1,0} = 2\,c_{1,0}^{[2605.06613]}$.
  - `data/waves_l0246.json` — Extremal partial-wave phase shifts $\delta_\ell(s)$ and moduli $|S_\ell(s)|$ for $\ell=0,2,4,6$ (Primal $N_{\max}=48, \ell_{\max}=64$ vs. Dual $N=10$).
  - `data/cross_sections_D48_N10.json` — Full-spin total scattering cross sections $m^2\sigma_{\rm tot}(s)$ (Primal $\ell\le 64$ vs. Dual $\ell\le 20$ on $s<s_b$).
  - `data/gap_analysis_v2.json` — Exact complementarity gap decomposition into inelasticity and phase-shift misalignment.
- **`plotting/`**: Self-contained Matplotlib scripts reproducing all 8 data figures directly from `data/`.
- **`figures/`**: Final vector PDF figures included in the manuscript.

## Quickstart: Reproducing All Figures

All figures can be regenerated directly from the included datasets with standard Python scientific packages (`numpy`, `scipy`, `matplotlib`):

```bash
python3 plotting/plot_convergence_1d.py
python3 plotting/plot_region_2d.py
python3 plotting/plot_extremal_waves.py
python3 plotting/plot_cross_sections.py
```

## Solver Dependencies (Full Numerical Runs)

Running the full high-precision dual or primal optimization pipelines from scratch requires:
- [`python-flint`](https://github.com/flintlib/python-flint) (256-bit `Arb` ball arithmetic for kernels, Froissart–Gribov projections, and cell moments)
- [`SDPX.rs`](https://github.com/yongjunx23-del/SDPX.rs) (128-bit arbitrary-precision conic interior-point solver for native $\mathcal{Q}_3$ SOCP)

## Benchmark Summary

| Method | $c_{0,0}$ lower bound | $c_{0,0}$ upper bound |
| :--- | :---: | :---: |
| Fixed-$a$ Dual ($N=10, N_s=2048, \ell_{\max}=48$) | $-7.380024$ | $+2.663386$ |
| Two-Channel Primal ($N_{\max}=48, \ell_{\max}=64, N_s=800$) | $-7.0616$ | $+2.661370$ |
| Primal $N_{\max}\to\infty$ extrapolation | $\simeq -7.33$ | $\simeq +2.66143$ |

## License

MIT License.

"""Summarize frozen-witness replays separately from the finite conic objectives."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullLocator

root = Path(__file__).resolve().parent / "results" / "degree_study"
rejected = {
    p.stem.split("-")[-1]
    for p in root.glob("pocket-*.json")
    if float(json.loads(p.read_text())["interval_cost_lower"]) > 50
}
records = []
for folder in ("standard", "extended", "spectral", "locality", "high_locality"):
    base = root / folder
    for point in sorted(base.glob("run-*/result.json")):
        r = json.loads(point.read_text())
        s = r["solver"]
        c = r["account"]
        name = point.parent.name
        key = f"{name}/result.json"
        estimates = []
        for replay in sorted(base.glob("review-*.json")):
            d = json.loads(replay.read_text())
            for x in d["results"]:
                if x["witness"] != key:
                    continue
                estimates.append(
                    dict(
                        job=replay.stem,
                        angular=d["angular"],
                        energy=d["cell"],
                        spin=d["spin"],
                        log_panels=d.get("log_panels", 0),
                        total=x["total"],
                        regions=x["regions"],
                    )
                )
        signs = {}
        for f in sorted(base.glob("signs-*.json")):
            signs.update(json.loads(f.read_text()).get(key, {}))
        records.append(
            dict(
                family=folder,
                threshold_focus=any(l[0] == "threshold-focus" for l in r["violations"]),
                rejected=name[4:].split(".")[0] in rejected,
                job=name[4:],
                dc=r["Dc"],
                dr=r["Dr"],
                grid=r["N"],
                spin=r["L"],
                side=r["side"],
                objective=s["objective"],
                status=s["status"],
                primal_residual=s["primal_residual"],
                dual_residual=s["dual_residual"],
                gap=abs(float(s["objective"]) - float(s["dual_objective"])),
                exchange_rounds=r["exchange_rounds"],
                account=c,
                replays=sorted(estimates, key=lambda v: (v["spin"], v["energy"])),
                spectral_checks=signs,
            )
        )
(root / "convergence.json").write_text(
    json.dumps(
        dict(
            certified_interval=None,
            normalization="M=T/(32*pi), m=1, positive objectives on both directions; lower direction is negated for c_00",
            coverage="Finite test spaces and partial UV band. Replay costs are quadrature estimates over finitely many even spins.",
            arithmetic="256-bit kernel assembly and 128-bit SDPX.rs, 16 solver threads, augmented KKT",
            trial_family="Global Jacobi/Legendre comparison runs. The later split charts were studied analytically.",
            runs=records,
        ),
        indent=2,
    )
    + "\n"
)
fields = [
    "family",
    "job",
    "dc",
    "dr",
    "grid",
    "spin",
    "side",
    "status",
    "threshold_focus",
    "rejected",
    "objective",
    "primal_residual",
    "dual_residual",
    "gap",
    "exchange_rounds",
    "threshold_charge",
    "finite_charge",
    "uv_fixed_charge",
    "uv_band_charge",
    "replay_cutoff",
    "replay_cost",
]
with (root / "convergence.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in records:
        row = {k: r[k] for k in fields if k in r}
        for field in ("finite", "threshold", "uv_fixed", "uv_band"):
            row[field + "_charge"] = r["account"][field]
        if r["replays"]:
            rep = r["replays"][-1]
            row["replay_cost"] = rep["total"]
            row["replay_cutoff"] = rep["spin"]
        w.writerow(row)
fig, axs = plt.subplots(3, 2, figsize=(10, 8.2), layout="constrained")
colors = {"standard": "#126480", "extended": "#b34d2d"}
for ax, sgn, title in zip(axs[0], [-1, 1], ["Lower direction", "Upper direction"]):
    for fam, label in [
        ("standard", "Original guard set"),
        ("extended", "Refined guard set"),
    ]:
        pts = sorted(
            (
                r
                for r in records
                if r["family"] == fam
                and 2 * r["dr"] == r["dc"]
                and r["side"] == sgn
                and r["grid"] == 256
                and r["spin"] == 24
            ),
            key=lambda r: r["dc"],
        )
        if pts:
            ax.plot(
                [r["dc"] for r in pts],
                [sgn * float(r["objective"]) for r in pts],
                "o-",
                color=colors[fam],
                lw=1.6,
                ms=4,
                label=label,
            )
        eligible = [
            r
            for r in pts
            if r["replays"] and abs(float(r["replays"][-1]["total"])) < 50
        ]
        off = [
            r for r in pts if r["replays"] and float(r["replays"][-1]["total"]) >= 50
        ]
        if off:
            ax.scatter(
                [r["dc"] for r in off],
                [sgn * float(r["objective"]) for r in off],
                facecolors="none",
                edgecolors="#342626",
                s=58,
                marker="s",
                label=(
                    "Off-scale replay"
                    if "Off-scale replay" not in ax.get_legend_handles_labels()[1]
                    else None
                ),
            )
        if eligible:
            ax.scatter(
                [r["dc"] for r in eligible],
                [sgn * float(r["replays"][-1]["total"]) for r in eligible],
                s=30,
                marker="x",
                color=colors[fam],
                label="Frozen-weight integral" if fam == "standard" else None,
            )
    ax.set_title(title)
    ax.set_xlabel(r"External degree $D_c$  ($D_\mathcal{R}=D_c/2$)")
    ax.set_ylabel("Signed objective or integral")
    if sgn == 1:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_yticks([2.8, 4, 10, 20])
        ax.set_yticklabels(["2.8", "4", "10", "20"])
        ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(fontsize=8)
for ax, var, title in zip(
    axs[1], ["grid", "spin"], ["Energy refinement", "Spin refinement"]
):
    for sg, label, color in [
        (1, "Upper direction", "#126480"),
        (-1, "Lower direction", "#a54535"),
    ]:
        ps = sorted(
            (
                r
                for r in records
                if r["family"] == "standard"
                and r["side"] == sg
                and r["dc"] == 10
                and r["spin" if var == "grid" else "grid"]
                == (24 if var == "grid" else 256)
            ),
            key=lambda r: r[var],
        )
        ref = next(
            (
                float(r["objective"])
                for r in ps
                if r[var] == (256 if var == "grid" else 24)
            ),
            None,
        )
        if ref is not None:
            ax.plot(
                [r[var] for r in ps],
                [1e3 * (float(r["objective"]) - ref) for r in ps],
                "o-",
                ms=4,
                label=label,
                color=color,
            )
    ax.axhline(0, lw=0.6, color="#777777")
    ax.set_title(title + r" at $(10,5)$")
    ax.set_ylabel(r"Objective change ($10^{-3}$)")
    ax.set_xlabel(r"$N_\beta$" if var == "grid" else r"$\ell_{\max}$")
    if var == "grid":
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(ScalarFormatter())
    if var == "spin":
        ax.set_xticks([16, 24, 32, 40])
    ax.legend(fontsize=8)
for ax, sg, title in zip(
    axs[2], [-1, 1], ["Locality refinement, lower", "Locality refinement, upper"]
):
    for thick, color, label in [
        (False, "#397251", "Original threshold rows"),
        (True, "#684e86", "Refined threshold rows"),
    ]:
        ps = sorted(
            (
                r
                for r in records
                if r["family"] == "locality"
                and r["threshold_focus"] == thick
                and r["side"] == sg
                and r["grid"] == 256
                and r["spin"] == 32
            ),
            key=lambda r: r["dr"],
        )
        if not ps:
            continue
        ax.plot(
            [r["dr"] for r in ps],
            [sg * float(r["objective"]) for r in ps],
            "o-",
            color=color,
            label=label,
            ms=4,
        )
        qs = [r for r in ps if r["replays"] and float(r["replays"][-1]["total"]) < 50]
        if qs:
            ax.scatter(
                [r["dr"] for r in qs],
                [sg * float(r["replays"][-1]["total"]) for r in qs],
                marker="x",
                color=color,
            )
        off = [r for r in ps if r["replays"] and float(r["replays"][-1]["total"]) >= 50]
        if off:
            ax.scatter(
                [r["dr"] for r in off],
                [sg * float(r["objective"]) for r in off],
                facecolors="none",
                edgecolors="#342626",
                s=58,
                marker="s",
                label=(
                    "Off-scale replay"
                    if "Off-scale replay" not in ax.get_legend_handles_labels()[1]
                    else None
                ),
            )
    high = sorted(
        (r for r in records if r["family"] == "high_locality" and r["side"] == sg),
        key=lambda r: r["dr"],
    )
    if high:
        ax.plot(
            [r["dr"] for r in high],
            [sg * float(r["objective"]) for r in high],
            "d--",
            color="#253f72",
            ms=4,
            label="Higher quadrature, refined rows",
        )
        for r in high:
            if r["replays"]:
                ax.scatter(
                    r["dr"],
                    sg * float(r["replays"][-1]["total"]),
                    marker="x",
                    color="#253f72",
                )
    if ax.lines:
        ax.legend(fontsize=8)
    ax.set_xticks([8, 10, 12, 14, 16, 18, 20] if high else [8, 10, 12, 14, 16])
    ax.set_title(title + r" at $D_c=8$")
    ax.set_xlabel(r"$D_{\mathcal{R}}$")
    ax.set_ylabel("Signed objective or integral")
for ax in axs.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
fig.savefig(root / "convergence.pdf", bbox_inches="tight")

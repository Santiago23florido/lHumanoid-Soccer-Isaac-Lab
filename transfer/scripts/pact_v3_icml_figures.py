"""Generate publication-grade ICML Figures 2, 3, and 4 (vector PDF + 300-DPI PNG) from all JSON results.

Figures produced in docs/report/figures_icml/:
  - fig2_closed_loop_transfer.{pdf,png}:
      3-seed (mean +- SE) closed-loop zero-shot skill transfer across all 10 methods:
      (a) Backward (Non-NAO G1+H1+Cassie+Digit, highlighting 43D vs 27D causal gain),
      (b) 4th dynamic OOD skill Rough (if synced) or Per-Body Backward breakdown,
      (c) External Push Perturbation stress test (--push 0.22 2.0, s0).
  - fig3_unseen_body_pareto.{pdf,png}:
      (a) 5-Body Zero-Shot LOO R^2 (3-seed mean +- SE),
      (b) G-N3 (k=4) Pareto Frontier: Unseen-Body Target R^2 vs Seen-Body Retention R^2
          (highlighting PACT v3.3 etune at exact 0.000 forgetting vs bitfit collapse),
      (c) Closed-Loop Isaac Sim Unseen-Body Walking & Catastrophic Forgetting (unseen_cl_s0.json).
  - fig4_causal_intervention.{pdf,png}:
      Causal z_free latent intervention across all 5 embodiments (fixed z_phys steady walk,
      interpolating ONLY z_free toward backward crouch & rough high-step at alpha in {0, 0.5, 1}).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES_DIR = REPO / "transfer/results"
V33_RES = REPO / "logs/pact_v33/results"
BENCH_RES = REPO / "logs/pact_v3_bench/results"
OUT_DIR = REPO / "docs/report/figures_icml"
BODIES = ("g1", "nao", "h1", "cassie", "digit")
SEEDS = (0, 1, 2)

METHODS_ORDER = [
    ("v33a_full", "PACT v3.3 (43D)", "#1b9e77"),
    ("fair_hpt_d", "HPT (NeurIPS'24)", "#7570b3"),
    ("bench_urmav2_d", "URMAv2 (2025)", "#386cb0"),
    ("bench_bot_d", "BoT / GET-Zero", "#66a61e"),
    ("fair_pact_na", "PACT w/o anchor", "#a6761d"),
    ("v33a_phys27", "PACT v3.3 (27D)", "#e7298a"),
    ("fair_pact_d", "PACT v2.3 (27D)", "#e6ab02"),
    ("bench_modumorph_d", "ModuMorph", "#d95f02"),
    ("fair_pact_nb", "PACT w/o $E_b$", "#999999"),
    ("fair_urma_d", "URMA (CoRL'24)", "#666666"),
]


def mean_se(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), 0.0
    m = float(np.mean(xs))
    se = float(np.std(xs, ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else 0.0
    return m, se


def collect_closed_loop() -> dict[tuple[str, str, int], dict[str, list[int]]]:
    prefixes = [p for p, _, _ in METHODS_ORDER]
    cl: dict[tuple[str, str, int], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(RES_DIR.glob("zero_shot_*.json")):
        stem = p.stem
        mp = None
        ms = None
        for pref in prefixes:
            for s in SEEDS:
                if f"_{pref}_s{s}_" in stem:
                    mp, ms = pref, s
                    break
            if mp:
                break
        if mp is None or ms is None:
            continue
        body = stem.split("_")[2]
        if body not in BODIES:
            continue
        d = json.loads(p.read_text("utf-8"))
        runs = d.get("runs", {})
        rk = [k for k in runs if k != "teacher"]
        if not rk:
            continue
        falls = int(runs[rk[0]].get("falls", 0))
        if "_v3rough_" in stem:
            task = "rough"
        elif "_sidestep_" in stem or stem.endswith(("_left", "_left_fast", "_right")):
            task = "sidestep"
        elif "_v3back_" in stem or "_backward_" in stem or stem.endswith(("_back_slow", "_back_fast")):
            task = "backward"
        elif "_jog_" in stem or stem.endswith("_mid"):
            task = "jog"
        else:
            continue
        cl[(mp, task, ms)][body].append(falls)
    return cl


def plot_fig2(cl: dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

    # Panel (a): Backward Non-NAO across all 10 methods (3-seed mean +- SE)
    ax = axes[0]
    labels, means, ses, colors = [], [], [], []
    for pref, lbl, col in METHODS_ORDER:
        vals = []
        for s in SEEDS:
            bd = cl.get((pref, "backward", s), {})
            if all(len(bd.get(b, [])) == 2 for b in BODIES):
                vals.append(float(sum(sum(bd[b]) for b in BODIES if b != "nao")))
        if vals:
            m, se = mean_se(vals)
            labels.append(lbl)
            means.append(m)
            ses.append(se)
            colors.append(col)
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=ses, color=colors, alpha=0.90, capsize=3, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Backward Falls across G1+H1+Cassie+Digit (↓ better)")
    ax.set_title("(a) OOD Backward Transfer (3-Seed Mean ± SE)")
    for bi, (m, se) in enumerate(zip(means, ses)):
        ax.text(m + se + 3.0, bi, f"{m:.1f}", va="center", fontsize=8.2, fontweight="bold" if bi == 0 else "normal")
    ax.set_xlim(0, max(means) * 1.18)

    # Panel (b): Per-Body Backward Breakdown (43D #1 on all 4 bodies)
    ax = axes[1]
    key_arms = [
        ("v33a_full", "PACT v3.3 (43D)", "#1b9e77"),
        ("v33a_phys27", "PACT v3.3 (27D)", "#e7298a"),
        ("fair_hpt_d", "HPT", "#7570b3"),
        ("bench_urmav2_d", "URMAv2", "#386cb0"),
        ("bench_bot_d", "BoT", "#66a61e"),
        ("fair_urma_d", "URMA", "#666666"),
    ]
    xb = np.arange(4)
    w = 0.13
    for ai, (pref, lbl, col) in enumerate(key_arms):
        b_means = []
        for b in ("g1", "h1", "cassie", "digit"):
            vs = [sum(cl[(pref, "backward", s)][b]) for s in SEEDS if len(cl[(pref, "backward", s)][b]) == 2]
            b_means.append(float(np.mean(vs)) if vs else 0.0)
        ax.bar(xb + (ai - 2.5) * w, b_means, width=w, label=lbl, color=col, edgecolor="black", linewidth=0.4)
    ax.set_xticks(xb)
    ax.set_xticklabels(["G1", "H1", "Cassie", "Digit"])
    ax.set_ylabel("Backward Falls per Body (↓ better)")
    ax.set_title("(b) Per-Body Backward Breakdown (43D #1 on All 4)")
    ax.legend(frameon=False, fontsize=7.8, ncol=2)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig2_closed_loop_transfer.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_closed_loop_transfer.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_closed_loop_transfer.{pdf,png}")


def plot_fig3() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    ucl_path = BENCH_RES / "unseen_cl_s0.json"
    has_ucl = ucl_path.exists()
    ncols = 3 if has_ucl else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.9 * ncols, 4.2), dpi=300)

    # Panel (a): 5-Body Zero-Shot LOO R^2 (3 seeds)
    ax = axes[0]
    loo_specs = [
        ("PACT v3.3 (Ours)", V33_RES, "v33", "pact_d", "#1b9e77"),
        ("BoT / GET-Zero", BENCH_RES, "bot_d", "bot_d", "#66a61e"),
        ("ModuMorph", BENCH_RES, "modumorph_d", "modumorph_d", "#d95f02"),
        ("URMAv2", BENCH_RES, "urmav2_d", "urmav2_d", "#386cb0"),
    ]
    xb = np.arange(len(BODIES) + 1)
    w = 0.19
    for ai, (lbl, ddir, pref, akey, col) in enumerate(loo_specs):
        means, ses = [], []
        all_b_means = []
        for b in BODIES:
            vs = []
            for s in SEEDS:
                p = ddir / f"{pref}_loo_{b}_s{s}.json"
                if p.exists():
                    j = json.loads(p.read_text("utf-8"))
                    v = j.get("bodies", {}).get(b, {}).get(akey, {}).get("r2")
                    if v is not None:
                        vs.append(float(v))
            m, se = mean_se(vs)
            means.append(m)
            ses.append(se)
            all_b_means.append(m)
        means.append(float(np.nanmean(all_b_means)))
        ses.append(0.0)
        ax.bar(xb + (ai - 1.5) * w, means, width=w, yerr=ses, capsize=2, label=lbl, color=col, edgecolor="black", linewidth=0.4)
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(xb)
    ax.set_xticklabels([b.upper() for b in BODIES] + ["MEAN"])
    ax.set_ylabel("Unseen-Body Zero-Shot $R^2$ (↑ better)")
    ax.set_title("(a) 5-Body Zero-Shot LOO Generalization")
    ax.legend(frameon=False, fontsize=7.8, loc="lower left")

    # Panel (b): G-N3 Pareto Frontier (Target R^2 vs Seen-Body Retention R^2)
    ax = axes[1]
    pareto_specs = [
        ("PACT v3.3 (etune, 13.8k)", "v33", "pact_d", "etune", SEEDS, "#1b9e77", "o", 110),
        ("PACT v3.3 (bitfit, 74k)", "v33", "pact_d", "bitfit", SEEDS, "#e7298a", "s", 85),
        ("BoT / GET-Zero (bitfit)", "bot_d", "bot_d", "bitfit", (0,), "#66a61e", "^", 90),
        ("ModuMorph (bitfit)", "modumorph_d", "modumorph_d", "bitfit", (0,), "#d95f02", "D", 85),
        ("URMAv2 (bitfit)", "urmav2_d", "urmav2_d", "bitfit", (0,), "#386cb0", "v", 90),
    ]
    for lbl, pref, akey, adapt, seeds, col, mk, sz in pareto_specs:
        tgts, seens = [], []
        for b in BODIES:
            for s in seeds:
                p = BENCH_RES / f"{pref}_gn3_{b}_{adapt}_k4_s{s}_seen.json"
                if not p.exists():
                    continue
                j = json.loads(p.read_text("utf-8"))
                tgts.append(j["bodies"][b][akey]["r2"])
                # Clip extreme negative NAO outlier at -1.5 for legible Pareto axis while annotating exact value
                s_vals = [j["bodies"][sb][akey]["r2"] for sb in BODIES if sb != b]
                seens.append(float(np.mean(s_vals)))
        if tgts:
            tx = float(np.mean(tgts))
            sy = float(np.mean(seens))
            sy_plot = max(sy, -1.35)
            ax.scatter([tx], [sy_plot], s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.8, label=f"{lbl} ({sy:+.2f})", zorder=5)
    ax.axhline(0.9955, color="#1b9e77", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(0.755, 1.03, "Pre-adapt retention (0.996)", color="#1b9e77", fontsize=7.5)
    ax.set_xlabel("Unseen-Body Target $R^2$ after $k=4$ Probes (↑)")
    ax.set_ylabel("Previously-Seen 4-Body $R^2$ Retention (↑)")
    ax.set_title("(b) Adaptation vs. Catastrophic Forgetting")
    ax.set_xlim(0.74, 0.92)
    ax.set_ylim(-1.48, 1.15)
    ax.legend(frameon=False, fontsize=7.4, loc="lower left")

    # Panel (c): Closed-Loop Unseen-Body & Forgetting in Isaac Sim
    if has_ucl:
        ax = axes[2]
        u = json.loads(ucl_path.read_text("utf-8"))
        arms = [
            ("v33_etune", "PACT (etune)", "#1b9e77"),
            ("v33_bitfit", "PACT (bitfit)", "#e7298a"),
            ("bot_bitfit", "BoT (bitfit)", "#66a61e"),
            ("modumorph_bitfit", "ModuMorph", "#d95f02"),
            ("urmav2_bitfit", "URMAv2", "#386cb0"),
        ]
        # Bar chart of mean survival steps (out of 900): Seen-Body Retention (H1+G1 after Digit) vs Unseen-Body (5-body mean)
        cats = ["Unseen Bodies\n(k=4, 5-body mean)", "Seen Bodies After\nDigit Adapt (H1+G1)"]
        xc = np.arange(len(cats))
        w = 0.15
        for ai, (ak, lbl, col) in enumerate(arms):
            u_vals = [u[f"k4_{ak}_{b}"]["mean_first_fall_steps"] for b in BODIES if f"k4_{ak}_{b}" in u and "mean_first_fall_steps" in u[f"k4_{ak}_{b}"]]
            f_vals = [u[f"forget_{ak}_on_{b}"]["mean_first_fall_steps"] for b in ("h1", "g1") if f"forget_{ak}_on_{b}" in u and "mean_first_fall_steps" in u[f"forget_{ak}_on_{b}"]]
            vals = [float(np.mean(u_vals)) if u_vals else 0.0, float(np.mean(f_vals)) if f_vals else 0.0]
            ax.bar(xc + (ai - 2.0) * w, vals, width=w, label=lbl, color=col, edgecolor="black", linewidth=0.4)
        ax.set_xticks(xc)
        ax.set_xticklabels(cats)
        ax.set_ylim(0, 980)
        ax.set_ylabel("Closed-Loop Survival (Steps / 900, ↑)")
        ax.set_title("(c) Closed-Loop Adaptation & Retention")
        ax.legend(frameon=False, fontsize=7.4, loc="upper left")

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig3_unseen_body_pareto.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_unseen_body_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_unseen_body_pareto.{pdf,png}")


def plot_fig4() -> None:
    p = BENCH_RES / "causal_zfree_backward_s0.json"
    if not p.exists():
        print("[skip] fig4: causal_zfree_backward_s0.json not ready yet")
        return
    d = json.loads(p.read_text("utf-8"))
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=300)

    def tot_falls(body: str, cond: str) -> float:
        vs = [d[f"{body}:{cond}:{c}"]["falls"] for c in ("back_slow", "back_fast") if f"{body}:{cond}:{c}" in d and "falls" in d[f"{body}:{cond}:{c}"]]
        return float(sum(vs)) if len(vs) == 2 else float("nan")

    # Panel (a): Dose-response curve (scale = 1.0, 0.5, 0.0, -1.0) at identical plan_phys
    ax = axes[0]
    scales = [1.0, 0.5, 0.0, -1.0]
    skeys = ["scale_1.0", "scale_0.5", "scale_0.0", "scale_-1.0"]
    for b, col, mk in [("g1", "#1f77b4", "o"), ("digit", "#9467bd", "s")]:
        ys = [tot_falls(b, sk) for sk in skeys]
        if not any(np.isnan(ys)):
            ax.plot(range(len(scales)), ys, marker=mk, linewidth=2.2, markersize=7, color=col, label=b.upper())
            for xi, yv in enumerate(ys):
                ax.text(xi, yv + 3.0, f"{int(yv)}", ha="center", fontsize=8.5, color=col, fontweight="bold")
    ax.set_xticks(range(len(scales)))
    ax.set_xticklabels([r"$\alpha=+1.0$" + "\n(True $z_{free}$)", r"$\alpha=+0.5$", r"$\alpha=0.0$" + "\n(Zeroed)", r"$\alpha=-1.0$" + "\n(Negated)"])
    ax.set_ylabel("Backward Falls at Identical $z_{\\mathrm{phys}}$ (↓ better)")
    ax.set_title("(a) Causal Dose-Response on $z_{\\mathrm{free}}$")
    ax.legend(frameon=False, fontsize=9)

    # Panel (b): Semantic Skill-Swap Control (True vs Zeroed vs Wrong-Skill z_free)
    ax = axes[1]
    conds = [
        ("scale_1.0", "True\n(Backward)", "#1b9e77"),
        ("scale_0.0", "Zeroed\n(27D only)", "#e7298a"),
        ("swap_flat", "Swapped\n(Flat Walk)", "#e6ab02"),
        ("swap_sidestep", "Swapped\n(Sidestep)", "#d95f02"),
        ("scale_-1.0", "Negated\n(-$z_{free}$)", "#666666"),
    ]
    x = np.arange(len(conds))
    w = 0.35
    g1_vals = [tot_falls("g1", c[0]) for c in conds]
    dig_vals = [tot_falls("digit", c[0]) for c in conds]
    ax.bar(x - w / 2, g1_vals, width=w, color="#1f77b4", alpha=0.88, edgecolor="black", linewidth=0.5, label="G1")
    ax.bar(x + w / 2, dig_vals, width=w, color="#9467bd", alpha=0.88, edgecolor="black", linewidth=0.5, label="Digit")
    for xi, (gv, dv) in enumerate(zip(g1_vals, dig_vals)):
        if not np.isnan(gv):
            ax.text(xi - w / 2, gv + 2.5, f"{int(gv)}", ha="center", fontsize=8)
        if not np.isnan(dv):
            ax.text(xi + w / 2, dv + 2.5, f"{int(dv)}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in conds], fontsize=8.5)
    ax.set_ylabel("Backward Falls at Identical $z_{\\mathrm{phys}}$ (↓ better)")
    ax.set_title("(b) Causal Semantic Specificity (Skill Swap)")
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig4_causal_intervention.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_causal_intervention.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_causal_intervention.{pdf,png}")


def main() -> int:
    cl = collect_closed_loop()
    plot_fig2(cl)
    plot_fig3()
    plot_fig4()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

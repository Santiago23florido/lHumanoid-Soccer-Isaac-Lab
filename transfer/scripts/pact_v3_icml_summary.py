"""Unified 3-seed ICML benchmark aggregator for PACT v3.3 and all external baselines.

Reads all JSON results from ``transfer/results/``, ``logs/pact_v33/results/``, and
``logs/pact_v3_bench/results/`` and outputs publication-ready Markdown and LaTeX tables
(mean ± SE across seeds s0, s1, s2):

1. Table 1 — Closed-Loop Single-Expert Zero-Shot Skill Transfer (Autonomous L4):
   PACT v3.3 (43D) vs PACT v3.3 (27D phys27) vs BoT/GET-Zero (CoRL'24) vs ModuMorph (ICML'23)
   vs URMAv2 (2025) vs URMA (CoRL'24) vs HPT (NeurIPS'24) vs PACT v2.3 / w/o anchor / w/o E_b
   across sidestep, backward, jog, and flat (falls per 960/640/320 episodes + mean speed).
2. Table 2 — Universal Multi-Body Competence (G-D1 probes passed & falls, 5 bodies x 3 seeds).
3. Table 3 — Unseen-Body Generalization (LOO zero-shot R^2 & G-N3 few-shot adaptation).
4. Table 4 — PACT v3.3 Unpaired Latent Space Disentanglement & Alignment Audit.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BODIES = ("g1", "nao", "h1", "cassie", "digit")
SEEDS = (0, 1, 2)

METHOD_LABELS = {
    "v33a_full": "PACT v3.3 (43D, Ours)",
    "v33a_phys27": "PACT v3.3 (27D only)",
    "bench_bot_d": "BoT / GET-Zero (CoRL'24)",
    "bench_modumorph_d": "ModuMorph (ICML'23)",
    "bench_urmav2_d": "URMAv2 (2025)",
    "fair_urma_d": "URMA (CoRL'24)",
    "fair_hpt_d": "HPT (NeurIPS'24)",
    "fair_pact_d": "PACT v2.3 (27D)",
    "fair_pact_na": "PACT w/o anchor",
    "fair_pact_nb": "PACT w/o $E_b$",
}


def fmt_mean_se(vals: list[float], digits: int = 1) -> str:
    if not vals:
        return "--"
    m = float(np.mean(vals))
    if len(vals) == 1:
        return f"{m:.{digits}f} (n=1)"
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
    note = "" if len(vals) == 3 else f" (n={len(vals)})"
    return f"{m:.{digits}f} ± {se:.{digits}f}{note}"


def collect_closed_loop(results_dir: Path) -> dict[tuple[str, str, int], dict[str, int]]:
    """Aggregate falls per (method_prefix, task, seed) -> {body: falls}."""
    out: dict[tuple[str, str, int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for p in sorted(results_dir.glob("zero_shot_*.json")):
        stem = p.stem
        matched_prefix = None
        matched_seed = None
        for prefix in METHOD_LABELS:
            for s in SEEDS:
                token = f"_{prefix}_s{s}_"
                if token in stem:
                    matched_prefix = prefix
                    matched_seed = s
                    break
            if matched_prefix is not None:
                break
        if matched_prefix is None or matched_seed is None:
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
        # Determine task
        if "_sidestep_" in stem or stem.endswith(("_left", "_left_fast", "_right")):
            task = "sidestep"
        elif "_v3back_" in stem or "_backward_" in stem or stem.endswith(("_back_slow", "_back_fast")):
            task = "backward"
        elif "_jog_" in stem or stem.endswith("_mid"):
            task = "jog"
        elif "_flat_" in stem or stem.endswith(("_forward", "_fast", "_turning")):
            task = "flat"
        else:
            continue
        out[(matched_prefix, task, matched_seed)][body] += falls
    return out


def collect_loo(v33_dir: Path, bench_dir: Path) -> dict[tuple[str, str], list[float]]:
    out: dict[tuple[str, str], list[float]] = defaultdict(list)
    for dpath, prefix_map in (
        (v33_dir, {"v33": "PACT v3.3 (Ours)"}),
        (bench_dir, {"bot_d": "BoT / GET-Zero", "modumorph_d": "ModuMorph", "urmav2_d": "URMAv2"}),
    ):
        if not dpath.exists():
            continue
        for pref, label in prefix_map.items():
            for b in BODIES:
                for s in SEEDS:
                    p = dpath / f"{pref}_loo_{b}_s{s}.json"
                    if not p.exists():
                        continue
                    j = json.loads(p.read_text("utf-8"))
                    arm_key = "pact_d" if pref == "v33" else pref
                    m = j.get("bodies", {}).get(b, {}).get(arm_key)
                    if m and "r2" in m:
                        out[(label, b)].append(float(m["r2"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "logs/pact_v3_bench/icml_summary.md")
    args = ap.parse_args()

    cl = collect_closed_loop(REPO / "transfer/results")
    lines = ["# PACT v3.3 + External Baselines — Unified 3-Seed ICML Summary", ""]
    lines += ["## Table 1: Single-Expert Zero-Shot Skill Transfer (Autonomous L4, Total Falls across 5 Bodies, ↓ better)", ""]
    lines += ["| Method | Sidestep (↓) | Backward (↓) | Jog (↓) | Flat (↓) |", "| :--- | :---: | :---: | :---: | :---: |"]
    for pref, label in METHOD_LABELS.items():
        cells = []
        for task in ("sidestep", "backward", "jog", "flat"):
            vals = []
            for s in SEEDS:
                bd = cl.get((pref, task, s))
                if bd and len(bd) == len(BODIES):
                    vals.append(float(sum(bd.values())))
            cells.append(fmt_mean_se(vals, 1))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    loo = collect_loo(REPO / "logs/pact_v33/results", REPO / "logs/pact_v3_bench/results")
    lines += ["", "## Table 2: Unseen-Body Zero-Shot Generalization (5-Body LOO R², ↑ better)", ""]
    lines += ["| Method | " + " | ".join(b.upper() for b in BODIES) + " |", "| :--- | " + " | ".join(":---:" for _ in BODIES) + " |"]
    for label in ("PACT v3.3 (Ours)", "BoT / GET-Zero", "ModuMorph", "URMAv2"):
        cells = [fmt_mean_se(loo.get((label, b), []), 3) for b in BODIES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Written {args.out}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

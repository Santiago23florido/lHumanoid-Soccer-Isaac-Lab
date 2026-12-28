"""Read gate G-D1: the shared PACT policy against each body's own tracker, probe by probe.

Each DAgger round's capture (``pact_dagger.sh``) is scored like the trackers' map stage
(``evaluate_competence.py``) on the same 71 gait probes, so the two scores pair by probe.
Per body and round:

- probes passed, PACT and tracker, for the grid, the manoeuvres, the twins and all;
- the paired difference PACT − tracker in probes passed, with its bootstrap SE over
  probes (the unit both scores share);
- falls (summed over the probes' environments), PACT − tracker, SE over probes.

Registered criterion (prereg, G-D1): on every body, competence within 2 SE of the
tracker's (PACT − tracker ≥ −2 SE, read on the grid and on all probes) and falls no more
than the tracker's + 2 SE. Only representable probes count.

Usage::

    python transfer/scripts/pact_gate_d1_read.py --tag main
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(REPO / "transfer" / "scripts"))

from body_conditions import TEACHERS, registry  # noqa: E402

BODIES = tuple(registry(TEACHERS))
GROUPS = ("grid", "manoeuvre", "twin")


def probe_table(path: Path, min_duty: float = 0.0) -> dict[str, dict]:
    """Representable probes whose asked duty (mean of the feet) is at least ``min_duty``
    (0.55: the walking family the paper is scoped to; 0: every probe)."""
    probes = json.loads(path.read_text("utf-8"))["probes"]
    return {
        p["name"]: p
        for p in probes
        if p.get("representable", True) and float(np.mean(p["duty"])) >= min_duty
    }


def paired(student: dict, teacher: dict, names: list[str], key, draws: int, seed: int):
    """``(student sum, teacher sum, difference, bootstrap SE)`` of ``key`` over ``names``."""
    s = np.array([float(key(student[n])) for n in names])
    t = np.array([float(key(teacher[n])) for n in names])
    d = s - t
    if len(d) == 0:
        return 0.0, 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(draws, len(d)))].sum(1)
    return float(s.sum()), float(t.sum()), float(d.sum()), float(boots.std(ddof=1))


def read(
    tag: str,
    draws: int,
    seed: int,
    min_duty: float = 0.0,
    teachers: str = "transfer/results/icml_competence_{body}.json",
    results: str = "transfer/results",
) -> dict:
    report: dict = {
        "gate": "G-D1", "tag": tag, "bootstrap": draws, "min_duty": min_duty,
        "teachers": teachers, "bodies": {},
    }  # fmt: skip
    res_base = Path(results)
    res_dir = res_base if res_base.is_absolute() else (REPO / res_base)
    for body in BODIES:
        variant = registry(TEACHERS)[body]["variant"]
        teacher_path = REPO / teachers.format(body=body, variant=variant)
        rounds = sorted(
            res_dir.glob(f"icml_gate_d1_{tag}_r*_{body}.json"),
            key=lambda p: int(p.stem.split("_r")[-1].split("_")[0]),
        )
        if not teacher_path.exists() or not rounds:
            continue
        teacher = probe_table(teacher_path, min_duty)
        entry: dict = {"tracker": str(teacher_path.relative_to(REPO)), "rounds": {}}
        for path in rounds:
            k = int(path.stem.split("_r")[-1].split("_")[0])
            student = probe_table(path, min_duty)
            names = sorted(set(student) & set(teacher))
            cap_rel = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
            row: dict = {"capture_score": cap_rel}
            for group in (*GROUPS, "all"):
                chosen = [n for n in names if group == "all" or student[n]["group"] == group]
                s, t, d, se = paired(student, teacher, chosen, lambda p: p["passes"], draws, seed)
                row[group] = {"pact": s, "tracker": t, "diff": d, "se": se, "probes": len(chosen)}
            s, t, d, se = paired(student, teacher, names, lambda p: p["falls"], draws, seed)
            row["falls"] = {"pact": s, "tracker": t, "diff": d, "se": se}
            competent = all(row[g]["diff"] >= -2 * row[g]["se"] for g in ("grid", "all"))
            safe = row["falls"]["diff"] <= 2 * row["falls"]["se"]
            row["passes"] = bool(competent and safe)
            entry["rounds"][k] = row
        report["bodies"][body] = entry
    last = {b: e["rounds"][max(e["rounds"])] for b, e in report["bodies"].items()}
    report["passes_last_round"] = bool(last) and all(r["passes"] for r in last.values())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", default="main")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--min-duty", type=float, default=0.0, help="0.55: the walking probes only")
    parser.add_argument(
        "--teachers",
        default="transfer/results/icml_competence_{body}.json",
        help="the reference probe scores, e.g. the final teachers' "
        "transfer/results/icml_teacher_{body}_{variant}_probes.json",
    )
    parser.add_argument("--results", default="transfer/results", help="where the rounds' scores are")
    args = parser.parse_args()
    report = read(args.tag, args.bootstrap, args.seed, args.min_duty, args.teachers, args.results)
    output = args.output or REPO / f"transfer/results/icml_gate_d1_{args.tag}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for body, entry in report["bodies"].items():
        for k, row in entry["rounds"].items():
            cells = "  ".join(
                f"{g} {row[g]['pact']:.0f}/{row[g]['tracker']:.0f} "
                f"({row[g]['diff']:+.0f} ± {row[g]['se']:.1f})"
                for g in (*GROUPS, "all")
            )
            falls = row["falls"]
            print(
                f"{body:7s} r{k}: {cells}  falls {falls['pact']:.0f}/{falls['tracker']:.0f} "
                f"({falls['diff']:+.0f} ± {falls['se']:.1f})  {'PASS' if row['passes'] else '-'}"
            )
    print(f"G-D1 ({args.tag}), last round, every body: {report['passes_last_round']}")
    print(f"written {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

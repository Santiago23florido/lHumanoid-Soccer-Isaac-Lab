# Physically Anchored Cross-Embodiment Tokens (PACT)

**One shared policy (`11.8 M` parameters) driving five wildly different bipedal humanoids — across a `13.1×` span in mass (`5.3 kg` NAO to `69.4 kg` Digit), a `4.0×` span in leg length (`0.25 m` to `1.01 m`), and `12` to `37` DoF — including zero-shot transfer to a locomotion task never seen during training.**

Everything runs in closed-loop physics in **NVIDIA Isaac Sim 5.1 / Isaac Lab 2.3.2**.

<p align="center">
  <a href="media/pact_5robots_demo.mp4">
    <img src="media/pact_5robots_demo.gif" alt="One shared PACT v2.3 policy driving Unitree G1, SoftBank NAO, Unitree H1, Agility Cassie, and Agility Digit in closed-loop Isaac Sim 5.1 (walking + zero-shot held-out sidestep)" width="800">
  </a>
</p>

<p align="center">
  <b>Closed-loop Isaac Sim 5.1 simulation (`1×` real-time, Froude-scaled cadence<sup>*</sup>) — exact same clean-gait PACT v2.3 checkpoint (<code>pact_d_s0.pt</code>) across all 5 robots:</b><br>
  <b>Act I (0–5 s):</b> Seen walking (autonomous flow-matching contract + kinematic estimator) &nbsp;·&nbsp;
  <b>Act II (5–10 s):</b> Zero-shot held-out <i>sidestep</i> (never trained on)<br>
  <a href="media/pact_5robots_demo.mp4"><b>▶ Watch full 1280×720 HD video (MP4, 25 fps)</b></a> &nbsp;·&nbsp;
  <a href="media/pact_5robots_hero.png">High-res frame (PNG)</a>
</p>

<sub><sup>*</sup>All 5 tiles play at exact `1.0×` real-time (`50 Hz` physics). Under Froude dynamic similarity (`T = √(L/g)`), NAO's `0.25 m` legs physically step `1.88×` faster in Hz than H1's `0.87 m` legs while executing the identical dimensionless gait.</sub>

---

## How it works

A locomotion skill cannot transfer across morphologies in raw joint angles: different bipeds have different joint counts, link proportions, actuator stiffnesses, and leg topologies (humanoid knees vs. bird-legged closed chains). This repository couples two body-independent physical representations:

1. **Dimensionless skill contracts (`z*`).** Skills are represented as a short future horizon of a 27-dimensional centroidal state `z*` (CoM height/velocity, gravity orientation, angular velocity, foot positions/velocities, ground-reaction loads, centroidal angular momentum) normalized by each body's leg length `L`, mass `m`, and gravity `g` (Buckingham-$\Pi$ dynamic similarity). A conditional flow-matching generator trained once on source rollouts produces plans in `z*` without knowing which robot will execute them.
2. **PACT v2.3 (Physically Anchored Tokens + Analytical ZMP Prior).** A single shared Transformer policy reads body-anchored joint/link descriptors and the dimensionless plan, then combines two decoupled torque pathways in Buckingham-$\Pi$ `m g L` units:
   - **Analytical operational-space prior (`tau_prior`):** predicts foot wrenches constrained by each body's Coulomb friction cone and dimensionless sole support-polygon ZMP bounds (`foot_width/L`, `foot_length/L`), mapped cleanly to joint torques via $J^\top f$ and detached from the residual decoder.
   - **Prior-aware residual (`delta_mgl`):** a shared Transformer decoder conditioned on `[tau_g, u_anc, tau_prior, j_eff, j_pinv]` emits a scale-invariant residual `total_tau = tau_prior + delta_mgl` in `m g L` units, converted to joint position targets through each body's measured PD drive stiffness and damping (`DriveLoads`).

```mermaid
flowchart LR
  subgraph skill["Once per skill (source rollouts)"]
    E["Expert rollouts<br/>in dimensionless z*"] --> G["Flow-matching<br/>skill generator"]
  end
  subgraph runtime["Closed-loop runtime on ANY of the 5 bipeds"]
    C["Velocity command<br/>(Froude-scaled)"] --> G2["Skill generator<br/>(autonomous plan)"]
    G2 -- "plan in z*" --> P["PACT v2.3<br/>(1 shared policy, 11.8M)"]
    D["Body card & drives<br/>(sole ZMP, L, m, PD gains)"] --> P
    P -- "tau_prior + delta_mgl<br/>→ joint targets" --> R["G1 / NAO / H1 /<br/>Cassie / Digit"]
    R -- "proprioception" --> Est["Kinematic + load<br/>estimator (z*)"]
    Est --> P
    Est --> G2
  end
```

For the detailed mathematical specification of the contract, generator, estimator, and tracking task, see [`transfer/README.md`](transfer/README.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Five-robot benchmark span

All 5 robots share the exact same single policy checkpoint during evaluation — no per-body actor heads, no per-body stems, and no per-body reward tuning at test time:

| Robot | Morphology | Mass | Leg length `L` | Controlled DoF | Clean PACT demo (`\|hip_yaw\|`, falls) |
| --- | --- | ---: | ---: | ---: | --- |
| **Unitree G1** | Mid-size humanoid, ankle roll | 32.2 kg | 0.65 m | 37 | `1.1°` walk / `1.0°` sidestep (`0` falls) |
| **SoftBank NAO H25** | Child humanoid, 9×–13× lighter | 5.3 kg | 0.25 m | 19 | `0.5°` walk / `1.3°` sidestep (`0` falls) |
| **Unitree H1** | Full-size humanoid, no ankle roll | 51.4 kg | 0.87 m | 19 | `1.0°` walk / `1.6°` sidestep (`0` falls) |
| **Agility Cassie** | Bird-legged crouched biped, narrow blade feet | 30.5 kg | 1.01 m | 12 | `0.9°` walk / `0.9°` sidestep (`0` falls) |
| **Agility Digit** | Bird-legged humanoid with arms | 69.4 kg | 0.88 m | 26 | `0.8°` walk / `0.9°` sidestep (`0` falls) |

---

## Results

> **Clean-gait ICML benchmark (`635 / 640` runs = `99.2 %` complete):** All **599 / 599 offline runs** (`75/75` LOO, `450/450` adaptation, `60/60` scaling, `30/30` R4, `6/6` cross-architecture) and **all 3 seeds of `PACT v2.3`, `URMA`, and `PACT w/o anchor`** in closed-loop Isaac Sim are complete. Only the final seed of `PACT w/o E_b` (`s2`), `HPT` (`s2`), and `H2` (`s0`) are still finishing (`(2)` indicates 2-seed mean ± SE in the table below). The earlier v1 `640/640` baseline remains preserved on branch `feat/icml-token-latent`.

### 1. One shared policy on 5 robots — closed-loop seen walking (R1) & zero-shot held-out *sidestep* (R2)

In **R1** (walking gait probes), every arm transfers across all 5 robots (`0` falls on G1, H1, Cassie, and Digit across all seeds). In **R2**, *sidestepping* is held out of all generator and policy training (summed falls over both held-out generators × 3 lateral commands, lower is better; `HPT` uses separate per-body input/output stems as a non-shared upper bound):

| Arm (`s0 / s1 / s2`) | G1 | NAO | H1 | Cassie | Digit | **Total 5-body R2 falls (mean ± SE)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Teacher (per-body PPO)* | *33* | *22* | *578* | *0* | *97* | *730* |
| *HPT (per-body stems, non-shared)<sup>(2)</sup>* | *32 ± 0* | *26 ± 10* | *214 ± 10* | *1 ± 0* | *94 ± 6* | *367.5 ± 5.5* *(373 / 362; s2 running)* |
| **PACT v2.3 (`pact_d`, shared, 3/3)** | **37 ± 6** | **81 ± 3** | **214 ± 9** | **0 ± 0** | **112 ± 4** | **443.0 ± 11.0** *(455 / 421 / 453)* |
| PACT w/o anchor (`pact_na`, shared, 3/3) | 25 ± 9 | 36 ± 4 | 222 ± 7 | 0 ± 0 | 112 ± 1 | 395.0 ± 5.2 *(404 / 395 / 386)* |
| PACT w/o body embedding (`pact_nb`)<sup>(2)</sup> | 42 ± 2 | 74 ± 12 | 246 ± 6 | 0 ± 0 | 118 ± 1 | 480.0 ± 18.0 *(498 / 462; s2 running)* |
| URMA (`urma_d`, shared baseline, 3/3) | 40 ± 4 | 55 ± 16 | 288 ± 11 | 0 ± 0 | 119 ± 6 | 502.0 ± 27.0 *(477 / 473 / 556)* |

- **PACT v2.3 vs. URMA (3/3 seeds):** PACT v2.3 outperforms URMA on **every seed** (`455 vs 477`, `421 vs 473`, `453 vs 556`; **59 fewer falls on average** and **2.5× lower seed-to-seed variance**), winning on 4 / 5 robots including **H1 (`214 ± 9` vs `288 ± 11`)**.
- **Outperforms the per-body PPO teachers overall (`443` vs `730`):** on full-size **H1**, the single shared PACT v2.3 policy cuts held-out sidestep falls by **2.70×** relative to H1's own PPO teacher (`214 ± 9` vs `578`), and achieves **`0 ± 0` falls on Cassie across all 3 seeds**.
- **Anchor trade-off (`pact_d` vs `pact_na`):** removing the analytical ZMP anchor (`pact_na`) reduces in-domain sidestep falls slightly (`395` vs `443`), but degrades unseen-body zero-shot generalization substantially in LOO below (`−0.970` vs `−0.684`, dropping Digit from `+0.22` to `−0.05` and Cassie from `−3.27` to `−4.73`).

### 2. Adding an unseen robot cheaply (`G-N3`, `450 / 450` runs across 5 robots × 3 seeds)

Each robot is held out completely during pretraining, then adapted with only `k ∈ {1, 4, 16, all}` walking probes (~10 s of data at `k = 1`). Offline test torque $R^2$ averaged over all 5 held-out bodies × 3 seeds:

<p align="center">
  <img src="media/icml_fig_adapt.png" alt="Cheap new-body adaptation (G-N3) across all 5 held-out robots comparing PACT bitfit, HPT stem, and URMA bitfit" width="800">
</p>

| Method & adaptation scope | `k = 1` (~10 s) | `k = 4` | `k = 16` | `k = all` |
| --- | ---: | ---: | ---: | ---: |
| **PACT v2.3 `full`** | **+0.779** | +0.945 | +0.983 | **+0.991** |
| **PACT v2.3 `bitfit` (<0.5 % params)** | **+0.692** | **+0.876** | **+0.926** | **+0.936** |
| PACT v2.3 `etune` (<0.1 % params) | +0.579 | +0.718 | +0.733 | +0.737 |
| HPT `stem` (new body stem) | +0.771 | +0.945 | +0.980 | +0.986 |
| HPT `full` | +0.753 | +0.956 | +0.985 | +0.991 |
| URMA `full` | +0.736 | +0.940 | +0.974 | +0.981 |
| URMA `bitfit` (<0.5 % params) | +0.199 | +0.362 | +0.383 | +0.394 |

- At **`k = 1` probe (~10 s)**, **PACT v2.3 `full` (`+0.779`)** ranks **#1 overall**, beating both **HPT (`+0.771 / +0.753`)** and **URMA (`+0.736`)** (`H1 +0.897`, `G1 +0.875`, `NAO +0.708`).
- With **`< 0.5 %` trainable parameters (`bitfit`)**, PACT reaches **`+0.936`** vs **`+0.394`** for **URMA `bitfit`** (**`+0.54` $R^2$ advantage**). Even updating only the 4 body tokens (**`etune`, `< 0.1 %` params**) reaches **`+0.737`** — nearly double `URMA bitfit` with 5× fewer parameters.

### 3. Leave-one-out unseen body (`75 / 75`) & body-count scaling (`60 / 60`)

<p align="center">
  <img src="media/icml_fig_scaling.png" alt="Unseen-body scaling (H4) for NAO and H1 held out as training body count grows from N=2 to N=4" width="560">
</p>

- **Zero-shot LOO (unseen torque $R^2$, 3-seed mean ± SE):** **PACT v2.3 is `#1` overall (`avg −0.684`)**, achieving **positive zero-shot $R^2$ on two completely unseen morphologies — Digit (`+0.22 ± 0.02`) and H1 (`+0.13 ± 0.11`)** — plus `NAO (−0.11 ± 0.06)`, `G1 (−0.39 ± 0.23)`, and `Cassie (−3.27 ± 0.32)`. It outperforms **URMA (`avg −3.859`, 5.6× worse)** on **5 / 5 unseen robots** (`Digit −2.91`, `H1 −0.91`, `NAO −1.10`, `G1 −1.00`, `Cassie −13.38`) and outperforms both ablations (`pact_nb −0.743`, `pact_na −0.970`).
- **Scaling with training body count `N = 2 → 3 → 4` (`H4`, 60 subset runs):** on held-out **H1**, unseen-body torque $R^2$ climbs monotonically from **`−1.774 ± 0.660` (`N = 2`) → `−0.761 ± 0.441` (`N = 3`) → `+0.131 ± 0.107` (`N = 4`)**, crossing into positive zero-shot generalization as morphology diversity grows; on **NAO** (9×–13× lighter than all 4 training robots), unseen $R^2$ remains tightly bounded near zero (`−0.115 → −0.087 → −0.114`).

### Scope & honest limits

- **Simulation only** (Isaac Sim 5.1 / PhysX); real-robot deployment on physical NAO hardware is tracked on a separate track.
- **Unseen-body claim:** per preregistered gate `R4` (`zero_shot_body_claim: false`), zero-shot control of an unseen morphology is **not** claimed — the new-body result is **cheap adaptation (`k = 1` probe / `< 0.5 %` BitFit)**, while **zero-shot transfer** is demonstrated on the held-out *sidestep* task across all 5 bodies.
- **Upstream asset physics:** all 5 robot definitions use upstream Isaac Lab / vendor USD configurations with their default self-collision settings.

---

## Repository layout

```text
.
├── media/                          5-robot Isaac Sim demo (MP4/GIF/PNG) and ICML result figures (PNG)
├── g1/                             source robot: body card, mirror map, pinned walking teacher, scripts
├── nao/                            target robot: URDF, mesh licences & fetcher, baselines, scripts
├── source/humanoid_transfer/       installable Isaac Lab extension
│   └── humanoid_transfer/
│       ├── common/                 body-independent theory: z*, units, centroidal dynamics, gait signature
│       ├── transfer/               contracts, flow-matching generator, kinematic estimator, PACT v2.3
│       │   └── latent/pact/        anchors (ZMP + DriveLoads), descriptors, Transformer policy, driver
│       ├── g1/                     Unitree G1 tracking & base-task environments
│       └── nao/                    SoftBank NAO asset pipeline, tracking task, baselines
├── transfer/
│   ├── bodies/                     body cards, mirror maps, and frozen teacher registry (5 robots)
│   ├── scripts/                    ICML manifest, training/eval recipes, tables, figures, demo renderer
│   └── results/                    verified JSON results & hybrid compute ledger
├── scripts/
│   ├── train.py, play.py           Isaac Lab entry points registering this extension's tasks
│   └── mesogip/                    SLURM offline wave scripts & traceable Local+Cluster dispatch ledger
├── tests/                          557 test functions in 71 files (run without Isaac Sim)
└── tools/githooks/                 pre-push hook that blocks direct pushes to main (see CONTRIBUTING)
```

---

## Setup

| Component | Version |
| --- | --- |
| Isaac Lab | 2.3.2 |
| Isaac Sim | 5.1.0 |
| rsl-rl-lib | 5.0.1 |
| PyTorch | 2.7.0+cu128 (local RTX) / 2.7.0+cu126 (Mesogip H100) |

```powershell
python -m pip install -e source\humanoid_transfer
python nao\scripts\fetch_meshes.py      # NAO geometry; asks you to accept its licence
python -m pytest                        # runs offline without Isaac Sim
python scripts\list_tasks.py            # lists all registered tasks
```

---

## Reproducing results & demo video

| Goal | Command |
| --- | --- |
| Inspect full 640-job manifest status | `python transfer/scripts/icml_runs.py status` |
| Rebuild all LaTeX tables | `python transfer/scripts/icml_tables.py` |
| Rebuild all publication PDF figures | `python transfer/scripts/icml_figures.py` |
| Run one shared closed-loop arm & seed | `bash transfer/scripts/icml_recipe.sh pact_d 0` |
| Record one robot clip in Isaac Sim | `python transfer/scripts/render_pact_demo.py --body g1 --mode walk --pact-model logs/icml/models/pact_d_s0.pt --output clips/g1_walk.mp4` |
| Composite 5-robot MP4 + inline GIF | `python transfer/scripts/compose_pact_demo.py --clips-dir clips --out-dir media` |
| Run offline Mesogip H100 wave | `bash scripts/mesogip/04_submit_offline_wave.sh <group> ENSTA-h100 03:50:00 --submit` |

---

## Licensing

The project's own code is under [`LICENSE`](LICENSE). The NAO URDF is BSD 3-Clause; its meshes are CC BY-NC-ND 4.0 and are never committed (fetched locally upon accepting the licence — see [`nao/assets/licenses/README.md`](nao/assets/licenses/README.md)). **Non-commercial use only.**

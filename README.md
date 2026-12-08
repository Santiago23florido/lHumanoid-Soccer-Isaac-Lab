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

> **Clean-gait showcase (`feat/clean-gait-teachers`):** The demo video above is driven by our updated upright, hip-regularized PACT v2.3 policy (`pact_d_s0.pt`, `|hip_yaw| ≤ 1.6°` on all 5 robots, `0` falls on R1 walking and Cassie R2 sidestep, `219` vs. `578` teacher falls on H1 R2 sidestep, `455` vs. `730` total 5-body R2 falls). The full 3-seed `640/640` clean-gait benchmark rebuild is currently running; the complete 3-seed baseline (`640/640`, `feat/icml-token-latent`) is summarized below and will be refreshed once all clean seeds finish.

### 1. One shared policy on 5 robots — closed-loop seen walking (R1) & zero-shot held-out *sidestep* (R2)

In **R1** (walking gait probes), every arm completes all 5 robots with **0 falls across all 3 seeds**. In **R2**, *sidestepping* is held out of all generator and policy training (summed falls over both held-out generators × 3 lateral commands, lower is better; `HPT` uses separate per-body input/output stems as a non-shared upper bound):

| Arm (3 seeds, `s0 / s1 / s2`) | G1 | NAO | H1 | Cassie | Digit | **Total 5-body R2 falls (mean ± SE)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Teacher (per-body PPO upper bar)* | *6* | *5* | *7* | *66* | *133* | *217* |
| *HPT (per-body stems, non-shared)* | *0 ± 0* | *4 ± 1* | *26 ± 3* | *14 ± 5* | *191 ± 14* | *235.0 ± 18.2* *(236 / 266 / 203)* |
| **PACT v2.3 (`pact_d`, shared)** | **33 ± 11** | **13 ± 1** | **102 ± 23** | **22 ± 9** | **198 ± 14** | **368.0 ± 21.5** *(410 / 355 / 339)* |
| PACT w/o anchor (`pact_na`, shared) | 5 ± 2 | 4 ± 1 | 62 ± 4 | 31 ± 12 | 248 ± 3 | 350.0 ± 9.2 *(368 / 344 / 338)* |
| PACT w/o body embedding (`pact_nb`) | 45 ± 13 | 15 ± 3 | 59 ± 13 | 16 ± 8 | 249 ± 23 | 383.7 ± 23.0 *(354 / 429 / 368)* |
| URMA (`urma_d`, shared baseline) | 196 ± 110 | 3 ± 1 | 158 ± 5 | 91 ± 5 | 329 ± 30 | 777.3 ± 127.9 *(582 / 1,018 / 732)* |

- **PACT v2.3 vs. URMA:** **2.11× fewer falls** and **6× lower seed-to-seed variance**, outperforming URMA by **`3.56 SE` (`s0`)**, **`11.43 SE` (`s1`)**, and **`8.04 SE` (`s2`)** on every seed.
- **Analytical ZMP support-polygon effect:** on narrow-footed **Cassie**, PACT v2.3 cuts sidestep falls dramatically below Cassie's own PPO teacher (`22 ± 9` vs `66` on v1; **`0` falls** on clean-gait `s0`).

### 2. Adding an unseen robot cheaply (`G-N3`, 450 runs across 5 robots × 3 seeds)

Each robot is held out completely during pretraining, then adapted with only `k ∈ {1, 4, 16, all}` walking probes (~10 s of data at `k = 1`). Offline test torque $R^2$ averaged over all 5 held-out bodies × 3 seeds:

| Method & adaptation scope | `k = 1` (~10 s) | `k = 4` | `k = 16` | `k = all` |
| --- | ---: | ---: | ---: | ---: |
| **PACT v2.3 `full`** | **+0.693** | +0.910 | +0.972 | +0.985 |
| **PACT v2.3 `bitfit` (<0.5 % params)** | **+0.574** | **+0.828** | **+0.902** | **+0.914** |
| PACT v2.3 `etune` (<0.1 % params) | +0.317 | +0.551 | +0.590 | +0.604 |
| HPT `stem` (new body stem) | +0.592 | +0.916 | +0.967 | +0.979 |
| HPT `full` | +0.572 | +0.922 | +0.974 | +0.986 |
| URMA `full` | +0.354 | +0.756 | +0.897 | +0.915 |
| URMA `bitfit` (<0.5 % params) | −1.483 | −1.172 | −1.100 | −1.149 |

- At **`k = 1` probe (~10 s)**, **PACT v2.3 `full` (`+0.693`)** outperforms both **HPT (`+0.592 / +0.572`)** and **URMA (`+0.354`)**, winning on 4 / 5 robots (`G1 +0.844`, `NAO +0.551`, `H1 +0.571`, `Cassie +0.745`).
- With **< 0.5 % trainable parameters (`bitfit`)**, PACT matches full-weight URMA (`+0.914` vs `+0.915`), whereas **URMA `bitfit` collapses (`−1.483 → −1.149`)**.

### 3. Leave-one-out unseen body (`75 / 75`) & body-count scaling (`60 / 60`)

- **Zero-shot LOO (unseen torque $R^2$, 3-seed mean ± SE):** PACT v2.3 beats URMA on **5 / 5 unseen bodies** (`Digit −0.09 vs −12.67`, `NAO −0.18 vs −2.69`, `H1 −2.65 vs −7.45`, `G1 −6.46 vs −11.39`, `Cassie −10.37 vs −17.98`) and beats `pact_na` on **4 / 5** (`Digit −0.09 vs −1.34`, `NAO −0.18 vs −0.53`).
- **Scaling with training body count `N = 2 → 3 → 4` (H4, 60 subset runs):** monotonic unseen-body improvement on both registered held-out bodies — **NAO:** `−0.204 → −0.187 → −0.178`, **H1:** `−3.347 → −2.753 → −2.653`.

### Scope & honest limits

- **Simulation only** (Isaac Sim 5.1 / PhysX); real-robot deployment on physical NAO hardware is tracked on a separate track.
- **Unseen-body claim:** per preregistered gate `R4` (`zero_shot_body_claim: false`), zero-shot control of an unseen morphology is **not** claimed — the new-body result is **cheap adaptation (`k = 1` probe / `< 0.5 %` BitFit)**, while **zero-shot transfer** is demonstrated on the held-out *sidestep* task across all 5 bodies.

---

## Repository layout

```text
.
├── media/                          5-robot Isaac Sim demo video (MP4), inline GIF, and hero frame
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

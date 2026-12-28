# Physically Anchored Cross-Embodiment Tokens (PACT v3.3)

**One shared policy (`11.87 M` parameters) driving five wildly different bipedal humanoids — across a `13.1×` span in mass (`5.3 kg` NAO to `69.4 kg` Digit), a `4.0×` span in leg length (`0.25 m` to `1.01 m`), and `12` to `37` DoF — achieving zero-shot unseen-body walking (`0` falls on unseen H1), zero-forgetting 4-probe adaptation across unseen humanoids (`0` falls on G1, H1, Digit), and `#1` single-expert zero-shot skill transfer against 5 published SOTA baselines (`URMA`, `HPT`, `BoT/GET-Zero`, `ModuMorph`, `URMAv2`) across 3 seeds.**

Everything runs in closed-loop physics in **NVIDIA Isaac Sim 5.1 / Isaac Lab 2.3.2**.

<p align="center">
  <a href="media/pact_v33_unseen_forgetting.mp4">
    <img src="media/pact_v33_unseen_forgetting.gif" alt="Closed-loop Isaac Sim 5.1 comparison: PACT v3.3 walking zero-shot on unseen H1 (0 probes, 0 falls) and retaining 0 falls after adapting to Digit vs catastrophic collapse of URMAv2 and BoT/GET-Zero" width="800">
  </a>
</p>

<p align="center">
  <b>Unseen-Body Zero-Shot Walking &amp; Zero-Forgetting Retention on Unitree H1 (<code>1×</code> real-time, closed-loop Isaac Sim 5.1):</b><br>
  <b>Top-Left:</b> <code>PACT v3.3</code> on <b>never-seen H1 (0 probes)</b> — <code>0</code> falls, <code>32/32</code> envs (<code>900/900</code> steps) &nbsp;·&nbsp;
  <b>Top-Right:</b> <code>PACT v3.3 (etune, 0.12% params)</code> on seen H1 after adapting to Digit — <b><code>0</code> falls, exact <code>0.000</code> forgetting</b><br>
  <b>Bottom-Left &amp; Right:</b> <code>URMAv2 (2025)</code> and <code>BoT / GET-Zero (CoRL'24)</code> after adapting to Digit via BitFit — <b>catastrophic collapse</b> (<code>423</code> &amp; <code>269</code> falls, <code>0/32</code> clean envs)<br>
  <a href="media/pact_v33_unseen_forgetting.mp4"><b>▶ Watch full 1280×720 HD video (MP4, 25 fps)</b></a>
</p>

<details>
<summary><b>▶ 5-Robot Multi-Embodiment Demo (G1, NAO, H1, Cassie, Digit — Walking + Zero-Shot Sidestep)</b></summary>
<p align="center">
  <a href="media/pact_5robots_demo.mp4">
    <img src="media/pact_5robots_demo.gif" alt="One shared PACT policy driving Unitree G1, SoftBank NAO, Unitree H1, Agility Cassie, and Agility Digit in closed-loop Isaac Sim 5.1" width="800">
  </a>
</p>
<p align="center">
  <b>All 5 tiles at exact <code>1.0×</code> real-time (<code>50 Hz</code> physics, Froude-scaled cadence <code>T = √(L/g)</code>):</b>
  <a href="media/pact_5robots_demo.mp4">Watch 1280×720 HD MP4</a> &nbsp;·&nbsp; <a href="media/pact_5robots_hero.png">Hero PNG</a>
</p>
</details>

---

## How PACT v3.3 works

A locomotion skill cannot transfer across morphologies in raw joint angles: bipeds differ wildly in joint count, link proportions, actuator stiffnesses, and leg topologies (humanoid knees vs. bird-legged closed chains). **PACT v3.3** couples three body-independent mechanisms into one shared `11.87 M`-parameter Transformer:

1. **Hybrid 43D Cross-Embodiment Skill Space (`Z = [z_phys (27D), z_free (16D)]`) — ZERO Paired Cross-Robot Labels.**
   - **`z_phys` (27D):** Buckingham-$\Pi$ dimensionless centroidal state (CoM height/velocity, gravity orientation, angular velocity, foot positions/velocities, log-warped ground-reaction loads, angular momentum) normalized by leg length $L$, mass $m$, and gravity $g$.
   - **`z_free` (16D):** An unpaired, body-invariant learned style latent trained **without any paired cross-robot correspondence** using exact blur-free $\mathbb{Z}_2$ sagittal equivariance ($z_{\text{free}}(Mx) = M_{\text{free}} z_{\text{free}}(x)$, `MAE = 0.0257`), per-body VICReg, dynamics grounding, and a decoupled dual-ascent `BodyAdversary` (driving linear body-ID leakage down to **`21.0%` vs. `20.0%` chance** while achieving **`0.936` cross-body cosine alignment** and **`77.5%` 5-skill linear separability**).
   - **Single-Expert Flow Matching (`V3PlanRunner`):** Given rollouts from a **single source expert** (Unitree G1) on a brand-new OOD skill (*backward, sidestep, jog, rough*), a conditional Flow Matching generator is fit once in `Z = [z_phys, z_free]` and deployed zero-shot across all 5 embodiments via autonomous L4 chaining, log-load resampling, and heading-frame path feedback.
2. **Dimensionless Effort Decoupling (`u_cmd = u_anc + Δu`) + Analytical ZMP Prior.**
   - An operational-space prior predicts foot wrenches constrained by each body's Coulomb friction cone and dimensionless sole support-polygon ZMP bounds (`foot_width/L`, `foot_length/L`), mapped to joint effort anchor `u_anc` via $J^\top f$ and detached from the residual decoder.
   - The shared Transformer decoder emits an unclamped dimensionless effort residual `Δu` (`u_cmd = u_anc + Δu`), analytically inverted to joint position targets through each body's measured PD stiffness/damping (`DriveLoads`) with direct radian fidelity regularization — eliminating ankle saturation on stiff micro-humanoids (NAO) while preventing torque amplification on compliant full-size ankles (H1).
3. **Modular Embodiment Code (`E_b`) for Zero-Forgetting Adaptation (`etune`).**
   - A new robot enters the frozen shared trunk solely through a compact residual on its embodiment/descriptor tokens (`13,824` params = **`0.12%`** of the model). Because the shared trunk is never modified, previously trained embodiments experience **mathematically exact `0.0000` catastrophic forgetting**.

```mermaid
flowchart LR
  subgraph skill["Once per new OOD skill (G1 single-expert rollouts only)"]
    E["G1 expert rollout<br/>(backward / sidestep / jog / rough)"] --> Enc["Frozen PACT v3.3 encoder<br/>Z = [z_phys (27D), z_free (16D)]"]
    Enc --> G["Conditional Flow Matching<br/>generator in 43D Z"]
  end
  subgraph runtime["Zero-shot closed-loop deployment on ANY of the 5 bipeds"]
    C["Velocity command<br/>(Froude-scaled)"] --> G2["V3PlanRunner<br/>(autonomous L4 + log-load warp)"]
    G2 -- "43D plan Z = [z_phys, z_free]" --> P["PACT v3.3<br/>(1 shared policy, 11.87M)"]
    D["Body card, E_b & drives<br/>(sole ZMP, L, m, PD gains)"] --> P
    P -- "u_cmd = u_anc + delta_u<br/>→ analytic PD joint targets" --> R["G1 / NAO / H1 /<br/>Cassie / Digit"]
    R -- "proprioception" --> Est["Kinematic + load<br/>estimator (z_phys) + z_free"]
    Est --> P
    Est --> G2
  end
```

For mathematical details, see [`transfer/README.md`](transfer/README.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Five-robot benchmark span

All 5 robots share the exact same single policy checkpoint during closed-loop evaluation (`G-D1`: **`0` falls across all 5 bodies × 3 seeds**, `227.0 / 229` probes passed):

| Robot | Morphology | Mass | Leg length `L` | Controlled DoF | PACT v3.3 `G-D0` $R^2$ (3 seeds) | PACT v3.3 `G-D1` probes (falls) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Unitree G1** | Mid-size humanoid, ankle roll | 32.2 kg | 0.65 m | 37 | `0.9959` | `41.7 / 42` (`0` falls) |
| **SoftBank NAO H25** | Child humanoid, 9×–13× lighter | 5.3 kg | 0.25 m | 19 | `0.9946` | `34.7 / 36` (`0` falls) |
| **Unitree H1** | Full-size humanoid, no ankle roll | 51.4 kg | 0.87 m | 19 | `0.9968` | `53.0 / 53` (`0` falls) |
| **Agility Cassie** | Bird-legged crouched biped, blade feet | 30.5 kg | 1.01 m | 12 | `0.9960` | `44.7 / 45` (`0` falls) |
| **Agility Digit** | Bird-legged humanoid with arms | 69.4 kg | 0.88 m | 26 | `0.9973` | `53.0 / 53` (`0` falls) |

---

## Complete 3-Seed ICML Benchmark Results (10 Methods × 3 Seeds)

All **5 published external cross-embodiment baselines** (`URMA` CoRL'24, `HPT` NeurIPS'24, `BoT/GET-Zero` CoRL'24, `ModuMorph` ICML'23, `URMAv2` 2025) and **4 PACT ablations** are parameter-matched (`~10–12 M` params), trained with identical data/DAgger budgets across 3 seeds (`s0, s1, s2`), and every single external baseline passes closed-loop `G-D1` with `0` falls across all 5 robots (`225–227 / 229` probes).

### 1. Single-Expert Zero-Shot Skill Transfer in Closed-Loop Isaac Sim (Autonomous L4, 3-seed mean ± SE, falls ↓)

Held-out G1 single-expert skills lie `1.4×–3.3×` outside the 71 training probes (`backward` $v_x^* = -0.197$ [`3.3×` OOD], `sidestep` $|v_y^*| = 0.178$ [`2.2×` OOD], `jog` $v_x^* = 0.493$ [`1.4×` OOD], `rough` high-stepping agile turning with `fclear_p95 = 0.260 L` [`+49%` foot clearance]) with **zero target-body skill data**:

<p align="center">
  <img src="media/icml_fig2_closed_loop_transfer.png" alt="Closed-loop OOD Backward skill transfer across 10 methods (3-seed mean +- SE) and per-body breakdown showing PACT v3.3 43D #1 on G1, H1, Cassie, and Digit" width="840">
</p>

| Method (`n = 3` seeds) | **Backward Tot (↓)** | **Backward Non-NAO (↓)** *(G1+H1+Cas+Dig)* | **Sidestep (↓)** *(960 ep)* | **Jog (↓)** *(960 ep)* | **Rough (↓)** *(2,880 ep)* | **3-Skill Non-NAO (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PACT v3.3 (43D, Ours)** | **552.0 ± 19.7 (#1)** | **112.7 ± 1.5 (#1)** | 19.7 ± 5.8 *(left\_fast 0.3)* | **0.0 ± 0.0** | **0.0 ± 0.0** | **117.7 ± 2.7 (#1)** |
| HPT (NeurIPS'24, per-body stems) | 565.3 ± 15.7 | 145.3 ± 10.7 | 6.3 ± 0.3 | **0.0 ± 0.0** | 0.3 ± 0.3 | 148.0 ± 10.6 |
| URMAv2 (2025) | 584.3 ± 7.0 | 159.7 ± 7.4 | **6.0 ± 1.0** | **0.0 ± 0.0** | **0.0 ± 0.0** | 162.0 ± 7.1 |
| BoT / GET-Zero (CoRL'24) | 599.3 ± 3.0 | 191.7 ± 11.7 | 6.7 ± 0.3 | **0.0 ± 0.0** | **0.0 ± 0.0** | 193.7 ± 12.2 |
| PACT w/o anchor | 587.0 ± 32.9 | 194.7 ± 17.0 | 8.7 ± 1.3 | **0.0 ± 0.0** | **0.0 ± 0.0** | 197.0 ± 16.7 |
| **PACT v3.3 (27D-only ablation)** | 655.7 ± 15.6 | 198.3 ± 5.4 | 15.3 ± 2.4 | **0.0 ± 0.0** | **0.0 ± 0.0** | 200.7 ± 5.4 |
| PACT v2.3 (27D) | 660.3 ± 15.0 | 201.0 ± 20.7 | 27.0 ± 0.6 | 3.3 ± 0.7 | 0.3 ± 0.3 | 203.3 ± 20.6 |
| ModuMorph (ICML'23) | 619.0 ± 9.5 | 210.3 ± 3.3 | 7.3 ± 2.0 | **0.0 ± 0.0** | **0.0 ± 0.0** | 213.0 ± 2.6 |
| PACT w/o $E_b$ | 693.0 ± 4.0 | 213.3 ± 12.6 | 23.7 ± 2.8 | 3.0 ± 1.5 | 0.7 ± 0.3 | 215.7 ± 12.9 |
| URMA (CoRL'24) | 633.3 ± 9.7 | 217.3 ± 8.7 | 8.0 ± 1.0 | **0.0 ± 0.0** | **0.0 ± 0.0** | 219.7 ± 8.4 |

- **Causal proof of `z_free` (`43D` vs `27D`):** holding the trained `PACT v3.3` policy identical and adding only our unpaired 16D `z_free` cuts OOD `backward` Non-NAO falls by **43%** (`198.3 ± 5.4 → 112.7 ± 1.5`), winning `#1` individually on every one of `G1` (`54.7`), `H1` (`3.7`), `Cassie` (`4.3`), and `Digit` (`50.0` vs `70.7–94.7` on all baselines). Our worst seed (`123` 3-skill Non-NAO falls) beats the best seed of all 9 other methods.
- **Sidestep & NAO backward diagnostics:** on `sidestep`, `PACT v3.3` achieves `99.9%` survival on `left_fast` (`0.3` falls) and matches all baselines on `right` (`1.7` vs `1.3–2.0`); 90% of its `19.7` falls occur solely on slow `left` on NAO (`13.3`, already present in `27D` `10.0`). On `NAO backward`, switching from unbounded autonomous chaining to `--reference physical` drops falls from `~430` to **`0` falls** across every model (`PACT v3.3 43D/27D`, `HPT`, `URMA`), proving the ~430 NAO floor is accumulated autonomous path drift caused by G1's deep `0.808 L` crouch on the `0.57 m` body.

---

### 2. Unseen-Body Zero-Shot Walking, 4-Probe Closed-Loop Adaptation & Zero-Forgetting Retention

<p align="center">
  <img src="media/icml_fig3_unseen_body_pareto.png" alt="Unseen-body generalization: 5-body LOO R2, G-N3 adaptation vs catastrophic forgetting Pareto frontier, and closed-loop Isaac Sim survival" width="880">
</p>

#### A. Closed-Loop Isaac Sim Walking on Unseen Bodies & Continual Retention (`900` steps × `32` envs, **0 RL, 0 DAgger**)

- **Zero-Shot Unseen-Body Walking (`0` probes, never seen in training):** on never-seen **Unitree H1 (`1.8 m`)**, **`PACT v3.3`** walks for the full **`900.0 / 900` steps with `0` falls (`32/32` clean envs, `vx* = +0.152`)** vs `URMAv2` (`90` falls, `212/900`), `BoT/GET-Zero` (`196` falls, `82/900`), `ModuMorph` (`320` falls, `56/900`), and `HPT` (`N/A`). On unseen **G1**, `PACT v3.3` survives `5×–15×` longer (`246/900` vs `17–44/900`).
- **4-Probe Few-Shot Adaptation (`k = 4` offline probes) & Catastrophic Forgetting in Closed-Loop:**

| Method (`k = 4` probes) | Tuned Params | **Unseen G1** *(falls / surv)* | **Unseen H1** *(falls / surv)* | **Unseen Digit** *(falls / surv)* | **Unseen Cassie** *(falls / surv)* | **Unseen NAO** *(falls / surv)* | **5-Body Surv (`/900` ↑)** | **Seen G1+H1 After Digit** *(surv ↑ / falls ↓)* | **Offline $\Delta R^2_{\text{seen}}$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PACT v3.3 (`etune`, Ours)** | **13.8k (0.12%)** | **`0` (`900`)** | **`0` (`900`)** | **`0` (`900`)** | `425` (`41`) | `426` (`37`) | **555.6** | **`900/900` (`0` falls)** | **`0.0000`** |
| **PACT v3.3 (`bitfit`, Ours)** | 74.0k (0.62%) | **`0` (`900`)** | **`0` (`900`)** | **`0` (`900`)** | **`118` (`169`)** | `165` (`54`) | **584.7** | **`900/900` (`0` falls)** | `-2.283` *(excl. NAO `-0.35`)* |
| URMAv2 (`bitfit`, 2025) | 27.0k (0.23%) | `104` (`167`) | `160` (`93`) | `332` (`57`) | `512` (`29`) | **`113` (`204`)** | 110.1 | `21/900` (`966` falls) | `-1.595` |
| ModuMorph (`bitfit`, ICML'23) | 54.5k (0.45%) | `511` (`17`) | `341` (`54`) | `283` (`41`) | `378` (`37`) | `255` (`24`) | 34.6 | `38/900` (`832` falls) | `-1.022` |
| BoT / GET-Zero (`bitfit`, CoRL'24) | 43.8k (0.37%) | `501` (`17`) | `339` (`44`) | `605` (`28`) | `444` (`28`) | `1183` (`13`) | 26.1 | `60/900` (`601` falls) | `-0.905` |

#### B. 5-Body Zero-Shot Leave-One-Out $R^2$ (3-seed mean ± SE, ↑ better)

| Method (`n = 3` seeds) | **G1** | **NAO** | **H1** | **Cassie** | **Digit** | **5-Body Mean (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PACT v3.3 (Ours)** | **+0.115 ± 0.045** | **+0.186 ± 0.004** | +0.061 ± 0.093 | **-2.915 ± 0.683** | -2.034 ± 0.470 | **-0.918 (#1)** |
| BoT / GET-Zero (CoRL'24) | +0.100 ± 0.044 | -0.522 ± 0.055 | -0.136 ± 0.077 | -7.914 ± 0.234 | **-0.349 ± 0.026** | -1.764 |
| ModuMorph (ICML'23) | -0.114 ± 0.028 | -0.591 ± 0.048 | **+0.254 ± 0.034** | -8.212 ± 0.119 | -0.556 ± 0.051 | -1.843 |
| URMAv2 (2025) | +0.021 ± 0.001 | -0.903 ± 0.077 | +0.204 ± 0.024 | -7.892 ± 0.204 | -0.701 ± 0.126 | -1.854 |
| HPT (NeurIPS'24) | N/A | N/A | N/A | N/A | N/A | *(cannot run unseen body)* |

---

### 3. Unpaired Cross-Embodiment Latent Geometry (`z_free`, 0 Paired Labels, 3 Seeds)

<p align="center">
  <img src="media/icml_fig1_latent_geometry.png" alt="Unpaired z_free latent space geometry across 5 robots: morphology invariance (21.0% vs 20% chance), velocity/skill semantic structure (77.5% 5-skill accuracy), and 5x5 cross-embodiment cosine alignment matrix (0.936 mean)" width="880">
</p>

| Latent Audit Metric (3 seeds, `0` paired cross-robot labels) | PACT v3.3 (`z_free`, 16D) | Reference |
| :--- | :---: | :---: |
| Linear Body-ID Leakage (↓) | **21.02 ± 0.17%** | `20.0%` (chance) |
| Nonlinear 2-Layer MLP Body Leakage (↓) | **35.49 ± 0.72%** | `20.0%` (chance) |
| Cross-Body Matched-Phase Cosine Similarity (↑) | **0.9362 ± 0.0008** *(0.989–0.995 on G1/H1/Cas/Dig)* | `1.000` (ideal) |
| Exact $\mathbb{Z}_2$ Sagittal Equivariance MAE (↓) | **0.0257 ± 0.0006** | `0.000` (exact) |
| Effective Rank / Active Dims (`std > 0.1`) | **8.07 ± 0.05 / 16** | `16` max |
| 5-Skill Linear Probe Accuracy (`flat/side/back/jog/rough`, ↑) | **77.5%** | `20.0%` (chance) |
| Task Probes ($v_x$ / $v_y$ / foot-load diff $R^2$, ↑) | **0.925 / 0.902 / 0.843** | — |

---

### Scope & honest limits

- **Simulation only** (Isaac Sim 5.1 / PhysX); physical hardware transfer is future work.
- **Unseen-body closed-loop boundaries:** `PACT v3.3` achieves `0`-fall (`900/900`) closed-loop walking on unseen `H1` zero-shot and on unseen `G1, H1, Digit` with `k=4` offline probes, whereas the extreme outlier morphologies (`Cassie` bird-legged 10-DoF and `NAO` 0.57 m 5.3 kg) still require online closed-loop adaptation (`pact_adapt.py` PPO or DAgger) beyond 4 offline probes (`169/900` and `54/900` steps at `k=4`).
- **Upstream asset physics:** all 5 robot assets use upstream Isaac Lab / vendor USD configurations with their default self-collision settings.

---

## Repository layout

```text
.
├── media/                          HD Isaac Sim demos (MP4/GIF) and ICML Figures 1–4 (PNG)
├── g1/                             source robot: body card, mirror map, pinned walking teacher, scripts
├── nao/                            target robot: URDF, mesh licences & fetcher, baselines, scripts
├── source/humanoid_transfer/       installable Isaac Lab extension
│   └── humanoid_transfer/
│       ├── common/                 body-independent theory: z*, units, centroidal dynamics, gait signature
│       ├── transfer/               contracts, flow-matching generator, kinematic estimator, PACT v3.3
│       │   └── latent/pact/        anchors (ZMP + DriveLoads), align (Z2/VICReg/Adversary), v3_flow,
│       │                           PactPolicy, baselines (BoT/GET-Zero, ModuMorph, URMAv2, URMA, HPT)
│       ├── g1/                     Unitree G1 tracking & base-task environments
│       └── nao/                    SoftBank NAO asset pipeline, tracking task, baselines
├── transfer/
│   ├── bodies/                     body cards, mirror maps, and frozen teacher registry (5 robots)
│   ├── scripts/                    PACT v3.3 training/eval, Flow Matching, probe audit, ICML tables & figures
│   └── results/                    verified JSON results & hybrid compute ledger
├── scripts/
│   ├── train.py, play.py           Isaac Lab entry points registering this extension's tasks
│   └── mesogip/                    SLURM scripts for H100/L40S cluster waves
├── tests/                          unit test suite including tests/test_pact_v3.py (runs without Isaac Sim)
└── tools/githooks/                 pre-push hook blocking direct pushes to main (see CONTRIBUTING)
```

---

## Setup

| Component | Version |
| --- | --- |
| Isaac Lab | 2.3.2 |
| Isaac Sim | 5.1.0 |
| rsl-rl-lib | 5.0.1 |
| PyTorch | 2.7.0+cu128 (local RTX & Mesogip L40S/H100) |

```powershell
python -m pip install -e source\humanoid_transfer
python nao\scripts\fetch_meshes.py      # NAO geometry; asks you to accept its licence
python -m pytest tests\test_pact_v3.py  # PACT v3.3 + baseline parity tests (offline)
python scripts\list_tasks.py            # lists all registered tasks
```

---

## Reproducing PACT v3.3 results & figures

| Goal | Command |
| :--- | :--- |
| Train PACT v3.3 offline (`G-D0` / `LOO`) or adapt (`G-N3 --eval-seen`) | `python transfer/scripts/pact_gate_d.py --decoupled-anchor effort --free-plan-dim 16 --z2-free-weight 0.02 --align-free-weight 0.0 --dyn-free-weight 0.02 --vicreg-weight 0.05 --adv-body-weight 0.005` |
| Train single-expert 43D Flow Matching generator | `python transfer/scripts/train_v3_skill_flow.py --name backward --pact-model logs/pact_v33/models/v33_s0.pt --data g1/rollouts/base_backward_dart.npz --out logs/pact_v33/generators/v33_s0_backward.pt` |
| Run autonomous L4 zero-shot skill transfer across all 5 bodies | `bash transfer/scripts/pact_v3_held_out.sh logs/pact_v33/models/v33_s0.pt logs/pact_v33/generators/v33_s0_backward.pt v33a_full_s0 backward 0` |
| Audit unpaired `z_free` alignment & disentanglement | `python transfer/scripts/pact_v3_probe_audit.py --model logs/pact_v33/models/v33_s0.pt --output logs/pact_v33/results/audit_v33_s0_final.json` |
| Rebuild all ICML Markdown + LaTeX (`booktabs`) tables | `python transfer/scripts/pact_v3_icml_summary.py` |
| Rebuild ICML Figures 1–4 (vector PDF + 300-DPI PNG) | `python transfer/scripts/pact_v3_latent_analysis.py && python transfer/scripts/pact_v3_icml_figures.py` |
| Record one robot clip in Isaac Sim | `python transfer/scripts/render_pact_demo.py --body h1 --mode walk --pact-model logs/pact_v33/models/v33_loo_h1_s0.pt --pact-v3-generator logs/pact_v33/generators/phys27_walk.pt --pact-v3-zero-free --output clips/h1_unseen.mp4` |

---

## Licensing

The project's own code is under [`LICENSE`](LICENSE). The NAO URDF is BSD 3-Clause; its meshes are CC BY-NC-ND 4.0 and are never committed (fetched locally upon accepting the licence — see [`nao/assets/licenses/README.md`](nao/assets/licenses/README.md)). **Non-commercial use only.**

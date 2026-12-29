"""Disentanglement, morphology-invariance, and cross-embodiment alignment audit for PACT v3 ``z_free``.

Evaluates a trained PACT v3 checkpoint (``free_plan_dim > 0``) on held-out test probes
(``probe_index % 4 == 0``) across all 5 registered embodiments (G1, NAO, H1, Cassie, Digit):

1. **Body-Identity Leakage Probe:** Linear Ridge classifier + 2-layer MLP predicting
   ``body_id`` (5-class; chance = 20.0%) from held-out ``z_free`` (train/test split by
   environment so zero trajectory leakage). Lower -> cleaner morphology disentanglement.
2. **Cross-Embodiment Alignment Matrix:** Pairwise cosine similarity and L2 distance across
   all 10 robot pairs on matched ``(probe_id, phase_bin)`` held-out states. Higher -> tighter
   cross-body latent alignment for single-expert zero-shot transfer.
3. **Task & Null-Space Richness Probes ($R^2$):** Ridge regression from ``z_free`` (fit on
   train probes, evaluated on held-out test probes) predicting both centroidal gait variables
   (``vx, vy, wz, height, foot_load, ang_mom``) and **null-space posture statistics** outside
   ``z_phys`` (joint velocity RMS, hip-yaw RMS, left-right knee asymmetry).
4. **Geometry & ``Z_2`` Sagittal Equivariance:** Active dimensions (``std > 0.1``), effective
   rank ``exp(H(singular values))``, and equivariance error ``mean(|z_free(Mx) - M_free z_free(x)|)``.

Usage::

    python transfer/scripts/pact_v3_probe_audit.py \
        --model logs/pact_v3/models/v3_aligned_s0_r0.pt \
        --output logs/pact_v3/results/audit_v3_aligned_s0.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "source" / "humanoid_transfer"))
sys.path.insert(0, str(REPO / "transfer" / "scripts"))

from humanoid_transfer.common.skill_state import SKILL_LAYOUT  # noqa: E402
from humanoid_transfer.transfer.latent.pact.align import (  # noqa: E402
    PHASE_BINS,
    free_mirror_sign,
)
from humanoid_transfer.transfer.latent.pact.model import PactDims, stack_bodies  # noqa: E402
from humanoid_transfer.transfer.latent.pact.policy import PactPolicy  # noqa: E402
from pact_gate_d import CONTRACTS, BodyData  # noqa: E402

_S = {f.name: SKILL_LAYOUT.slice_of(f.name) for f in SKILL_LAYOUT.fields}


def ridge_fit_predict(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, reg: float = 1e-2
) -> np.ndarray:
    """Closed-form Ridge regression with bias term."""
    xb_tr = np.concatenate([x_tr, np.ones((len(x_tr), 1), dtype=np.float64)], axis=1)
    xb_te = np.concatenate([x_te, np.ones((len(x_te), 1), dtype=np.float64)], axis=1)
    d = xb_tr.shape[1]
    eye = np.eye(d, dtype=np.float64) * reg
    eye[-1, -1] = 0.0
    w = np.linalg.solve(xb_tr.T @ xb_tr + eye, xb_tr.T @ y_tr)
    return xb_te @ w


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mse = float(np.mean((y_true - y_pred) ** 2))
    var = float(np.var(y_true))
    return float(1.0 - mse / max(var, 1e-9))


def mlp_body_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    num_classes: int,
    device: torch.device,
    steps: int = 600,
    seed: int = 0,
) -> float:
    """Train a nonlinear 2-layer MLP body-ID classifier on ``z_free`` to bound nonlinear leakage."""
    torch.manual_seed(seed)
    clf = nn.Sequential(
        nn.Linear(x_tr.shape[1], 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, num_classes),
    ).to(device)
    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    xe = torch.as_tensor(x_te, dtype=torch.float32, device=device)
    ye = torch.as_tensor(y_te, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = min(1024, len(xt))
    for _ in range(steps):
        idx = torch.randint(0, len(xt), (bs,), device=device)
        loss = F.cross_entropy(clf(xt[idx]), yt[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    clf.eval()
    with torch.no_grad():
        return float((clf(xe).argmax(dim=-1) == ye).float().mean().item())


def nullspace_targets(b: BodyData) -> dict[str, np.ndarray]:
    """Posture & kinematic statistics NOT present in the 27D centroidal ``z_phys``."""
    names = [n.lower() for n in b.descriptor.joint_names]
    q_rel = b.joint_obs[:, :, -1, 0].astype(np.float64)  # (N, J)
    qd_dim = b.joint_obs[:, :, -1, 1].astype(np.float64)  # (N, J)
    cmd_r = b.joint_obs[:, :, -1, 2].astype(np.float64)  # (N, J)
    ctrl = b.controlled

    qd_rms = np.sqrt(np.mean(qd_dim[:, ctrl] ** 2, axis=1) + 1e-9)
    cmd_rms = np.sqrt(np.mean(cmd_r[:, ctrl] ** 2, axis=1) + 1e-9)
    hip_yaw_idx = [i for i, n in enumerate(names) if "hip" in n and "yaw" in n and ctrl[i]]
    if not hip_yaw_idx:
        hip_yaw_idx = [i for i, n in enumerate(names) if "yaw" in n and ctrl[i]]
    hip_yaw_rms = (
        np.sqrt(np.mean(q_rel[:, hip_yaw_idx] ** 2, axis=1) + 1e-9)
        if hip_yaw_idx
        else np.zeros(len(q_rel), dtype=np.float64)
    )
    knee_idx = [i for i, n in enumerate(names) if "knee" in n and ctrl[i]]
    if len(knee_idx) >= 2:
        knee_asym = np.abs(q_rel[:, knee_idx[0]] - q_rel[:, knee_idx[1]])
    else:
        knee_asym = np.zeros(len(q_rel), dtype=np.float64)

    return {
        "qd_rms": qd_rms,
        "cmd_rms": cmd_rms,
        "hip_yaw_rms": hip_yaw_rms,
        "knee_asym": knee_asym,
    }


@torch.no_grad()
def encode_body(
    model: PactPolicy,
    table,
    body_idx: int,
    b: BodyData,
    a_mean: np.ndarray,
    a_std: np.ndarray,
    count: int,
    history: int,
    device: torch.device,
    mirrored: bool = False,
) -> np.ndarray:
    """Encode every row of ``BodyData`` into ``z_free (N, D_free)``."""
    n = len(b.label)
    j = b.joint_obs.shape[1]
    free_dim = int(model.dims.free_plan_dim)
    out = np.empty((n, free_dim), dtype=np.float32)
    e_all, d_all = model.embodiment(table)
    for s0 in range(0, n, 4096):
        s1 = min(n, s0 + 4096)
        bsz = s1 - s0
        jo = b.joint_obs[s0:s1].astype(np.float32)
        im = b.imu[s0:s1].astype(np.float32)
        an = b.anchor_in[s0:s1].astype(np.float32)
        if mirrored:
            jo = b.mirror.joint_obs(jo)
            im = b.mirror.imu(im)
            an = b.mirror.skill(an)
        obs = np.zeros((bsz, count, history, 3), dtype=np.float32)
        obs[:, :j] = jo
        an_n = (an - a_mean) / a_std
        w = torch.full((bsz,), body_idx, dtype=torch.long, device=device)
        zf = model.encode_z_free(
            table.take(w),
            torch.as_tensor(obs, device=device),
            torch.as_tensor(im, device=device),
            torch.as_tensor(an_n, device=device),
            emb_cached=(e_all[w], d_all[w]),
        )
        out[s0:s1] = zf.cpu().numpy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True, help="PACT v3 checkpoint (.pt).")
    ap.add_argument("--bodies", default="g1,nao,h1,cassie,digit")
    ap.add_argument("--captures", default="logs/pact/teachers/{body}_{variant}_probes.npz")
    ap.add_argument("--contracts", default=CONTRACTS)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ck_path = args.model if args.model.is_absolute() else (REPO / args.model)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    idims = {k: tuple(v) if isinstance(v, list) else v for k, v in ck["dims"].items()}
    dims = PactDims(**idims)
    if dims.free_plan_dim <= 0:
        raise SystemExit(f"{ck_path}: free_plan_dim={dims.free_plan_dim} (expected > 0)")

    model = PactPolicy(dims).to(device).eval()
    model.load_state_dict(ck["state"])
    a_mean = np.asarray(ck["a_mean"], dtype=np.float32)
    a_std = np.asarray(ck["a_std"], dtype=np.float32)

    registry = {
        k: v
        for k, v in json.loads((REPO / "transfer/bodies/bodies.json").read_text("utf-8")).items()
        if not k.startswith("$")
    }
    names = [b.strip() for b in args.bodies.split(",") if b.strip()]
    bd_args = SimpleNamespace(
        captures=args.captures,
        dagger="",
        contracts=args.contracts,
        history=dims.history,
        stride=args.stride,
        dagger_stride=args.stride,
        min_duty=0.55,
        labels="",
        no_impedance_anchor=(not dims.impedance_anchor),
    )
    bodies = [BodyData(name, bd_args, registry, device=device) for name in names]
    table = stack_bodies([b.descriptor for b in bodies], [b.contacts for b in bodies]).to(device)
    count = table.mask.shape[1]

    m_sign = free_mirror_sign(dims.free_plan_dim).numpy()
    z_all: dict[str, np.ndarray] = {}
    equiv_err: dict[str, float] = {}
    for i, (name, b) in enumerate(zip(names, bodies)):
        zf = encode_body(model, table, i, b, a_mean, a_std, count, dims.history, device, mirrored=False)
        zfm = encode_body(model, table, i, b, a_mean, a_std, count, dims.history, device, mirrored=True)
        z_all[name] = zf
        equiv_err[name] = float(np.mean(np.abs(zfm - zf * m_sign)))

    # 1. Body-ID leakage on held-out test probes (50/50 split by environment group)
    x_body_tr, y_body_tr, x_body_te, y_body_te = [], [], [], []
    for i, (name, b) in enumerate(zip(names, bodies)):
        ev = b.evaluate
        groups = b.group[ev]
        uniq_g = np.unique(groups)
        split_g = set(uniq_g[::2].tolist())
        is_tr = np.array([g in split_g for g in groups], dtype=bool)
        zf_ev = z_all[name][ev]
        x_body_tr.append(zf_ev[is_tr])
        y_body_tr.append(np.full(int(is_tr.sum()), i, dtype=np.int64))
        x_body_te.append(zf_ev[~is_tr])
        y_body_te.append(np.full(int((~is_tr).sum()), i, dtype=np.int64))

    X_btr = np.concatenate(x_body_tr, axis=0).astype(np.float64)
    Y_btr = np.concatenate(y_body_tr, axis=0)
    X_bte = np.concatenate(x_body_te, axis=0).astype(np.float64)
    Y_bte = np.concatenate(y_body_te, axis=0)

    y_onehot = np.eye(len(names), dtype=np.float64)[Y_btr]
    lin_logits = ridge_fit_predict(X_btr, y_onehot, X_bte, reg=1e-2)
    linear_body_acc = float(np.mean(lin_logits.argmax(axis=1) == Y_bte))
    mlp_body_acc = mlp_body_probe(X_btr, Y_btr, X_bte, Y_bte, len(names), device, seed=args.seed)

    # 2. Cross-embodiment 5x5 cosine, mean-centered cosine, Linear CKA, & cross-body retrieval
    proto: dict[str, dict[int, np.ndarray]] = {}
    for name, b in zip(names, bodies):
        ev = b.evaluate & (b.probe_id >= 0)
        zf_ev = z_all[name][ev]
        pr_ev = b.probe_id[ev]
        pb_ev = np.clip((np.mod(b.phase[ev], 1.0) * PHASE_BINS).astype(np.int64), 0, PHASE_BINS - 1)
        keys = pr_ev * PHASE_BINS + pb_ev
        d_b: dict[int, np.ndarray] = {}
        for k in np.unique(keys):
            d_b[int(k)] = zf_ev[keys == k].mean(axis=0)
        proto[name] = d_b

    # Global mean across all held-out test samples for mean-centered cosine similarity
    z_global_mean = np.concatenate([z_all[n][b.evaluate] for n, b in zip(names, bodies)], axis=0).mean(
        axis=0, keepdims=True
    )

    cos_mat: dict[str, dict[str, float]] = {n: {} for n in names}
    ccos_mat: dict[str, dict[str, float]] = {n: {} for n in names}
    cka_mat: dict[str, dict[str, float]] = {n: {} for n in names}
    l2_mat: dict[str, dict[str, float]] = {n: {} for n in names}
    off_cos, off_ccos, off_cka, off_l2 = [], [], [], []
    ret_top1, ret_top5, ret_counts = [], [], []
    for i, a in enumerate(names):
        for j, b_name in enumerate(names):
            shared = sorted(set(proto[a]).intersection(proto[b_name]))
            if not shared:
                cos_mat[a][b_name] = float("nan")
                ccos_mat[a][b_name] = float("nan")
                cka_mat[a][b_name] = float("nan")
                l2_mat[a][b_name] = float("nan")
                continue
            va = np.stack([proto[a][k] for k in shared], axis=0).astype(np.float64)
            vb = np.stack([proto[b_name][k] for k in shared], axis=0).astype(np.float64)
            cs = np.sum(va * vb, axis=1) / (
                np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1) + 1e-8
            )
            va_c = va - z_global_mean
            vb_c = vb - z_global_mean
            ccs = np.sum(va_c * vb_c, axis=1) / (
                np.linalg.norm(va_c, axis=1) * np.linalg.norm(vb_c, axis=1) + 1e-8
            )
            # Linear CKA on row-centered matched prototypes
            xa = va - va.mean(axis=0, keepdims=True)
            xb = vb - vb.mean(axis=0, keepdims=True)
            hsic_ab = float(np.sum((xa.T @ xb) ** 2))
            hsic_aa = float(np.sum((xa.T @ xa) ** 2))
            hsic_bb = float(np.sum((xb.T @ xb) ** 2))
            cka = hsic_ab / max(math.sqrt(hsic_aa * hsic_bb), 1e-12)

            l2 = np.linalg.norm(va - vb, axis=1)
            cos_mat[a][b_name] = float(np.mean(cs))
            ccos_mat[a][b_name] = float(np.mean(ccs))
            cka_mat[a][b_name] = float(cka)
            l2_mat[a][b_name] = float(np.mean(l2))
            if i < j:
                off_cos.append(float(np.mean(cs)))
                off_ccos.append(float(np.mean(ccs)))
                off_cka.append(float(cka))
                off_l2.append(float(np.mean(l2)))
            if i != j and len(shared) >= 5:
                # Cross-body retrieval: query robot a's centered prototype against all of robot b's
                na = va_c / (np.linalg.norm(va_c, axis=1, keepdims=True) + 1e-8)
                nb = vb_c / (np.linalg.norm(vb_c, axis=1, keepdims=True) + 1e-8)
                sim = na @ nb.T  # (M, M)
                ranks = np.argsort(-sim, axis=1)
                idx_true = np.arange(len(shared))[:, None]
                ret_top1.append(float(np.mean(ranks[:, 0] == idx_true[:, 0])))
                ret_top5.append(float(np.mean(np.any(ranks[:, :5] == idx_true, axis=1))))
                ret_counts.append(len(shared))

    # 3. Task & null-space Ridge R^2 probes (train probes -> held-out test probes)
    task_targets_tr: dict[str, list[np.ndarray]] = {}
    task_targets_te: dict[str, list[np.ndarray]] = {}
    X_ttr, X_tte = [], []
    for name, b in zip(names, bodies):
        tr = ~b.test
        te = b.evaluate
        X_ttr.append(z_all[name][tr].astype(np.float64))
        X_tte.append(z_all[name][te].astype(np.float64))
        ns = nullspace_targets(b)
        feats = {
            "vx": b.z[:, _S["com_velocity"].start].astype(np.float64),
            "vy": b.z[:, _S["com_velocity"].start + 1].astype(np.float64),
            "wz": b.z[:, _S["base_angular_velocity"].start + 2].astype(np.float64),
            "height": b.z[:, _S["height"].start].astype(np.float64),
            "foot_load_diff": (
                b.z[:, _S["foot_load"].start] - b.z[:, _S["foot_load"].start + 1]
            ).astype(np.float64),
            "ang_mom_norm": np.linalg.norm(b.z[:, _S["angular_momentum"]], axis=1).astype(np.float64),
            **ns,
        }
        for k, v in feats.items():
            task_targets_tr.setdefault(k, []).append(v[tr])
            task_targets_te.setdefault(k, []).append(v[te])

    X_ttr_arr = np.concatenate(X_ttr, axis=0)
    X_tte_arr = np.concatenate(X_tte, axis=0)
    probe_r2 = {}
    for k in task_targets_tr:
        y_tr = np.concatenate(task_targets_tr[k], axis=0)[:, None]
        y_te = np.concatenate(task_targets_te[k], axis=0)[:, None]
        y_hat = ridge_fit_predict(X_ttr_arr, y_tr, X_tte_arr, reg=1e-2)
        probe_r2[k] = round(r2_score(y_te, y_hat), 4)

    # 4. Non-collapse geometry & effective rank
    Z_pool = np.concatenate([z_all[n][b.evaluate] for n, b in zip(names, bodies)], axis=0).astype(
        np.float64
    )
    dim_std = Z_pool.std(axis=0)
    Zc = Z_pool - Z_pool.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(Zc, full_matrices=False)
    p_sv = (svals ** 2) / max(float(np.sum(svals ** 2)), 1e-12)
    eff_rank = float(math.exp(-float(np.sum(p_sv * np.log(p_sv + 1e-12)))))

    # 5. Unified latent readout + Causal Decoder Sensitivity audit
    z_mean = np.asarray(ck["z_mean"], dtype=np.float32)
    z_std = np.asarray(ck["z_std"], dtype=np.float32)
    unified_diag: dict = {}
    if dims.unified_plan:
        z_phys_true_all = np.concatenate([(b.z[b.evaluate] - z_mean) / z_std for b in bodies], axis=0)
        z_t = torch.as_tensor(Z_pool, dtype=torch.float32, device=device)
        zp_t = torch.as_tensor(z_phys_true_all, dtype=torch.float32, device=device)
        with torch.no_grad():
            zp_hat = model.decode_phys(z_t).cpu().numpy()
            z_lifted = model.lift_phys(zp_t).cpu().numpy()
        w_phys_r2 = r2_score(z_phys_true_all, zp_hat)
        lift_cos = float(
            np.mean(
                np.sum(Z_pool * z_lifted, axis=1)
                / (np.linalg.norm(Z_pool, axis=1) * np.linalg.norm(z_lifted, axis=1) + 1e-8)
            )
        )
        # Orthogonal projector onto W_phys row space to ablate z_perp cleanly
        w_p = model.phys_readout.weight.detach().float()
        proj_phys = (torch.linalg.pinv(w_p) @ w_p).to(device)
        unified_diag = {
            "w_phys_r2": round(w_phys_r2, 4),
            "lift_cosine": round(lift_cos, 4),
            "causal_sensitivity_rmse_rad": {},
        }
        e_all, d_all = model.embodiment(table)
        steps_max = max(b.view for b in bodies)
        for bi, (name, b) in enumerate(zip(names, bodies)):
            ev_idx = np.nonzero(b.evaluate)[0]
            if len(ev_idx) > 4096:
                ev_idx = ev_idx[:: max(1, len(ev_idx) // 4096)][:4096]
            n_ev, j_ev, v_ev = len(ev_idx), b.joint_obs.shape[1], b.view
            obs_ev = np.zeros((n_ev, count, dims.history, 3), dtype=np.float32)
            obs_ev[:, :j_ev] = b.joint_obs[ev_idx].astype(np.float32)
            imu_ev = b.imu[ev_idx].astype(np.float32)
            anc_ev = (b.anchor_in[ev_idx].astype(np.float32) - a_mean) / a_std
            plan_ev = np.zeros((n_ev, steps_max, 27), dtype=np.float32)
            plan_ev[:, :v_ev] = (b.plan[ev_idx].astype(np.float32) - z_mean) / z_std
            rel_ev = np.zeros((n_ev, steps_max, 27), dtype=np.float32)
            rel_ev[:, :v_ev] = b.relative[ev_idx].astype(np.float32) / z_std
            path_ev = np.zeros((n_ev, steps_max, 3), dtype=np.float32)
            path_ev[:, :v_ev] = b.path[ev_idx].astype(np.float32)
            times_ev = np.zeros((n_ev, steps_max), dtype=np.float32)
            times_ev[:, :v_ev] = b.times
            mask_ev = np.zeros((n_ev, steps_max), dtype=bool)
            mask_ev[:, :v_ev] = True
            fut_ev = np.zeros((n_ev, steps_max), dtype=np.int64)
            fut_ev[:, :v_ev] = b.future_idx[ev_idx]
            zf_body = torch.as_tensor(z_all[name], dtype=torch.float32, device=device)
            pf_real = zf_body[torch.as_tensor(fut_ev, device=device)]
            pf_real = pf_real * torch.as_tensor(mask_ev, device=device)[..., None].float()

            w_i = torch.full((n_ev,), bi, dtype=torch.long, device=device)
            extra_base: dict = {"emb_cached": (e_all[w_i], d_all[w_i])}
            off_ev = np.zeros((n_ev, count), dtype=np.float32)
            off_ev[:, :j_ev] = b.drive_offset[ev_idx]
            gain_ev = np.zeros((1, count), dtype=np.float32)
            gain_ev[0, :j_ev] = b.drive_gain
            if dims.impedance_anchor:
                tg = np.zeros((n_ev, count), dtype=np.float32)
                tg[:, :j_ev] = b.tau_g[ev_idx].astype(np.float32)
                je = np.zeros((n_ev, count, 12), dtype=np.float32)
                je[:, :j_ev] = b.j_eff[ev_idx].astype(np.float32)
                jp = np.zeros((n_ev, count, 12), dtype=np.float32)
                jp[:, :j_ev] = b.j_pinv[ev_idx].astype(np.float32)
                ke = np.zeros((1, count), dtype=np.float32)
                ke[0, :j_ev] = b.k_eff
                te = np.ones((1, count), dtype=np.float32)
                te[0, :j_ev] = b.tau_eff_dimless
                phys_ev = {
                    "tau_g": torch.as_tensor(tg, device=device),
                    "j_eff": torch.as_tensor(je, device=device),
                    "j_pinv": torch.as_tensor(jp, device=device),
                    "w_t": torch.as_tensor(b.w_t[ev_idx].astype(np.float32), device=device),
                    "k_eff": torch.as_tensor(ke, device=device).expand(n_ev, -1),
                    "tau_eff_dimless": torch.as_tensor(te, device=device).expand(n_ev, -1),
                    "alpha_dt": torch.full((n_ev,), b.alpha_dt, device=device),
                }
                if dims.decoupled_anchor == "radian":
                    phys_ev["drive_gain"] = torch.as_tensor(gain_ev, device=device).expand(n_ev, -1)
                    phys_ev["drive_offset"] = torch.as_tensor(off_ev, device=device)
                extra_base["phys"] = phys_ev

            obs_t = torch.as_tensor(obs_ev, device=device)
            imu_t = torch.as_tensor(imu_ev, device=device)
            anc_t = torch.as_tensor(anc_ev, device=device)
            pln_t = torch.as_tensor(plan_ev, device=device)
            rel_t = torch.as_tensor(rel_ev, device=device)
            tim_t = torch.as_tensor(times_ev, device=device)
            pth_t = torch.as_tensor(path_ev, device=device)
            msk_t = torch.as_tensor(mask_ev, device=device)
            off_t = torch.as_tensor(off_ev, device=device)
            gain_t = torch.as_tensor(gain_ev, device=device).expand(n_ev, -1)
            ctrl_m = b.controlled
            truth = b.label[ev_idx][:, ctrl_m]

            def eval_with(pf_in: torch.Tensor | None) -> float:
                with torch.no_grad():
                    ex = dict(extra_base)
                    if pf_in is not None:
                        ex["plan_free"] = pf_in
                    pred = model(
                        table.take(w_i), obs_t, imu_t, anc_t, pln_t, rel_t, tim_t, pth_t, msk_t, **ex
                    )[1]
                    if dims.impedance_anchor and dims.decoupled_anchor == "effort":
                        u_c = pred.float().clamp(-30.0, 30.0)
                        q_p = torch.where(gain_t > 0, (u_c - off_t) / gain_t.clamp_min(1e-6), 0.0)
                    elif dims.impedance_anchor and dims.decoupled_anchor != "radian":
                        te_t = extra_base["phys"]["tau_eff_dimless"]
                        u_c = (pred.float() / te_t.clamp_min(1e-6)).clamp(-3.0, 3.0)
                        q_p = torch.where(gain_t > 0, (u_c - off_t) / gain_t.clamp_min(1e-6), 0.0)
                    else:
                        q_p = pred.float()
                    q_np = q_p[:, :j_ev].cpu().numpy()[:, ctrl_m]
                    return float(np.sqrt(np.mean((q_np - truth) ** 2)))

            rng_s = torch.Generator(device=device).manual_seed(args.seed + bi)
            pf_zero_perp = pf_real @ proj_phys.T
            pf_zero = torch.zeros_like(pf_real)
            pf_rand = torch.tanh(torch.randn(pf_real.shape, generator=rng_s, device=device)) * msk_t[..., None].float()
            unified_diag["causal_sensitivity_rmse_rad"][name] = {
                "real_z_future": round(eval_with(pf_real), 5),
                "lift_z_phys": round(eval_with(None), 5),
                "zero_z_perp": round(eval_with(pf_zero_perp), 5),
                "zero_all": round(eval_with(pf_zero), 5),
                "rand_all": round(eval_with(pf_rand), 5),
            }

    report = {
        "model": str(ck_path),
        "free_plan_dim": int(dims.free_plan_dim),
        "unified_plan": bool(dims.unified_plan),
        "bodies": names,
        "chance_body_acc": round(1.0 / len(names), 4),
        "body_leakage": {
            "linear_acc": round(linear_body_acc, 4),
            "mlp_acc": round(mlp_body_acc, 4),
        },
        "cross_embodiment": {
            "mean_offdiag_cosine": round(float(np.mean(off_cos)), 4) if off_cos else 0.0,
            "mean_offdiag_centered_cosine": round(float(np.mean(off_ccos)), 4) if off_ccos else 0.0,
            "mean_offdiag_cka": round(float(np.mean(off_cka)), 4) if off_cka else 0.0,
            "mean_offdiag_l2": round(float(np.mean(off_l2)), 4) if off_l2 else 0.0,
            "retrieval_top1": round(float(np.mean(ret_top1)), 4) if ret_top1 else 0.0,
            "retrieval_top5": round(float(np.mean(ret_top5)), 4) if ret_top5 else 0.0,
            "retrieval_chance": round(1.0 / float(np.mean(ret_counts)), 4) if ret_counts else 0.0,
            "cosine_matrix": {a: {b: round(v, 4) for b, v in row.items()} for a, row in cos_mat.items()},
            "centered_cosine_matrix": {
                a: {b: round(v, 4) for b, v in row.items()} for a, row in ccos_mat.items()
            },
            "cka_matrix": {a: {b: round(v, 4) for b, v in row.items()} for a, row in cka_mat.items()},
            "l2_matrix": {a: {b: round(v, 4) for b, v in row.items()} for a, row in l2_mat.items()},
        },
        "task_and_nullspace_r2": probe_r2,
        "geometry": {
            "mean_dim_std": round(float(dim_std.mean()), 4),
            "min_dim_std": round(float(dim_std.min()), 4),
            "active_dims_gt_0_1": int(np.sum(dim_std > 0.1)),
            "effective_rank": round(eff_rank, 2),
            "z2_equivariance_mae": {k: round(v, 4) for k, v in equiv_err.items()},
            "mean_z2_equivariance_mae": round(float(np.mean(list(equiv_err.values()))), 4),
        },
        **({"unified_diagnostics": unified_diag} if unified_diag else {}),
    }

    out_path = args.output if args.output.is_absolute() else (REPO / args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== PACT v3 Disentanglement & Alignment Audit: {ck_path.name} ===")
    print(
        f"  Body leakage  : linear={linear_body_acc*100:.1f}% | MLP={mlp_body_acc*100:.1f}% "
        f"(chance={100.0/len(names):.1f}%)"
    )
    print(
        f"  Cross-body    : cos={report['cross_embodiment']['mean_offdiag_cosine']:.3f} | "
        f"centered_cos={report['cross_embodiment']['mean_offdiag_centered_cosine']:.3f} | "
        f"CKA={report['cross_embodiment']['mean_offdiag_cka']:.3f} | "
        f"ret@1={report['cross_embodiment']['retrieval_top1']*100:.1f}% "
        f"ret@5={report['cross_embodiment']['retrieval_top5']*100:.1f}% "
        f"(chance={report['cross_embodiment']['retrieval_chance']*100:.2f}%)"
    )
    print(
        f"  Geometry      : std={report['geometry']['mean_dim_std']:.3f} | "
        f"active={report['geometry']['active_dims_gt_0_1']}/{dims.free_plan_dim} | "
        f"eff_rank={eff_rank:.2f} | Z2_MAE={report['geometry']['mean_z2_equivariance_mae']:.4f}"
    )
    print("  Task/Null R^2 :", probe_r2)
    if unified_diag:
        print(
            f"  Unified Z     : W_phys R^2={unified_diag['w_phys_r2']:.4f} | "
            f"lift_cos={unified_diag['lift_cosine']:.4f}"
        )
        for bname, sens in unified_diag["causal_sensitivity_rmse_rad"].items():
            print(f"    causal {bname:7s}: {sens}")
    print(f"  Written       : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

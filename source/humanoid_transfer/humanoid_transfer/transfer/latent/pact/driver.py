"""PACT driving a body: a trained :class:`~.policy.PactPolicy` behind a tracker's interface.

Each control step it reads what the body senses (joint angles and speeds, the joint targets
in force, projected gravity, base angular velocity) and the tracker's observation, whose
last ``view * 30 + 27`` numbers are the plan (:func:`~.policy.plan_from_view`), and returns
the action in the body's own action units (``q_target = q0 + scale * a`` over the action
term's joints). It keeps the encoder's history; :meth:`PactDriver.reset` refills it for
environments that start an episode.

The anchor inputs are G-A3's ``pact_kd`` ones, computed here in torch, step by step:
the kinematic anchors, the drive loads, and the odometry built from them
(:func:`anchor_inputs`; ``tests/test_pact_driver.py`` holds it to the offline gates' NumPy
versions).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from humanoid_transfer.common.skill_state import SKILL_LAYOUT
from humanoid_transfer.transfer.latent.pact.anchors import DriveLoads, KinematicAnchors
from humanoid_transfer.transfer.latent.pact.descriptors import GRAVITY, BodyDescriptor
from humanoid_transfer.transfer.latent.pact.model import PactDims, stack_bodies
from humanoid_transfer.transfer.latent.pact.policy import SKILL, PactPolicy, plan_from_view

S = {f.name: SKILL_LAYOUT.slice_of(f.name) for f in SKILL_LAYOUT.fields}


def anchor_inputs(
    anchors: KinematicAnchors,
    drive: DriveLoads,
    q: torch.Tensor,
    qd: torch.Tensor,
    gravity: torch.Tensor,
    omega: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """``(N, 27)``: the analytic ``z*`` with the odometry and drive loads in place (G-A3's
    ``with_physics(analytic_z, physics_bases)``), from raw joint readings (rad, rad/s)."""
    a = anchors(q, qd, gravity, omega)
    z = q.new_zeros(q.shape[0], SKILL_LAYOUT.size)
    z[:, S["height"]] = a["height"]
    z[:, S["gravity"]] = a["gravity"]
    z[:, S["base_angular_velocity"]] = a["base_angular_velocity"]
    z[:, S["foot_position"]] = a["foot_position"].reshape(-1, 6)
    relative = a["foot_velocity_relative"].reshape(-1, 2, 3)
    z[:, S["angular_momentum"]] = a["angular_momentum"]
    loads = drive(q, qd, gravity, target=target)["loads"]
    weights = loads.clamp_min(0.0)
    total = weights.sum(-1, keepdim=True)
    weights = torch.where(total > 0.05, weights / total.clamp_min(1e-9), 0.5)
    odometry = -(weights[..., None] * relative).sum(1)
    z[:, S["com_velocity"]] = odometry
    z[:, S["foot_load"]] = loads
    z[:, S["foot_velocity"]] = (relative + odometry[:, None]).reshape(-1, 6)
    return z


class PactDriver:
    """A trained PACT policy driving ``num_envs`` copies of one body (or the URMA baseline,
    ``latent/pact/urma.py``, which takes the same inputs; a checkpoint's ``kind`` says which)."""

    def __init__(
        self,
        checkpoint: dict,
        descriptor: BodyDescriptor,
        contacts: list[int],
        anchors: KinematicAnchors,
        drive: DriveLoads,
        default_joint_pos: torch.Tensor,
        action_joints: list[int] | slice,
        action_scale: float | torch.Tensor,
        view: int,
        skill_mean: torch.Tensor,
        skill_std: torch.Tensor,
        control_dt: float,
        num_envs: int,
        device: torch.device | str,
        mirror=None,
        v3_runner=None,
    ) -> None:
        kind = checkpoint.get("kind", "pact")
        self.routing: dict = {}
        if kind == "urma":  # the end-to-end baseline: same interface, anchors ignored
            from humanoid_transfer.transfer.latent.pact.urma import UrmaDims, UrmaPolicy

            dims = UrmaDims(**checkpoint["dims"])
            self.model = UrmaPolicy(dims).to(device).eval()
        elif kind == "hpt":  # the per-body-stem baseline: this body's stem and head
            from humanoid_transfer.transfer.latent.pact.hpt import HptDims, HptPolicy

            raw = checkpoint["dims"]
            dims = HptDims(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
            if descriptor.name not in dims.bodies:
                raise ValueError(f"this HPT model has no stem for {descriptor.name}")
            self.model = HptPolicy(dims).to(device).eval()
            body_id = dims.bodies.index(descriptor.name)
            self.routing = {"body_ids": torch.full((num_envs,), body_id, device=device)}
        elif kind == "bot":  # Body Transformer / GET-Zero (CoRL 2024)
            from humanoid_transfer.transfer.latent.pact.baselines import BotDims, BotPolicy

            dims = BotDims(**checkpoint["dims"])
            self.model = BotPolicy(dims).to(device).eval()
        elif kind == "modumorph":  # ModuMorph hypernetwork (ICML 2023)
            from humanoid_transfer.transfer.latent.pact.baselines import (
                ModuMorphDims,
                ModuMorphPolicy,
            )

            dims = ModuMorphDims(**checkpoint["dims"])
            self.model = ModuMorphPolicy(dims).to(device).eval()
        elif kind == "urmav2":  # URMAv2 attention-decoder + WeightNorm (2025)
            from humanoid_transfer.transfer.latent.pact.baselines import UrmaV2Dims, UrmaV2Policy

            dims = UrmaV2Dims(**checkpoint["dims"])
            self.model = UrmaV2Policy(dims).to(device).eval()
        else:
            dims = PactDims(**checkpoint["dims"])
            self.model = PactPolicy(dims).to(device).eval()
        self.model.load_state_dict(checkpoint["state"])
        self.device = torch.device(device)
        as_t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
        self.z_mean, self.z_std = as_t(checkpoint["z_mean"]), as_t(checkpoint["z_std"])
        self.a_mean, self.a_std = as_t(checkpoint["a_mean"]), as_t(checkpoint["a_std"])
        self.table = stack_bodies([descriptor], [contacts]).to(device)
        residual = checkpoint.get("residual")
        if residual is not None and kind != "pact":
            raise ValueError("a body residual (G-N2) belongs to a PACT model")
        if residual is not None:  # a body added by PPO (G-N2): its E_b and descriptor residuals
            from humanoid_transfer.transfer.latent.pact.actor import BodyResidual

            shifted = BodyResidual(self.model.embodiment, self.table, dims.body_tokens, dims.width)
            with torch.no_grad():
                shifted.delta_e.copy_(torch.as_tensor(residual["delta_e"]))
                shifted.delta_d.copy_(torch.as_tensor(residual["delta_d"]))
            self.model.embodiment = shifted.to(device).eval()
        desc_residual = checkpoint.get("desc_residual")
        if desc_residual is not None:
            from humanoid_transfer.transfer.latent.pact.baselines import (
                BASELINE_DESC_ATTR,
                JointDescResidual,
            )

            if kind not in BASELINE_DESC_ATTR:
                raise ValueError(f"desc_residual does not belong to kind={kind!r}")
            attr_name, width_field = BASELINE_DESC_ATTR[kind]
            dd = torch.as_tensor(desc_residual["delta_d"])
            db = torch.as_tensor(desc_residual["delta_b"])
            wrapped = JointDescResidual(
                getattr(self.model, attr_name), dd.shape[0], getattr(dims, width_field)
            )
            with torch.no_grad():
                wrapped.delta_d.copy_(dd)
                wrapped.delta_b.copy_(db)
            setattr(self.model, attr_name, wrapped.to(device).eval())
        self.kind = kind
        self.impedance_anchor = bool(kind == "pact" and getattr(dims, "impedance_anchor", False))
        self.decoupled_anchor = (
            str(getattr(dims, "decoupled_anchor", "")) if self.impedance_anchor else ""
        )
        self.free_plan_dim = int(getattr(dims, "free_plan_dim", 0)) if kind == "pact" else 0
        self.unified_plan = bool(kind == "pact" and getattr(dims, "unified_plan", False))
        # Orthogonal projector onto W_phys row space for causal z_perp ablation (unified_plan only)
        self._proj_phys: torch.Tensor | None = None
        if self.unified_plan:
            with torch.no_grad():
                w_p = self.model.phys_readout.weight.detach().float()  # (27, D)
                pinv = torch.linalg.pinv(w_p)  # (D, 27)
                self._proj_phys = (pinv @ w_p).to(device)  # (D, D)
        self.leg_length = float(descriptor.leg_length)
        self.speed_unit = float(math.sqrt(GRAVITY * self.leg_length))
        self.control_dt = float(control_dt)
        self.anchors, self.drive = anchors.to(device), drive.to(device)
        self.q0 = default_joint_pos.to(device)
        self.action_joints = action_joints
        self.action_scale = action_scale
        self.view = view
        self.skill_mean, self.skill_std = skill_mean.to(device), skill_std.to(device)
        self.time_unit = float(np.sqrt(descriptor.leg_length / GRAVITY))
        self.alpha_dt = float(1.0 - math.exp(-(control_dt / self.time_unit) / 0.08))
        self.times = (torch.arange(1, view + 1, device=device) * control_dt / self.time_unit)[None]
        if kind == "pact":
            with torch.no_grad():
                self._emb_one = self.model.embodiment(self.table)
        else:
            self._emb_one = None
        joints, history = len(descriptor.joint_names), dims.history
        self.joint_history = torch.zeros(num_envs, joints, history, 3, device=device)
        self.imu_history = torch.zeros(num_envs, history, 6, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.symmetrize = mirror is not None
        self.v3_runner = v3_runner
        self._m_free = None
        if mirror is not None:
            self._m_joints = as_t(mirror.joints)
            self._m_offset = as_t(mirror.offset)
            self._m_drives = as_t(mirror.drives)
            self._m_drive_offset = as_t(mirror.drive_offset)
            self._m_imu = as_t(mirror.imu_matrix)
            self._m_z = as_t(mirror.z)
            self._m_path = as_t(mirror.path(np.eye(3, dtype=np.float32)))
            self._m_wrench = as_t(mirror.wrench_matrix)
            if v3_runner is not None and v3_runner.free_dim > 0:
                from humanoid_transfer.transfer.latent.pact.align import free_mirror_sign

                self._m_free = free_mirror_sign(v3_runner.free_dim, device=self.device)

    def reset(self, ids: torch.Tensor) -> None:
        """Environments ``ids`` start an episode: their history refills on the next step."""
        self.fresh[ids] = True
        if self.v3_runner is not None:
            self.v3_runner.reset(ids)

    @staticmethod
    def _path_from_phys(plan_phys: torch.Tensor, dt_star: float) -> torch.Tensor:
        """Integrate dimensionless ``(vx, vy, wz)`` from a raw ``z_phys`` plan into ``(N, V, 3)``."""
        vx = plan_phys[..., S["com_velocity"].start]
        vy = plan_phys[..., S["com_velocity"].start + 1]
        wz = plan_phys[..., S["base_angular_velocity"].start + 2]
        return torch.cumsum(torch.stack([vx, vy, wz], dim=-1) * dt_star, dim=1)

    @torch.no_grad()
    def __call__(
        self,
        policy_obs: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        target: torch.Tensor,
        gravity: torch.Tensor,
        omega: torch.Tensor,
        command: torch.Tensor | None = None,
        frame: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``-> (N, action_dim)`` in the action term's units."""
        n = q.shape[0]
        # The target history as the model was trained on it: the torque it commands (drive_ratio).
        commanded = self.drive.drive_ratio(q, qd, target)
        joint_now = torch.stack(
            [q - self.q0, qd * self.time_unit, commanded], dim=-1
        )  # (N, J, 3)
        imu_now = torch.cat([gravity, omega * self.time_unit], dim=-1)
        self.joint_history = torch.roll(self.joint_history, -1, dims=2)
        self.joint_history[:, :, -1] = joint_now
        self.imu_history = torch.roll(self.imu_history, -1, dims=1)
        self.imu_history[:, -1] = imu_now
        if self.fresh.any():
            f = self.fresh
            self.joint_history[f] = joint_now[f][:, :, None].expand_as(self.joint_history[f])
            self.imu_history[f] = imu_now[f][:, None].expand_as(self.imu_history[f])
            self.fresh[:] = False

        anchor = anchor_inputs(self.anchors, self.drive, q, qd, gravity, omega, target)
        tail = policy_obs[:, policy_obs.shape[-1] - (self.view * (SKILL + 3) + SKILL) :]
        upcoming, estimate, path = plan_from_view(tail, self.view, self.skill_mean, self.skill_std)
        cmd_froude = None
        if self.v3_runner is not None:
            if command is None:
                cmd_froude = q.new_zeros(n, 3)
            else:
                cmd_froude = torch.stack(
                    [
                        command[:, 0] / self.speed_unit,
                        command[:, 1] / self.speed_unit,
                        command[:, 2] * self.time_unit,
                    ],
                    dim=-1,
                )
        if not self.symmetrize:
            mask = torch.ones(n, self.view, dtype=torch.bool, device=self.device)
            extra = dict(self.routing)
            if self._emb_one is not None:
                extra["emb_cached"] = (
                    self._emb_one[0].expand(n, -1, -1),
                    self._emb_one[1].expand(n, -1, -1),
                )
            if self.v3_runner is not None:
                dt_star = self.control_dt / self.time_unit
                if self.v3_runner.mode == "pure_latent":
                    z_free_now = self.model.encode_z_free(
                        self.table.take(torch.zeros(n, dtype=torch.long, device=self.device)),
                        self.joint_history,
                        self.imu_history,
                        (anchor - self.a_mean) / self.a_std,
                        emb_cached=extra.get("emb_cached"),
                    )
                    decode_fn = lambda zf: self.model.decode_phys(zf) * self.z_std + self.z_mean  # noqa: E731
                    plan_free = self.v3_runner.step_latent(
                        z_free_now, cmd_froude, frame=frame, decode_phys_fn=decode_fn
                    )
                    if self.v3_runner.zero_perp and self._proj_phys is not None:
                        plan_free = plan_free @ self._proj_phys.T
                    plan_phys_hat = decode_fn(plan_free)
                    path = (
                        self.v3_runner.last_path
                        if self.v3_runner.last_path is not None
                        else self._path_from_phys(plan_phys_hat, dt_star)
                    )
                    upcoming = plan_phys_hat
                    extra["plan_free"] = plan_free
                elif self.v3_runner.mode == "phys27":
                    upcoming = self.v3_runner.step_phys(estimate, cmd_froude, frame=frame)
                    path = (
                        self.v3_runner.last_path
                        if self.v3_runner.last_path is not None
                        else self._path_from_phys(upcoming, dt_star)
                    )
                else:
                    z_free_now = self.model.encode_z_free(
                        self.table.take(torch.zeros(n, dtype=torch.long, device=self.device)),
                        self.joint_history,
                        self.imu_history,
                        (anchor - self.a_mean) / self.a_std,
                        emb_cached=extra.get("emb_cached"),
                    )
                    upcoming, plan_free = self.v3_runner.step(
                        estimate, z_free_now, cmd_froude, frame=frame
                    )
                    path = (
                        self.v3_runner.last_path
                        if self.v3_runner.last_path is not None
                        else self._path_from_phys(upcoming, dt_star)
                    )
                    extra["plan_free"] = plan_free
            if self.impedance_anchor:
                phys = self.drive.operational_anchor_from_ratio(q, gravity, commanded)
                phys["alpha_dt"] = q.new_full((n,), self.alpha_dt)
                if self.decoupled_anchor == "radian":
                    d_gain, d_offset = self.drive.drive_gain_offset(q, qd, default_pos=self.q0)
                    phys["drive_gain"] = d_gain.expand(n, -1)
                    phys["drive_offset"] = d_offset
                extra["phys"] = phys
            _, out = self.model(
                self.table.take(torch.zeros(n, dtype=torch.long, device=self.device)),
                self.joint_history,
                self.imu_history,
                (anchor - self.a_mean) / self.a_std,
                (upcoming - self.z_mean) / self.z_std,
                (upcoming - estimate[:, None]) / self.z_std,
                self.times.expand(n, -1),
                path,
                mask,
                **extra,
            )
            if self.impedance_anchor and self.decoupled_anchor == "effort":
                d_gain, d_offset = self.drive.drive_gain_offset(q, qd, default_pos=self.q0)
                active = d_gain > 0
                u_cmd = out.clamp(-30.0, 30.0)
                out = torch.where(active, (u_cmd - d_offset) / d_gain.clamp_min(1e-6), torch.zeros_like(u_cmd))
            elif self.impedance_anchor and self.decoupled_anchor != "radian":
                out = self.drive.targets_from_torque(q, qd, out, default_pos=self.q0)
            return out[:, self.action_joints] / self.action_scale

        # Exact Reynolds projection onto sagittally equivariant policies: 0.5 * (pi(x) + M pi(M x)),
        # batched in a single 2N forward pass (matches the symmetrised teachers, symmetrize_actor.py).
        jh = self.joint_history.permute(0, 2, 3, 1)  # (N, H, 3, J)
        jh_m = torch.stack(
            [
                jh[:, :, 0] @ self._m_joints.T + self._m_offset,
                jh[:, :, 1] @ self._m_joints.T,
                jh[:, :, 2] @ self._m_drives.T,
            ],
            dim=2,
        ).permute(0, 3, 1, 2)
        imu_m = self.imu_history @ self._m_imu.T
        anchor_m = anchor @ self._m_z.T
        up_m = upcoming @ self._m_z.T
        est_m = estimate @ self._m_z.T
        path_m = path @ self._m_path.T
        n2 = 2 * n
        mask = torch.ones(n2, self.view, dtype=torch.bool, device=self.device)
        extra = {k: v.repeat(2) for k, v in self.routing.items()}
        if self._emb_one is not None:
            extra["emb_cached"] = (
                self._emb_one[0].expand(n2, -1, -1),
                self._emb_one[1].expand(n2, -1, -1),
            )
        if self.v3_runner is not None:
            dt_star = self.control_dt / self.time_unit
            if self.v3_runner.mode == "pure_latent":
                z_free_now = self.model.encode_z_free(
                    self.table.take(torch.zeros(n, dtype=torch.long, device=self.device)),
                    self.joint_history,
                    self.imu_history,
                    (anchor - self.a_mean) / self.a_std,
                    emb_cached=(
                        self._emb_one[0].expand(n, -1, -1),
                        self._emb_one[1].expand(n, -1, -1),
                    )
                    if self._emb_one is not None
                    else None,
                )
                decode_fn = lambda zf: self.model.decode_phys(zf) * self.z_std + self.z_mean  # noqa: E731
                pf_orig = self.v3_runner.step_latent(
                    z_free_now, cmd_froude, frame=frame, decode_phys_fn=decode_fn
                )
                if self.v3_runner.zero_perp and self._proj_phys is not None:
                    pf_orig = pf_orig @ self._proj_phys.T
                upcoming = decode_fn(pf_orig)
                path = (
                    self.v3_runner.last_path
                    if self.v3_runner.last_path is not None
                    else self._path_from_phys(upcoming, dt_star)
                )
                up_m = upcoming @ self._m_z.T
                pf_m = pf_orig * self._m_free
                path_m = path @ self._m_path.T
                extra["plan_free"] = torch.cat([pf_orig, pf_m], dim=0)
            elif self.v3_runner.mode == "phys27":
                upcoming = self.v3_runner.step_phys(estimate, cmd_froude, frame=frame)
                path = (
                    self.v3_runner.last_path
                    if self.v3_runner.last_path is not None
                    else self._path_from_phys(upcoming, dt_star)
                )
                up_m = upcoming @ self._m_z.T
                path_m = path @ self._m_path.T
            else:
                # Sample ONE coherent 43D plan and mirror it deterministically via (M_z, M_free),
                # matching the exact Z_2 sagittal equivariance trained on z_free (no dual-sampler conflict).
                z_free_now = self.model.encode_z_free(
                    self.table.take(torch.zeros(n, dtype=torch.long, device=self.device)),
                    self.joint_history,
                    self.imu_history,
                    (anchor - self.a_mean) / self.a_std,
                    emb_cached=(
                        self._emb_one[0].expand(n, -1, -1),
                        self._emb_one[1].expand(n, -1, -1),
                    )
                    if self._emb_one is not None
                    else None,
                )
                upcoming, pf_orig = self.v3_runner.step(
                    estimate, z_free_now, cmd_froude, frame=frame
                )
                path = (
                    self.v3_runner.last_path
                    if self.v3_runner.last_path is not None
                    else self._path_from_phys(upcoming, dt_star)
                )
                up_m = upcoming @ self._m_z.T
                pf_m = pf_orig * self._m_free
                path_m = path @ self._m_path.T
                extra["plan_free"] = torch.cat([pf_orig, pf_m], dim=0)
        if self.impedance_anchor:
            phys = self.drive.operational_anchor_from_ratio(q, gravity, commanded)
            phys_2 = {
                "tau_g": torch.cat([phys["tau_g"], phys["tau_g"] @ self._m_joints.T], dim=0),
                "j_eff": torch.cat(
                    [
                        phys["j_eff"],
                        torch.einsum("ij,njk->nik", self._m_joints, phys["j_eff"])
                        @ self._m_wrench.T,
                    ],
                    dim=0,
                ),
                "j_pinv": torch.cat(
                    [
                        phys["j_pinv"],
                        torch.einsum("ij,njk->nik", self._m_joints, phys["j_pinv"])
                        @ self._m_wrench.T,
                    ],
                    dim=0,
                ),
                "w_t": torch.cat([phys["w_t"], phys["w_t"] @ self._m_wrench.T], dim=0),
                "k_eff": phys["k_eff"],
                "tau_eff_dimless": phys["tau_eff_dimless"],
                "alpha_dt": q.new_full((n2,), self.alpha_dt),
            }
            if self.decoupled_anchor == "radian":
                d_gain, d_offset = self.drive.drive_gain_offset(q, qd, default_pos=self.q0)
                d_offset_m = d_offset @ self._m_drives.T - d_gain * self._m_drive_offset
                phys_2["drive_gain"] = d_gain.expand(n2, -1)
                phys_2["drive_offset"] = torch.cat([d_offset, d_offset_m], dim=0)
            extra["phys"] = phys_2
        _, out_2 = self.model(
            self.table.take(torch.zeros(n2, dtype=torch.long, device=self.device)),
            torch.cat([self.joint_history, jh_m], dim=0),
            torch.cat([self.imu_history, imu_m], dim=0),
            (torch.cat([anchor, anchor_m], dim=0) - self.a_mean) / self.a_std,
            (torch.cat([upcoming, up_m], dim=0) - self.z_mean) / self.z_std,
            torch.cat([upcoming - estimate[:, None], up_m - est_m[:, None]], dim=0) / self.z_std,
            self.times.expand(n2, -1),
            torch.cat([path, path_m], dim=0),
            mask,
            **extra,
        )
        if self.impedance_anchor and self.decoupled_anchor == "effort":
            u_sym = 0.5 * (out_2[:n] + out_2[n:] @ self._m_drives.T)
            d_gain, d_offset = self.drive.drive_gain_offset(q, qd, default_pos=self.q0)
            active = d_gain > 0
            u_cmd = u_sym.clamp(-30.0, 30.0)
            out = torch.where(active, (u_cmd - d_offset) / d_gain.clamp_min(1e-6), torch.zeros_like(u_cmd))
        elif self.impedance_anchor and self.decoupled_anchor != "radian":
            tau_sym = 0.5 * (out_2[:n] + out_2[n:] @ self._m_drives.T)
            out = self.drive.targets_from_torque(q, qd, tau_sym, default_pos=self.q0)
        else:
            out = 0.5 * (out_2[:n] + (out_2[n:] @ self._m_drives.T + self._m_drive_offset))
        return out[:, self.action_joints] / self.action_scale

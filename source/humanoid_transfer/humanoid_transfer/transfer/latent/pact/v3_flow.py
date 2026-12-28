"""PACT v3 hybrid skill Flow Matching: single-expert encoding into ``Z = [z_phys, z_free]``
and closed-loop multi-embodiment plan execution.

Pipeline:
1. :func:`encode_expert_capture` takes a single-robot expert rollout (e.g. G1 ``flat_dart.npz``,
   ``base_sidestep_dart.npz``, ``base_backward_dart.npz``) and runs a frozen, cross-embodiment
   aligned PACT v3 :class:`~.policy.PactPolicy` encoder over its proprioception to produce
   hybrid trajectories ``Z = [z_phys (27D), z_free (D_free)]``.
2. Standard :class:`~...contract.ContractGenerator` (Flow Matching, ``dims.skill = 27 + D_free``)
   is trained on those ``Z`` trajectories (preserving log-load warping on the physical foot-load
   slice while flowing the learned ``z_free`` dimensions jointly).
3. At closed-loop deployment on ANY embodiment (G1, NAO, H1, Cassie, Digit),
   :class:`V3PlanRunner` maintains the body's rolling ``Z = [z_phys, z_free]`` history on the
   dimensionless body-time grid ``Delta*``, samples future ``Z`` plans every ``commit`` steps,
   and interpolates them onto the body's ``view`` future control steps for :class:`~.driver.PactDriver`.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from humanoid_transfer.common.skill_state import SKILL_LAYOUT
from humanoid_transfer.transfer.latent.contract import (
    ContractClock,
    ContractDims,
    ContractGenerator,
    plan_integrals,
)
from humanoid_transfer.transfer.latent.memory import TimeGrid
from humanoid_transfer.transfer.latent.resampling import plan_interpolation, resample_rows
from humanoid_transfer.transfer.latent.pact.anchors import DriveLoads, KinematicAnchors
from humanoid_transfer.transfer.latent.pact.descriptors import (
    EFFORT_LIMIT_CLIP,
    GRAVITY,
    contact_joints,
    describe,
)
from humanoid_transfer.transfer.latent.pact.driver import anchor_inputs
from humanoid_transfer.transfer.latent.pact.mirror import SampleMirror
from humanoid_transfer.transfer.latent.pact.model import PactDims, stack_bodies
from humanoid_transfer.transfer.latent.pact.policy import SKILL, PactPolicy

_S_GRAV = SKILL_LAYOUT.slice_of("gravity")


def save_v3_flow(
    path: Path,
    generator: ContractGenerator,
    dims: ContractDims,
    clock: ContractClock,
    *,
    free_dim: int,
    source_body: str,
    task_name: str,
    pact_checkpoint: str,
    sigma: torch.Tensor | None = None,
    mode: str = "hybrid",
) -> None:
    """Save a PACT v3 Flow Matching generator (``hybrid``, ``pure_latent``, or ``phys27``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "pact_v3_flow",
        "mode": str(mode),
        "dims": asdict(dims),
        "clock": asdict(clock),
        "free_dim": int(free_dim),
        "source_body": source_body,
        "task_name": task_name,
        "pact_checkpoint": pact_checkpoint,
        "generator": {k: v.detach().cpu() for k, v in generator.state_dict().items()},
        "sigma": (sigma.detach().cpu() if sigma is not None else torch.zeros(dims.skill)),
    }
    torch.save(payload, path)


def load_v3_flow(path: Path, device: torch.device | str = "cpu") -> tuple[ContractGenerator, dict]:
    """Load a PACT v3 hybrid Flow Matching generator and its metadata."""
    saved = torch.load(path, map_location=device, weights_only=False)
    dims = ContractDims(**saved["dims"])
    clock = ContractClock(**saved["clock"])
    gen = ContractGenerator(dims, clock).to(device)
    gen.load_state_dict(saved["generator"])
    gen.eval()
    return gen, saved


@torch.no_grad()
def encode_expert_capture(
    capture_path: Path,
    pact_ckpt_path: Path | None,
    repo_root: Path,
    body: str = "g1",
    device: torch.device | str = "cuda",
    include_mirror: bool = True,
    batch_size: int = 4096,
    mode: str = "auto",
) -> dict[str, np.ndarray]:
    """Encode a single-robot expert capture into Flow Matching training trajectories.

    Modes:
    - ``"pure_latent"`` (PACT v3.1 ``unified_plan=True``): pure ``z_free (D_free,)`` trajectories
      in the aligned unified latent space ``Z`` (no 27D concatenation).
    - ``"hybrid"`` (PACT v3.0): ``[z_phys (27D), z_free (D_free)]``.
    - ``"phys27"`` (27D-only control): raw ``z_phys (27D)`` with exact sagittal mirror augmentation.
    - ``"auto"``: selects ``"pure_latent"`` if checkpoint has ``unified_plan=True``, ``"phys27"``
      if ``pact_ckpt_path is None``, else ``"hybrid"``.
    """
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    bodies_reg = {
        k: v
        for k, v in json.loads((repo_root / "transfer/bodies/bodies.json").read_text("utf-8")).items()
        if not k.startswith("$")
    }
    entry = bodies_reg[body]
    card = json.loads((repo_root / entry["card"]).read_text("utf-8"))
    unit = entry.get("leg_length_unit")
    desc = describe(card, leg_length=unit)
    contacts = contact_joints(card)

    data = np.load(capture_path)
    skill_phys = np.asarray(data["skill_state"], dtype=np.float32)  # (S, N, 27)
    steps, envs, _ = skill_phys.shape
    done = np.asarray(data["done"], dtype=bool)
    terminated = (
        np.asarray(data["terminated"], dtype=bool) if "terminated" in data.files else done.copy()
    )
    command = np.asarray(data["command"], dtype=np.float32)  # (S, N, 3)
    control_dt = float(data["control_dt"])
    leg_length = float(unit or data["leg_length"])
    q0 = (
        np.asarray(data["default_joint_pos"], dtype=np.float32)
        if "default_joint_pos" in data.files
        else np.asarray(card["joints"]["default_pos"], dtype=np.float32)
    )

    if mode == "auto":
        if pact_ckpt_path is None:
            mode = "phys27"
        else:
            ck_peek = torch.load(pact_ckpt_path, map_location="cpu", weights_only=False)
            mode = "pure_latent" if ck_peek.get("dims", {}).get("unified_plan", False) else "hybrid"

    if mode == "phys27":
        if not include_mirror:
            return {
                "skill_state": skill_phys,
                "command": command,
                "done": done,
                "terminated": terminated,
                "control_dt": np.array(control_dt, dtype=np.float64),
                "leg_length": np.array(leg_length, dtype=np.float64),
            }
        mirror = SampleMirror.for_body(repo_root, body, desc.joint_names, q0)
        z_phys_m = mirror.skill(skill_phys)
        cmd_m = command.copy()
        cmd_m[..., 1] *= -1.0
        cmd_m[..., 2] *= -1.0
        return {
            "skill_state": np.concatenate([skill_phys, z_phys_m], axis=1),
            "command": np.concatenate([command, cmd_m], axis=1),
            "done": np.concatenate([done, done], axis=1),
            "terminated": np.concatenate([terminated, terminated], axis=1),
            "control_dt": np.array(control_dt, dtype=np.float64),
            "leg_length": np.array(leg_length, dtype=np.float64),
        }

    if pact_ckpt_path is None:
        raise ValueError(f"mode={mode!r} requires pact_ckpt_path")
    ck = torch.load(pact_ckpt_path, map_location="cpu", weights_only=False)
    dims = PactDims(**ck["dims"])
    free_dim = int(dims.free_plan_dim)
    if free_dim <= 0:
        raise ValueError(f"{pact_ckpt_path}: checkpoint has free_plan_dim=0 (not a PACT v3 model)")

    anchors = KinematicAnchors(card, unit).to(dev)
    drive = DriveLoads(card, anchors).to(dev)

    model = PactPolicy(dims).to(dev).eval()
    model.load_state_dict(ck["state"])
    a_mean = torch.as_tensor(np.asarray(ck["a_mean"]), dtype=torch.float32, device=dev)
    a_std = torch.as_tensor(np.asarray(ck["a_std"]), dtype=torch.float32, device=dev)
    table = stack_bodies([desc], [contacts]).to(dev)
    emb_one = model.embodiment(table)

    q = np.asarray(data["joint_pos"], dtype=np.float32)  # (S, N, J)
    qd = np.asarray(data["joint_vel"], dtype=np.float32)  # (S, N, J)
    time_unit = math.sqrt(leg_length / GRAVITY)

    # Reconstruct projected gravity and base angular velocity
    if "projected_gravity" in data.files:
        grav = np.asarray(data["projected_gravity"], dtype=np.float32)
    else:
        grav = skill_phys[..., _S_GRAV].copy()
    omega = np.asarray(data["base_ang_vel"], dtype=np.float32)

    if "drive_stiffness" in data.files:
        drive.set_drives(
            np.asarray(data["drive_stiffness"], dtype=np.float32),
            np.asarray(data["drive_damping"], dtype=np.float32),
            np.asarray(data["drive_effort_limit"], dtype=np.float32),
        )
    if "joint_pos_target" in data.files:
        target = np.asarray(data["joint_pos_target"], dtype=np.float32)
    else:
        # Reconstruct PD targets from action_executed (shifted by 1 step, holding q0 at episode start)
        act_exec = np.asarray(data["action_executed"], dtype=np.float32)
        scale = float(card["control"]["action_scale"])
        target = np.broadcast_to(q0, q.shape).copy()
        prev_act = np.concatenate([act_exec[:1], act_exec[:-1]], axis=0)
        reset_mask = np.concatenate([np.ones((1, envs), dtype=bool), done[:-1]], axis=0)
        prev_act[reset_mask] = 0.0
        if prev_act.shape[-1] == q.shape[-1]:
            target = q0 + scale * prev_act
        else:
            target[..., : prev_act.shape[-1]] = q0[: prev_act.shape[-1]] + scale * prev_act

    # Compute per-step drive_ratio and anchor_in on GPU
    n_joints = q.shape[-1]
    total_rows = steps * envs
    q_flat = q.reshape(total_rows, n_joints)
    qd_flat = qd.reshape(total_rows, n_joints)
    tgt_flat = target.reshape(total_rows, n_joints)
    g_flat = grav.reshape(total_rows, 3)
    w_flat = omega.reshape(total_rows, 3)

    cmd_ratio = np.empty((total_rows, n_joints), dtype=np.float32)
    anc_flat = np.empty((total_rows, SKILL), dtype=np.float32)
    for s0 in range(0, total_rows, batch_size):
        s1 = min(total_rows, s0 + batch_size)
        qt = torch.as_tensor(q_flat[s0:s1], device=dev)
        qdt = torch.as_tensor(qd_flat[s0:s1], device=dev)
        tt = torch.as_tensor(tgt_flat[s0:s1], device=dev)
        gt = torch.as_tensor(g_flat[s0:s1], device=dev)
        wt = torch.as_tensor(w_flat[s0:s1], device=dev)
        cmd_ratio[s0:s1] = drive.drive_ratio(qt, qdt, tt).cpu().numpy()
        anc_flat[s0:s1] = anchor_inputs(anchors, drive, qt, qdt, gt, wt, tt).cpu().numpy()

    cmd_ratio = cmd_ratio.reshape(steps, envs, n_joints)
    anc_grid = anc_flat.reshape(steps, envs, SKILL)
    joint_step = np.stack([q - q0, qd * time_unit, cmd_ratio], axis=-1)  # (S, N, J, 3)
    imu_step = np.concatenate([grav, omega * time_unit], axis=-1)  # (S, N, 6)

    # Build episode-safe history windows (S, N, H) matching PactDriver's online refill
    hist = int(dims.history)
    ep_start = np.zeros((steps, envs), dtype=np.int32)
    for t_i in range(1, steps):
        ep_start[t_i] = np.where(done[t_i - 1], t_i, ep_start[t_i - 1])
    t_idx = np.arange(steps, dtype=np.int32)[:, None]
    offsets = np.arange(-(hist - 1), 1, dtype=np.int32)[None, None, :]  # (1, 1, H)
    win_t = np.maximum(t_idx[:, :, None] + offsets, ep_start[:, :, None])  # (S, N, H)
    env_grid = np.broadcast_to(np.arange(envs, dtype=np.int32)[None, :, None], win_t.shape)

    def _encode_all(j_step: np.ndarray, i_step: np.ndarray, a_step: np.ndarray) -> np.ndarray:
        z_out = np.empty((steps, envs, free_dim), dtype=np.float32)
        for t0 in range(0, steps, max(1, batch_size // max(envs, 1))):
            t1 = min(steps, t0 + max(1, batch_size // max(envs, 1)))
            wt_s = win_t[t0:t1]
            eg_s = env_grid[t0:t1]
            jo = j_step[wt_s, eg_s].transpose(0, 1, 3, 2, 4).reshape(-1, n_joints, hist, 3)
            im = i_step[wt_s, eg_s].reshape(-1, hist, 6)
            an = a_step[t0:t1].reshape(-1, SKILL)
            bsz = jo.shape[0]
            w_zero = torch.zeros(bsz, dtype=torch.long, device=dev)
            ec = (emb_one[0].expand(bsz, -1, -1), emb_one[1].expand(bsz, -1, -1))
            zf = model.encode_z_free(
                table.take(w_zero),
                torch.as_tensor(jo, device=dev),
                torch.as_tensor(im, device=dev),
                (torch.as_tensor(an, device=dev) - a_mean) / a_std,
                emb_cached=ec,
            )
            z_out[t0:t1] = zf.cpu().numpy().reshape(t1 - t0, envs, free_dim)
        return z_out

    z_free = _encode_all(joint_step, imu_step, anc_grid)
    z_full = z_free if mode == "pure_latent" else np.concatenate([skill_phys, z_free], axis=-1)

    if not include_mirror:
        return {
            "skill_state": z_full,
            "command": command,
            "done": done,
            "terminated": terminated,
            "control_dt": np.array(control_dt, dtype=np.float64),
            "leg_length": np.array(leg_length, dtype=np.float64),
        }

    # Exact sagittal mirror augmentation across environments
    mirror = SampleMirror.for_body(repo_root, body, desc.joint_names, q0)
    j_step_m = mirror.joint_obs(joint_step.transpose(0, 1, 2, 3).reshape(-1, n_joints, 1, 3)).reshape(
        steps, envs, n_joints, 3
    )
    i_step_m = mirror.imu(imu_step.reshape(-1, 1, 6)).reshape(steps, envs, 6)
    a_step_m = mirror.skill(anc_grid)
    z_free_m = _encode_all(j_step_m, i_step_m, a_step_m)
    if mode == "pure_latent":
        z_full_m = z_free_m
    else:
        z_phys_m = mirror.skill(skill_phys)
        z_full_m = np.concatenate([z_phys_m, z_free_m], axis=-1)
    cmd_m = command.copy()
    cmd_m[..., 1] *= -1.0
    cmd_m[..., 2] *= -1.0

    return {
        "skill_state": np.concatenate([z_full, z_full_m], axis=1),
        "command": np.concatenate([command, cmd_m], axis=1),
        "done": np.concatenate([done, done], axis=1),
        "terminated": np.concatenate([terminated, terminated], axis=1),
        "control_dt": np.array(control_dt, dtype=np.float64),
        "leg_length": np.array(leg_length, dtype=np.float64),
    }


class V3PlanRunner:
    """Closed-loop Flow Matching planner inside :class:`PactDriver` (matching ``ReferenceCommand`` L4).

    Supports both ``autonomous=True`` (the standard L4 contract: chains its own committed plans
    with training noise ``sigma``, tracks cumulative reference displacement for exact ``path``
    lag feedback, and prevents positive-feedback drift across embodiments) and ``autonomous=False``
    (physical history). Resamples both history and plans in ``resample_space="generator"``
    (log-warped foot loads via :func:`resample_rows`, avoiding stance-duration bias on bodies
    whose ``dt*`` differs from the generator grid such as NAO).
    """

    def __init__(
        self,
        generator: ContractGenerator,
        free_dim: int,
        control_dt: float,
        leg_length: float,
        view: int,
        num_envs: int,
        device: torch.device | str,
        zero_free: bool = False,
        seed: int = 0,
        mode: str = "hybrid",
        zero_perp: bool = False,
        sigma: torch.Tensor | None = None,
        autonomous: bool = True,
        resample_space: str = "generator",
    ) -> None:
        self.generator = generator.to(device).eval()
        self._blend_alpha: float = 0.0
        self._blend_vec: torch.Tensor | None = None
        self._free_scale: float | None = None
        blend_spec = os.environ.get("PACT_V3_FREE_BLEND", "").strip()
        if blend_spec and free_dim > 0:
            a_str, v_str = blend_spec.split(":", 1)
            if a_str == "scale":
                self._free_scale = float(v_str)
            else:
                self._blend_alpha = float(a_str)
                vec = [float(x) for x in v_str.split(",")]
                if len(vec) == free_dim:
                    self._blend_vec = torch.tensor(vec, dtype=torch.float32, device=device).view(
                        1, 1, free_dim
                    )
        self.mode = str(mode)
        self.free_dim = int(free_dim)
        self.skill = int(generator.skill)
        if self.mode == "pure_latent":
            if self.skill != self.free_dim or self.free_dim <= 0:
                raise ValueError(
                    f"pure_latent requires generator.skill == free_dim > 0, got {self.skill} vs {self.free_dim}"
                )
        elif self.mode == "phys27":
            if self.skill != SKILL:
                raise ValueError(f"phys27 requires generator.skill == {SKILL}, got {self.skill}")
        else:
            if self.skill != SKILL + self.free_dim:
                raise ValueError(f"generator.skill={self.skill} != {SKILL} + {self.free_dim}")
        self.device = torch.device(device)
        self.zero_free = bool(zero_free)
        self.zero_perp = bool(zero_perp)
        self.autonomous = bool(autonomous)
        self.resample_space = str(resample_space)
        self.leg_length = float(leg_length)
        self.time_unit = math.sqrt(self.leg_length / GRAVITY)
        self.dt_star = float(control_dt) / self.time_unit
        self.grid_step = float(generator.grid_step.item())
        self.view = int(view)
        self.num_envs = int(num_envs)
        self.rng = torch.Generator(device=self.device).manual_seed(seed)

        # Exact TimeGrid and plan_interpolation matching ReferenceCommand (command.py)
        grid = TimeGrid(step=self.grid_step, samples=int(generator.history))
        self.interpolation = torch.tensor(
            grid.interpolation(self.dt_star), dtype=torch.float32, device=self.device
        )  # (history, hist_steps)
        self.plan_matrix = plan_interpolation(
            self.grid_step, int(generator.horizon), self.dt_star
        ).to(self.device)  # (plan_length, horizon + 1)
        self.hist_len = int(self.interpolation.shape[1])
        self.plan_length = int(self.plan_matrix.shape[0])
        self.commit_steps = max(1, round(int(generator.commit) * self.grid_step / self.dt_star))
        self._rows = torch.arange(self.num_envs, device=self.device)
        self._view_offsets = torch.arange(self.view, device=self.device)

        # Training history noise sigma (used in autonomous chaining, matching ReferenceCommand)
        if sigma is not None and torch.as_tensor(sigma).numel() == self.skill:
            sig = torch.as_tensor(sigma, dtype=torch.float32, device=self.device).clone()
            if float(sig.abs().max().item()) == 0.0:
                sig = None
        else:
            sig = None
        if sig is None:
            sig = torch.full((self.skill,), 0.15, dtype=torch.float32, device=self.device)
            if self.mode == "pure_latent":
                sig[:] = 0.10
            elif self.mode == "hybrid":
                sig[SKILL:] = 0.10
        self.sigma = sig

        self.history = torch.zeros(num_envs, self.hist_len, self.skill, device=self.device)
        self.plan = torch.zeros(num_envs, self.plan_length, self.skill, device=self.device)
        self.integrals = torch.zeros(num_envs, self.plan_length, 3, device=self.device)
        self.start_com = torch.zeros(num_envs, 2, device=self.device)
        self.start_yaw = torch.zeros(num_envs, device=self.device)
        self.age = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.has_plan = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.last_path: torch.Tensor | None = None

    def reset(self, ids: torch.Tensor) -> None:
        with torch.inference_mode(False), torch.no_grad():
            idx = ids.detach().clone().to(device=self.device, dtype=torch.long)
            self.fresh[idx] = True
            self.has_plan[idx] = False
            self.age[idx] = 0

    def _clamp_free_norm(self, z_norm: torch.Tensor) -> torch.Tensor:
        """Keep the ``z_free`` slice strictly within ``StateEncoder``'s ``[-1, 1]`` tanh range."""
        if self.mode == "phys27" or self.free_dim <= 0:
            return z_norm
        sl = slice(None) if self.mode == "pure_latent" else slice(SKILL, None)
        mean = self.generator.skill_norm.mean[sl]
        std = self.generator.skill_norm.std[sl]
        lo = (-1.0 - mean) / std
        hi = (1.0 - mean) / std
        out = z_norm.clone()
        out[..., sl] = out[..., sl].clamp(min=lo, max=hi)
        return out

    def _compute_path(
        self,
        com: torch.Tensor,
        yaw: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        """Exact autonomous reference displacement in the body's heading frame (``command.py``)."""
        planned = self.integrals[self._rows[:, None], idx]  # (N, view, 3)
        c = torch.cos(self.start_yaw)[:, None]
        s = torch.sin(self.start_yaw)[:, None]
        length = self.leg_length
        dx = self.start_com[:, None, 0] - com[:, None, 0] + length * (
            c * planned[..., 0] - s * planned[..., 1]
        )
        dy = self.start_com[:, None, 1] - com[:, None, 1] + length * (
            s * planned[..., 0] + c * planned[..., 1]
        )
        cb, sb = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        turn = self.start_yaw[:, None] + planned[..., 2] - yaw[:, None]
        path = torch.stack(
            [
                (cb * dx + sb * dy) / length,
                (-sb * dx + cb * dy) / length,
                torch.atan2(torch.sin(turn), torch.cos(turn)),
            ],
            dim=-1,
        )
        return torch.nan_to_num(path, nan=0.0).clamp(-50.0, 50.0)

    def _advance(
        self,
        z_raw: torch.Tensor,
        command_froude: torch.Tensor,
        frame: tuple[torch.Tensor, torch.Tensor] | None = None,
        decode_phys_fn=None,
    ) -> torch.Tensor:
        """Advance history, redraw due plans, and return interpolated ``plan_raw (N, view, D)``."""
        with torch.inference_mode(False), torch.no_grad():
            z_raw = z_raw.detach().clone()
            cmd = command_froude.detach().clone()
            com = frame[0].detach().clone() if frame is not None else None
            yaw = frame[1].detach().clone() if frame is not None else None

            z_norm = self._clamp_free_norm(self.generator.skill_norm(z_raw))
            refill = self.fresh.clone()
            carried = ~refill

            filled = z_norm[:, None, :].expand_as(self.history)
            if self.autonomous:
                due_idx = self.age.clamp(max=self.plan_length - 1)
                due = self.plan[self._rows, due_idx]
                due_noise = torch.randn(
                    due.shape, generator=self.rng, device=self.device, dtype=due.dtype
                )
                due = self._clamp_free_norm(due + self.sigma * due_noise)
                planned = torch.cat([self.history[:, 1:], due[:, None]], dim=1)
                following = carried & self.has_plan
                self.history.copy_(
                    torch.where(
                        refill[:, None, None],
                        filled,
                        torch.where(following[:, None, None], planned, self.history),
                    )
                )
            else:
                shifted = torch.cat([self.history[:, 1:], z_norm[:, None]], dim=1)
                self.history.copy_(
                    torch.where(
                        refill[:, None, None],
                        filled,
                        torch.where(carried[:, None, None], shifted, self.history),
                    )
                )

            self.age.copy_(torch.where(refill, torch.zeros_like(self.age), self.age + 1))
            draw = refill | (~self.has_plan) | (self.age >= self.commit_steps)
            if draw.any():
                ids = torch.nonzero(draw).flatten()
                anchor = refill[ids] | (~self.has_plan[ids]) | (not self.autonomous)
                if com is not None and yaw is not None:
                    held = (self.age[ids] - 1).clamp(0, self.plan_length - 1)
                    moved = self.integrals[ids, held]
                    c_s, s_s = torch.cos(self.start_yaw[ids]), torch.sin(self.start_yaw[ids])
                    ref_com = self.start_com[ids] + self.leg_length * torch.stack(
                        [
                            c_s * moved[:, 0] - s_s * moved[:, 1],
                            s_s * moved[:, 0] + c_s * moved[:, 1],
                        ],
                        dim=-1,
                    )
                    ref_yaw = self.start_yaw[ids] + moved[:, 2]

                window = resample_rows(
                    self.generator, self.interpolation, self.history[ids], self.resample_space
                )
                noise = torch.randn(
                    len(ids), self.generator.noise_size, generator=self.rng, device=self.device
                )
                plan = self.generator.sample(window, cmd[ids], noise).float()
                plan = torch.nan_to_num(plan, nan=0.0).clamp(-50.0, 50.0)
                plan = self._clamp_free_norm(plan)
                full = torch.cat([window[:, -1:], plan], dim=1)
                rows = resample_rows(
                    self.generator, self.plan_matrix, full, self.resample_space
                )
                rows = self._clamp_free_norm(rows)
                self.plan[ids] = rows

                plan_raw_grid = self.generator.skill_norm.inverse(plan)
                if self.mode == "pure_latent":
                    phys_grid = (
                        decode_phys_fn(plan_raw_grid.clamp(-1.0, 1.0))
                        if decode_phys_fn is not None
                        else None
                    )
                else:
                    phys_grid = plan_raw_grid[..., :SKILL]
                if phys_grid is not None:
                    integ = plan_integrals(phys_grid, self.grid_step)
                    integ = torch.cat([torch.zeros_like(integ[:, :1]), integ], dim=1)
                    self.integrals[ids] = torch.einsum("lk,nkd->nld", self.plan_matrix, integ)
                if com is not None and yaw is not None:
                    self.start_com[ids] = torch.where(anchor[:, None], com[ids], ref_com)
                    self.start_yaw[ids] = torch.where(anchor, yaw[ids], ref_yaw)
                self.age[ids] = 0
                self.has_plan[ids] = True

            self.fresh[:] = False
            idx = (self.age[:, None] + self._view_offsets[None, :]).clamp(max=self.plan_length - 1)
            plan_norm = self.plan[self._rows[:, None], idx]
            plan_raw = self.generator.skill_norm.inverse(plan_norm)
            if com is not None and yaw is not None and (
                self.mode != "pure_latent" or decode_phys_fn is not None
            ):
                self.last_path = self._compute_path(com, yaw, idx)
            else:
                self.last_path = None
            return plan_raw

    def step_latent(
        self,
        z_free: torch.Tensor,
        command_froude: torch.Tensor,
        frame: tuple[torch.Tensor, torch.Tensor] | None = None,
        decode_phys_fn=None,
    ) -> torch.Tensor:
        """Pure unified latent Flow Matching (``mode == 'pure_latent'``): ``-> plan_free (N, view, D)``."""
        plan_free = self._advance(
            z_free, command_froude, frame=frame, decode_phys_fn=decode_phys_fn
        ).clamp(-1.0, 1.0)
        if self.zero_free:
            plan_free = torch.zeros_like(plan_free)
        return plan_free

    def step_phys(
        self,
        z_phys_raw: torch.Tensor,
        command_froude: torch.Tensor,
        frame: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Pure 27D physical Flow Matching control (``mode == 'phys27'``): ``-> plan_phys (N, view, 27)``."""
        return self._advance(z_phys_raw, command_froude, frame=frame)

    def step(
        self,
        z_phys_raw: torch.Tensor,
        z_free: torch.Tensor,
        command_froude: torch.Tensor,
        frame: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance rolling history, redraw due plans, and return ``(plan_phys, plan_free)``."""
        z_raw = torch.cat([z_phys_raw.detach().clone(), z_free.detach().clone()], dim=-1)
        plan_raw = self._advance(z_raw, command_froude, frame=frame)
        plan_phys = plan_raw[..., :SKILL]
        plan_free = plan_raw[..., SKILL:].clamp(-1.0, 1.0)
        if self.zero_free:
            plan_free = torch.zeros_like(plan_free)
        elif self._free_scale is not None:
            plan_free = (self._free_scale * plan_free).clamp(-1.0, 1.0)
        elif self._blend_vec is not None and self._blend_alpha > 0.0:
            plan_free = (
                (1.0 - self._blend_alpha) * plan_free + self._blend_alpha * self._blend_vec
            ).clamp(-1.0, 1.0)
        return plan_phys, plan_free


__all__ = ["V3PlanRunner", "encode_expert_capture", "load_v3_flow", "save_v3_flow"]

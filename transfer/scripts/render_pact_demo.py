"""Record a closed-loop simulation clip of one PACT policy driving a humanoid in Isaac Sim.

Uses the exact deployed evaluation path of the ICML benchmark (autonomous contract
generator + kinematic state estimator + symmetrised PACT v2.3 driver) with a smooth
heading-aligned tracking camera scaled by each body's leg length ``L`` (so a 0.58 m NAO
and a 1.80 m H1 fill the frame identically).

Runs windowed (not ``--headless``) because RTX offscreen capture crashes in
``rtx.scenedb`` on hybrid-GPU Windows laptops (see ``g1/scripts/render_gait.py``).

Usage::

    python transfer/scripts/render_pact_demo.py \
        --body g1 --mode walk \
        --pact-model logs/icml/models/pact_d_s2.pt \
        --output media/clips/g1_walk.mp4
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, ValueError):  # pragma: no cover
    pass

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXTENSION_ROOT = _REPO_ROOT / "source" / "humanoid_transfer"
_SCRIPTS_ROOT = _REPO_ROOT / "transfer" / "scripts"
for _p in (_EXTENSION_ROOT, _SCRIPTS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODES = {
    "walk": {
        "generator": "flat_dagger2",
        "command_g1": (0.55, 0.0, 0.0),
        "cam_offset_L": (1.6, -2.85, 0.50),
    },
    "sidestep": {
        "generator": "mt18_no_sidestep",
        "command_g1": (0.0, 0.25, 0.0),
        "cam_offset_L": (2.85, -1.05, 0.50),
    },
    "sidestep_fast": {
        "generator": "mt18_no_sidestep",
        "command_g1": (0.0, 0.45, 0.0),
        "cam_offset_L": (2.85, -1.05, 0.50),
    },
    "backward": {
        "generator": "mt18_no_sidestep",
        "command_g1": (-0.50, 0.0, 0.0),
        "cam_offset_L": (1.8, -2.75, 0.50),
    },
    "jog": {
        "generator": "base_jog_b4",
        "command_g1": (1.25, 0.0, 0.0),
        "cam_offset_L": (1.6, -2.85, 0.50),
    },
}


def _configure_env(body: str, mode: str, upright_height: str | None = None) -> tuple[str, float, float, float]:
    """Export the exact deployed L4 tracking-task env vars before AppLauncher/gym.make."""
    from body_conditions import resolve

    info = resolve(body)
    gen = MODES[mode]["generator"]
    task_gen = _REPO_ROOT / f"logs/contract/{gen}_zs_{body}_teacher_{body}/generator.pt"
    if not task_gen.is_file():
        raise FileNotFoundError(f"Refitted generator not found: {task_gen}")

    cond = info["conditions"]
    own_contract = cond["HUMANOID_CONTRACT"]

    os.environ["HUMANOID_SYMMETRY"] = "loss"
    os.environ["HUMANOID_HEADS"] = "0"
    os.environ["HUMANOID_PLAN_TRUST"] = "0"
    os.environ["HUMANOID_PROCEDURAL"] = "0.7"
    os.environ["HUMANOID_CONTRACT"] = str(task_gen)
    os.environ["HUMANOID_OBSERVE_UNITS"] = str(own_contract)
    os.environ["HUMANOID_LOAD_SPACE"] = str(cond.get("HUMANOID_LOAD_SPACE") or "log")
    if upright_height is not None:
        os.environ["HUMANOID_UPRIGHT_HEIGHT"] = upright_height
    if cond.get("HUMANOID_POSTURE_CONTRACT"):
        os.environ["HUMANOID_POSTURE_CONTRACT"] = str(cond["HUMANOID_POSTURE_CONTRACT"])
    else:
        os.environ.pop("HUMANOID_POSTURE_CONTRACT", None)
    for drop in ("HUMANOID_TASKS", "HUMANOID_TASK_WEIGHTS", "HUMANOID_PLAN_CONTACT", "HUMANOID_PROCEDURAL_DUTY"):
        os.environ.pop(drop, None)

    return info["play_task"], float(info["unit"]), float(info["speed_scale"]), float(info["turn_scale"])


parser = argparse.ArgumentParser(description="Render a closed-loop PACT or teacher simulation video clip.")
parser.add_argument("--body", required=True, choices=("g1", "nao", "h1", "cassie", "digit"))
parser.add_argument("--mode", required=True, choices=tuple(MODES.keys()))
parser.add_argument("--driver", choices=("pact", "teacher"), default="pact")
parser.add_argument("--pact-model", type=Path, default=None)
parser.add_argument("--pact-v3-generator", type=Path, default=None, help="PACT v3 43D Flow Matching generator.")
parser.add_argument("--pact-v3-zero-free", action="store_true", help="Zero z_free input (27D control / phys27 mode).")
parser.add_argument("--teacher-policy", type=Path, default=None, help="Override TorchScript teacher path.")
parser.add_argument("--upright-height", choices=("0", "1"), default=None, help="Set HUMANOID_UPRIGHT_HEIGHT.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--preview-png", type=Path, default=None)
parser.add_argument("--frames", type=int, default=125, help="Output video frames (125 @ 25 fps = 5.0 s).")
parser.add_argument("--frame-stride", type=int, default=2, help="Sim steps per frame (2 @ 50 Hz = 25 fps).")
parser.add_argument("--settle-steps", type=int, default=90, help="Warm-up steps before recording.")
parser.add_argument("--cam-width", type=int, default=426)
parser.add_argument("--cam-height", type=int, default=360)
parser.add_argument("--fps", type=int, default=25)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max-retries", type=int, default=4, help="Retry with next seed if env falls.")

from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

PLAY_TASK, LEG_LENGTH, SPEED_SCALE, TURN_SCALE = _configure_env(
    args_cli.body, args_cli.mode, args_cli.upright_height
)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

import humanoid_transfer.tasks  # noqa: F401
from humanoid_transfer.transfer.latent.contract import load_contract
from humanoid_transfer.transfer.latent.pact.anchors import DriveLoads, KinematicAnchors
from humanoid_transfer.transfer.latent.pact.descriptors import contact_joints, describe
from humanoid_transfer.transfer.latent.pact.driver import PactDriver
from humanoid_transfer.transfer.latent.pact.mirror import SampleMirror
from pact_check_anchors import sole_override

COMMAND = "base_velocity"


def _drive_parameters(robot) -> dict[str, np.ndarray]:
    count = len(robot.joint_names)
    out = {
        key: np.full(count, np.nan, dtype=np.float32)
        for key in ("drive_stiffness", "drive_damping", "drive_effort_limit")
    }
    for actuator in robot.actuators.values():
        index = actuator.joint_indices
        if isinstance(index, slice):
            index = list(range(count))[index]
        index = [int(i) for i in (index.tolist() if hasattr(index, "tolist") else index)]
        for key, value in (
            ("drive_stiffness", actuator.stiffness),
            ("drive_damping", actuator.damping),
            ("drive_effort_limit", actuator.effort_limit),
        ):
            row = value[0] if isinstance(value, torch.Tensor) and value.ndim == 2 else value
            row = row.detach().cpu().numpy() if isinstance(row, torch.Tensor) else row
            out[key][index] = np.broadcast_to(np.asarray(row, dtype=np.float32), len(index))
    return out


def _make_pact(inner, term, robot, body: str, model_path: Path) -> PactDriver:
    registry = json.loads((_REPO_ROOT / "transfer/bodies/bodies.json").read_text("utf-8"))
    entry = registry[body]
    card = json.loads((_REPO_ROOT / entry["card"]).read_text("utf-8"))
    unit = entry.get("leg_length_unit")
    descriptor = describe(card, leg_length=unit)
    anchors = KinematicAnchors(card, unit, sole_override(body))
    drive = DriveLoads(card, anchors)
    drives = _drive_parameters(robot)
    drive.set_drives(drives["drive_stiffness"], drives["drive_damping"], drives["drive_effort_limit"])

    actions = inner.action_manager
    action = actions.get_term(actions.active_terms[0])
    joints = action._joint_ids
    joints = joints if isinstance(joints, slice) else [int(j) for j in joints]
    scale = action._scale
    scale = scale[0] if isinstance(scale, torch.Tensor) else float(scale)
    default = robot.data.default_joint_pos[0]

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    norm = term.generator.skill_norm
    if getattr(term.cfg, "observe_units", None):
        norm = load_contract(term.cfg.observe_units, inner.device).generator.skill_norm
    mirror = SampleMirror.for_body(_REPO_ROOT, body, descriptor.joint_names, default.cpu().numpy())
    v3_runner = None
    if args_cli.pact_v3_generator is not None:
        from humanoid_transfer.transfer.latent.pact.v3_flow import V3PlanRunner, load_v3_flow

        gen_v3, meta_v3 = load_v3_flow(args_cli.pact_v3_generator, inner.device)
        v3_runner = V3PlanRunner(
            gen_v3,
            int(meta_v3["free_dim"]),
            float(inner.step_dt),
            float(descriptor.leg_length),
            term.view,
            inner.num_envs,
            inner.device,
            zero_free=args_cli.pact_v3_zero_free,
            seed=args_cli.seed,
            mode=str(meta_v3.get("mode", "hybrid")),
            sigma=meta_v3.get("sigma"),
            autonomous=True,
            resample_space="generator",
        )

    return PactDriver(
        checkpoint,
        descriptor,
        contact_joints(card),
        anchors,
        drive,
        default,
        joints,
        scale,
        term.view,
        norm.mean,
        norm.std,
        float(inner.step_dt),
        inner.num_envs,
        inner.device,
        mirror=mirror,
        v3_runner=v3_runner,
    )


def main() -> int:
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(PLAY_TASK, num_envs=1)
    cfg.seed = args_cli.seed
    command_cfg = getattr(cfg.commands, COMMAND)
    command_cfg.autonomous = True
    command_cfg.use_encoder = True
    command_cfg.estimator = "kinematic"
    command_cfg.rel_standing_envs = 0.0
    command_cfg.heading_command = False
    command_cfg.resampling_time_range = (30.0, 30.0)

    vx_g1, vy_g1, wz_g1 = MODES[args_cli.mode]["command_g1"]
    vx = vx_g1 * SPEED_SCALE
    vy = vy_g1 * SPEED_SCALE
    wz = wz_g1 * TURN_SCALE
    command_cfg.ranges.lin_vel_x = (vx, vx)
    command_cfg.ranges.lin_vel_y = (vy, vy)
    command_cfg.ranges.ang_vel_z = (wz, wz)

    # Render above DLSS minimum input resolution (300 px) to avoid border artifacts,
    # then Lanczos-downsample cleanly to (cam_width, cam_height).
    cfg.viewer.resolution = (max(640, args_cli.cam_width), max(540, args_cli.cam_height))
    cfg.viewer.eye = (2.5 * LEG_LENGTH, -2.5 * LEG_LENGTH, 1.3 * LEG_LENGTH)
    cfg.viewer.lookat = (0.0, 0.0, 0.8 * LEG_LENGTH)

    env = gym.make(PLAY_TASK, cfg=cfg, render_mode="rgb_array")
    inner = env.unwrapped
    device = inner.device
    robot = inner.scene["robot"]
    term = inner.command_manager.get_term(COMMAND)
    if args_cli.driver == "teacher":
        from body_conditions import resolve

        t_policy = args_cli.teacher_policy or Path(resolve(args_cli.body)["policy"])
        print(f"[demo] loading PPO teacher {t_policy} for {args_cli.body} ({args_cli.mode})...")
        teacher_jit = torch.jit.load(str(t_policy), map_location=device).eval()
        pact = None
        print("[demo] PPO teacher ready.")
    else:
        if args_cli.pact_model is None:
            raise ValueError("--driver pact requires --pact-model")
        print(f"[demo] loading PACT model {args_cli.pact_model} for {args_cli.body} ({args_cli.mode})...")
        pact = _make_pact(inner, term, robot, args_cli.body, args_cli.pact_model)
        teacher_jit = None
        print("[demo] PACT driver ready.")

    def act(obs):
        with torch.inference_mode():
            if teacher_jit is not None:
                return teacher_jit(obs["policy"])
            return pact(
                obs["policy"],
                robot.data.joint_pos,
                robot.data.joint_vel,
                robot.data.joint_pos_target,
                robot.data.projected_gravity_b,
                robot.data.root_ang_vel_b,
                command=term.command,
                frame=term.frame(),
            )

    registry = json.loads((_REPO_ROOT / "transfer/bodies/bodies.json").read_text("utf-8"))
    body_entry = registry[args_cli.body]
    j_names = list(robot.joint_names)
    yaw_ids = [j_names.index(n) for n in body_entry.get("hip_yaw_joints", []) if n in j_names]
    roll_ids = [j_names.index(n) for n in body_entry.get("hip_roll_joints", []) if n in j_names]
    knee_ids = [i for i, n in enumerate(j_names) if "knee" in n.lower()]

    cx_L, cy_L, cz_L = MODES[args_cli.mode]["cam_offset_L"]
    best_frames: list[np.ndarray] = []
    best_falls = 999

    for attempt in range(args_cli.max_retries):
        seed_now = args_cli.seed + attempt
        torch.manual_seed(seed_now)
        obs, _ = env.reset(seed=seed_now)
        if pact is not None:
            pact.reset(torch.tensor([0], device=device))

        nominal_z = float(robot.data.root_pos_w[0, 2].detach().cpu())
        print(f"[demo] attempt={attempt + 1} seed={seed_now}: settling {args_cli.settle_steps} steps...")
        # Settle into periodic gait.
        for _ in range(args_cli.settle_steps):
            obs, _, term_t, trunc_t, _ = env.step(act(obs))
            if bool((term_t | trunc_t)[0]) and pact is not None:
                pact.reset(torch.tensor([0], device=device))

        base0 = robot.data.root_pos_w[0].detach()
        quat0 = robot.data.root_quat_w[0].detach()
        smooth_xy = base0[:2].clone()
        smooth_yaw = torch.atan2(
            2.0 * (quat0[0] * quat0[3] + quat0[1] * quat0[2]),
            1.0 - 2.0 * (quat0[2] ** 2 + quat0[3] ** 2),
        )

        frames: list[np.ndarray] = []
        falls = 0
        vels = []
        q_hist = []
        h_hist = []
        for idx in range(args_cli.frames + 1):
            for _ in range(args_cli.frame_stride):
                obs, _, term_t, trunc_t, _ = env.step(act(obs))
                if bool(term_t[0]):
                    falls += 1
                if bool((term_t | trunc_t)[0]) and pact is not None:
                    pact.reset(torch.tensor([0], device=device))

            base = robot.data.root_pos_w[0].detach()
            quat = robot.data.root_quat_w[0].detach()
            vel = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
            vels.append(vel)
            q_hist.append(robot.data.joint_pos[0].detach().cpu().numpy())
            h_hist.append(float(base[2].detach().cpu()) / LEG_LENGTH)
            yaw = torch.atan2(
                2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                1.0 - 2.0 * (quat[2] ** 2 + quat[3] ** 2),
            )
            # Smooth dolly tracking (avoids vertical bobbing and snap resets)
            if torch.norm(base[:2] - smooth_xy) > 0.8 * LEG_LENGTH:
                smooth_xy = base[:2].clone()
                smooth_yaw = yaw.clone()
            else:
                smooth_xy = 0.82 * smooth_xy + 0.18 * base[:2]
                dyaw = torch.atan2(torch.sin(yaw - smooth_yaw), torch.cos(yaw - smooth_yaw))
                smooth_yaw = smooth_yaw + 0.12 * dyaw

            anchor = np.array([float(smooth_xy[0]), float(smooth_xy[1]), nominal_z], dtype=np.float64)
            c, s = math.cos(float(smooth_yaw)), math.sin(float(smooth_yaw))
            ox, oy, oz = cx_L * LEG_LENGTH, cy_L * LEG_LENGTH, cz_L * LEG_LENGTH
            eye = anchor + np.array([c * ox - s * oy, s * ox + c * oy, oz], dtype=np.float64)
            target = anchor + np.array([0.0, 0.0, -0.10 * LEG_LENGTH], dtype=np.float64)
            inner.sim.set_camera_view(eye=eye, target=target)
            rgb = env.render()
            if idx > 0 and rgb is not None:
                arr = rgb[..., :3] if rgb.shape[-1] == 4 else rgb
                if arr.shape[1] != args_cli.cam_width or arr.shape[0] != args_cli.cam_height:
                    arr = np.asarray(
                        Image.fromarray(arr.astype(np.uint8)).resize(
                            (args_cli.cam_width, args_cli.cam_height), Image.Resampling.LANCZOS
                        )
                    )
                frames.append(arr.astype(np.uint8))
            if idx > 0 and (idx % 25 == 0 or idx == args_cli.frames):
                print(f"[demo] captured frame {idx}/{args_cli.frames} (falls={falls})")

        mean_v = np.mean(vels, axis=0)
        q_arr = np.degrees(np.asarray(q_hist))
        yaw_deg = np.median(np.abs(q_arr[:, yaw_ids])) if yaw_ids else float("nan")
        roll_deg = np.median(np.abs(q_arr[:, roll_ids])) if roll_ids else float("nan")
        knee_deg = np.median(q_arr[:, knee_ids]) if knee_ids else float("nan")
        med_h = float(np.median(h_hist))
        print(
            f"[demo] body={args_cli.body} mode={args_cli.mode} attempt={attempt + 1} seed={seed_now} "
            f"falls={falls} mean_vel_b=({mean_v[0]:+.2f}, {mean_v[1]:+.2f}) m/s "
            f"(cmd=({vx:+.2f}, {vy:+.2f}) m/s) "
            f"| |hip_yaw|={yaw_deg:.1f}deg |hip_roll|={roll_deg:.1f}deg knee={knee_deg:.1f}deg root_z/L={med_h:.3f}"
        )
        if falls < best_falls:
            best_falls = falls
            best_frames = frames
        if falls == 0:
            break

    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(args_cli.output),
        fps=args_cli.fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=2,
    ) as writer:
        for frame in best_frames:
            writer.append_data(frame)

    if args_cli.preview_png is not None and best_frames:
        args_cli.preview_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(best_frames[len(best_frames) // 2]).save(args_cli.preview_png)

    print(f"[demo] wrote {args_cli.output} ({len(best_frames)} frames @ {args_cli.fps} fps, falls={best_falls})")
    env.close()
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        simulation_app.close()
    raise SystemExit(code)

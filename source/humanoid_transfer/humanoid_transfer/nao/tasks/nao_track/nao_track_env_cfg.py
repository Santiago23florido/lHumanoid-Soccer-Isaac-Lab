"""The NAO following the walk's contract: the second body, nothing of the task retrained.

Built from the same pieces as the G1's tracking task
(:mod:`humanoid_transfer.transfer.tasks.tracking`), on Isaac Lab's
locomotion scaffold with the NAO's own body:

* **Robot.** :func:`~humanoid_transfer.nao.assets.get_nao_stand_cfg` -- the
  derived PD gains, the nominal crouch, contact reporting. Nothing of the
  frozen standing task is imported, only the body.
* **Actions.** Offsets on the 19 actuated joints, 0.25 rad per unit, around
  the crouch, as the standing study validated; held joints keep their targets.
* **Command.** The walk's contract generator, unchanged. Its command is
  dimensionless, so the NAO's velocity range is the teacher's expressed in the
  NAO's units: 0.2488 m/s on the G1 is 0.153 m/s here, the Froude-matched
  0.15 m/s the study was designed around. Plans are read at the NAO's control
  instants: at 50 Hz a step is 0.126 ``T`` against the G1's 0.077 ``T``.
* **Rewards.** The same contract terms and weights as the G1's; for the body,
  the same kind of terms -- action rate, joint limits, the fall penalty and a
  default posture for the arms and head the contract leaves free.
* **Terminations.** A fall: the base below 0.18 m or tilted past 0.8 rad.

The generator reads the true ``z*`` plus noise the size of the G1 encoder's
error: there is no NAO encoder yet, and the plan is what the NAO must learn to
follow, whichever estimate later feeds it.
"""

from __future__ import annotations

import os
from pathlib import Path

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_tasks.manager_based.locomotion.velocity import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)

from ....transfer.embodiment import G1, NAO
from ....transfer.latent.task_set import task_specs, task_weights
from ....transfer.tasks.tracking import (
    OCTAVE_WEIGHTS,
    OCTAVES,
    ReferenceCommandCfg,
    contract_left,
    contract_likelihood,
    contract_path,
    contract_privileged,
    contract_view,
)
from ....transfer.tasks.tracking.contact_reward import contact_schedule
from ...assets import nao_kinematics as nk
from ...assets.nao import NAO_STAND_JOINT_POS, get_nao_stand_cfg

REPO_ROOT = Path(__file__).resolve().parents[6]
DEFAULT_CONTRACT = REPO_ROOT / "logs" / "contract" / "walk_starts" / "generator.pt"
CONTRACT = os.environ.get("HUMANOID_CONTRACT", str(DEFAULT_CONTRACT))
POSTURE_CONTRACT = os.environ.get("HUMANOID_POSTURE_CONTRACT", CONTRACT)
"""The contract the NAO's tracker was trained on, which fixes its nominal crouch: the
posture belongs to the body's tracker, so another task's contract must not move it."""
START_WINDOWS = os.environ.get(
    "HUMANOID_START_WINDOWS", str(REPO_ROOT / "g1" / "rollouts" / "teacher_states.npz")
)
"""Demonstrations a start is seeded from; another task's, to start inside its motion."""
PROCEDURAL = float(os.environ.get("HUMANOID_PROCEDURAL", "0"))
"""Share of training episodes following the point-mass biped's plans."""

CALIBRATION = REPO_ROOT / "transfer" / "results" / "procedural_calibration.json"
LOAD_SPACE = os.environ.get("HUMANOID_LOAD_SPACE", "linear")
"""How the reward scores the feet's loads (``ReferenceCommandCfg.load_space``)."""
RESAMPLE_SPACE = os.environ.get("HUMANOID_RESAMPLE", "linear")
PLAN_CONTACT = os.environ.get("HUMANOID_PLAN_CONTACT", "as_drawn")
"""Whether a plan's loaded feet are put on the ground (``ReferenceCommandCfg.plan_contact``)."""
OBSERVE_UNITS = os.environ.get("HUMANOID_OBSERVE_UNITS") or None
"""The contract whose units the tracker observes in (``ReferenceCommandCfg.observe_units``)."""
"""How plans and histories are read between the generator's grid and this body's steps
(``ReferenceCommandCfg.resample_space``)."""
PROCEDURAL_DUTY = (
    tuple(float(v) for v in os.environ["HUMANOID_PROCEDURAL_DUTY"].split(","))
    if os.environ.get("HUMANOID_PROCEDURAL_DUTY")
    else None
)
"""The procedural biped's duty range (``ReferenceCommandCfg.procedural_duty``); unset keeps
the family's, "0.55,0.95" restricts it to walks."""
CONTACT_REWARD = float(os.environ.get("HUMANOID_CONTACT_REWARD", "0"))
"""Weight of the plan's contact schedule in the reward (``tracking/contact_reward.py``); 0: off."""
HIP_YAW_WEIGHT = float(os.environ.get("HUMANOID_HIP_YAW_WEIGHT", "0.50"))
"""L1 deviation penalty on hip yaw-pitch joints (null-space of foot position in z*)."""
HIP_ROLL_WEIGHT = float(os.environ.get("HUMANOID_HIP_ROLL_WEIGHT", "0.15"))
"""L1 deviation penalty on hip roll joints."""
UPRIGHT_HEIGHT = os.environ.get("HUMANOID_UPRIGHT_HEIGHT", "1") == "1"
"""Walk around NAO's natural standing crouch instead of the extreme 89.4 deg contract crouch."""
CURRICULUM_MODE = os.environ.get("HUMANOID_CURRICULUM", "0")
"""Draw the procedural plans by the tracker's contact error (``latent/curriculum.py``): "1" by
its disagreement, "bias" by its signed contact error, "gait" by its largest relative duty
or cadence error; its record goes to
``HUMANOID_CURRICULUM_LOG`` (an ``.npz``) when that is set."""
CURRICULUM = CURRICULUM_MODE in ("1", "bias", "gait")
CURRICULUM_SCORE = CURRICULUM_MODE if CURRICULUM_MODE in ("bias", "gait") else "disagreement"
CURRICULUM_LOG = os.environ.get("HUMANOID_CURRICULUM_LOG") or None
LOAD_SHAPE = tuple(float(v) for v in os.environ.get("HUMANOID_LOAD_SHAPE", "1,1").split(","))
"""Range of the procedural stances' load-profile warp
(``ReferenceCommandCfg.procedural_load_shape``)."""
LOAD_PRECISION = REPO_ROOT / "transfer" / "results" / "load_log_precision_nao.json"
TASKS = os.environ.get("HUMANOID_TASKS", "")
"""A task set (``transfer/scripts/base_task_set.py``): the decoder also trains on these tasks'
plans (``ReferenceCommandCfg.tasks``). Empty: the walk alone."""
TASK_WEIGHTS = task_weights(os.environ.get("HUMANOID_TASK_WEIGHTS", ""))
SOLE = os.environ.get("HUMANOID_SOLE", "urdf")
"""Where ``z*`` puts each foot (:func:`sole_points`): ``urdf``, the URDF's sole frame, as
every NAO tracker before W6 had it, or ``contact``, where a flat, loaded foot
rests in the simulator, :data:`~humanoid_transfer.nao.assets.nao_kinematics.SOLE_REST`
lower -- the G1's definition, so a stance sole reads height 0 as every plan asks."""
if SOLE not in ("urdf", "contact"):
    raise ValueError(f"HUMANOID_SOLE must be 'urdf' or 'contact', not {SOLE!r}")
LEG_GAIN = float(os.environ.get("HUMANOID_NAO_LEG_GAIN", "1"))
"""The leg drives made faster as ``K g``, ``D sqrt(g)``
(:func:`~humanoid_transfer.nao.assets.nao_kinematics.scaled_drive_gains`). The damping
ratio against every inertia is kept, and the time constant ``D / K`` is divided by
``sqrt(g)``. W7 probes it; 1, the derived gains, everywhere else."""

COMMAND = "base_velocity"
BASE_BODY = "base_link"
FOOT_BODIES = list(nk.FOOT_BODIES)
TEACHER_TOP_SPEED = 0.2488351441615056
"""The pinned teacher's forward command cap, m/s (``g1/policy/teacher_policy.json``)."""

TEACHER_DIMENSIONLESS_SPEED = TEACHER_TOP_SPEED / G1.units.velocity
"""The walk's top command in ``V``, the unit every body shares."""

ACTUATED = SceneEntityCfg("robot", joint_names=list(nk.ACTUATED_JOINTS), preserve_order=True)
FREE_JOINTS = SceneEntityCfg(
    "robot",
    joint_names=list(nk.ARM_ACTUATED_JOINTS) + ["HeadYaw", "HeadPitch"],
    preserve_order=True,
)


def contract_posture(contract: str) -> dict[str, float]:
    """The NAO's crouch whose CoM height, in leg lengths, is the contract's mean.

    ``z*`` is in each body's leg lengths, and the two bodies are not geometrically
    similar: in its nominal crouch the NAO's centre of mass sits 1.084 ``L`` above
    its soles, where the G1 walks at 0.95 ``L`` -- 99 tolerances apart, nine
    tenths of the error of a NAO that otherwise followed its plans, and enough to
    drown every finer term of the likelihood. Dynamic similarity asks the NAO
    to stand as low, in its own leg lengths, as the task's body did: the
    sagittal chain is bent (hip and ankle at minus half the knee, which keeps the
    torso upright and the foot flat) until the CoM height, from the URDF, is the
    contract's mean. The actions are offsets around this posture.
    """
    import torch

    saved = torch.load(contract, map_location="cpu", weights_only=False)
    target = float(saved["generator"]["skill_norm.mean"][0])

    def bent(knee: float) -> dict[str, float]:
        posture = dict(nk.NOMINAL_STAND_JOINT_POS)
        for side in ("L", "R"):
            posture[f"{side}HipPitch"] = -knee / 2
            posture[f"{side}KneePitch"] = knee
            posture[f"{side}AnklePitch"] = -knee / 2
        return posture

    def height(knee: float) -> float:
        return nk.com_height_above_soles(bent(knee)) / NAO.leg_length

    low, high = 0.0, 2.0  # the knee's range starts below 0 and ends at 2.11 rad
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if height(middle) > target else (low, middle)
    return bent((low + high) / 2)


def sole_points() -> list[list[float]]:
    """Each sole point in its foot link's frame, from the URDF (the sole frames merge away),
    lowered to the foot's resting contact when :data:`SOLE` is ``contact``."""
    return nk.sole_points_in_foot(nk.SOLE_REST if SOLE == "contact" else 0.0)


def sole_corners() -> list[list[list[float]]]:
    """Each foot's sole corners in its link frame: the support polygon about its sole point.

    The polygon is stated for the right foot, wider on its outer edge; the left mirrors it.
    """
    corners = []
    for side, sole in zip(("left", "right"), sole_points(), strict=True):
        low, high = nk.SUPPORT_POLYGON_Y_SINGLE
        lateral = (-high, -low) if side == "left" else (low, high)
        corners.append(
            [[sole[0] + x, sole[1] + y, sole[2]] for x in nk.SUPPORT_POLYGON_X for y in lateral]
        )
    return corners


@configclass
class NaoTrackPolicyCfg(ObsGroup):
    """What a NAO could sense: IMU, joint encoders, last action -- and the plan."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": ACTUATED},
        noise=Unoise(n_min=-0.01, n_max=0.01),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel, params={"asset_cfg": ACTUATED}, noise=Unoise(n_min=-1.5, n_max=1.5)
    )
    actions = ObsTerm(func=mdp.last_action)
    contract = ObsTerm(func=contract_view, params={"command_name": COMMAND})
    contract_path = ObsTerm(func=contract_path, params={"command_name": COMMAND})

    def __post_init__(self) -> None:
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class NaoTrackCriticCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ACTUATED})
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ACTUATED})
    actions = ObsTerm(func=mdp.last_action)
    contract = ObsTerm(func=contract_view, params={"command_name": COMMAND})
    privileged = ObsTerm(func=contract_privileged, params={"command_name": COMMAND})
    contract_path = ObsTerm(func=contract_path, params={"command_name": COMMAND})

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class NaoTrackObservationsCfg:
    policy: NaoTrackPolicyCfg = NaoTrackPolicyCfg()
    critic: NaoTrackCriticCfg = NaoTrackCriticCfg()


@configclass
class NaoTrackRewards(RewardsCfg):
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    joint_deviation_free = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": FREE_JOINTS}
    )
    # One likelihood, its error's scale marginalised over octaves (1 to 128 tolerances);
    # it replaced three kernels two decades apart, between which it was flat.
    contract = RewTerm(
        func=contract_likelihood,
        weight=1.0,
        params={"command_name": COMMAND, "kernels": OCTAVES, "weights": OCTAVE_WEIGHTS},
    )
    joint_deviation_hip_yaw = (
        RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-HIP_YAW_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["LHipYawPitch", "RHipYawPitch"])},
        )
        if HIP_YAW_WEIGHT > 0.0
        else None
    )
    joint_deviation_hip_roll = (
        RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-HIP_ROLL_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["LHipRoll", "RHipRoll"])},
        )
        if HIP_ROLL_WEIGHT > 0.0
        else None
    )
    contact_schedule = (
        RewTerm(func=contact_schedule, weight=CONTACT_REWARD, params={"command_name": COMMAND})
        if CONTACT_REWARD
        else None
    )


@configclass
class NaoTrackEnvCfg(LocomotionVelocityRoughEnvCfg):
    """The NAO rewarded for reaching the plans of the walk's contract."""

    rewards: NaoTrackRewards = NaoTrackRewards()

    def __post_init__(self) -> None:
        super().__post_init__()

        # Scene: the NAO on flat ground, crouched as low as the task's body walked.
        self.scene.robot = get_nao_stand_cfg(prim_path="{ENV_REGEX_NS}/Robot")
        if LEG_GAIN != 1.0:
            legs = self.scene.robot.actuators["legs"]
            stiffness, damping = nk.scaled_drive_gains(legs.stiffness, legs.damping, LEG_GAIN)
            self.scene.robot.actuators = {
                **self.scene.robot.actuators,
                "legs": legs.replace(stiffness=stiffness, damping=damping),
            }
        if UPRIGHT_HEIGHT:
            import torch

            posture = dict(NAO_STAND_JOINT_POS)
            saved = torch.load(POSTURE_CONTRACT, map_location="cpu", weights_only=False)
            target = float(saved["generator"]["skill_norm.mean"][0])
            nao_com_z_offset = max(0.0, nk.com_height_above_soles(posture) / NAO.leg_length - target)
        else:
            posture = contract_posture(POSTURE_CONTRACT)
            nao_com_z_offset = 0.0
        self.scene.robot.init_state.joint_pos = {**NAO_STAND_JOINT_POS, **posture}
        self.scene.robot.init_state.pos = (0.0, 0.0, nk.sole_height_below_base(posture) + 0.005)
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.physics_material.static_friction = 0.8
        self.scene.terrain.physics_material.dynamic_friction = 0.6
        self.scene.height_scanner = None
        self.scene.contact_forces.track_air_time = False
        self.curriculum.terrain_levels = None

        # Actions: offsets around the crouch on the actuated joints.
        self.actions.joint_pos = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=list(nk.ACTUATED_JOINTS),
            scale=0.25,
            use_default_offset=True,
            preserve_order=True,
        )

        # Command: the walk's contract, in the NAO's units.
        speed = TEACHER_DIMENSIONLESS_SPEED * NAO.units.velocity
        self.commands.base_velocity = ReferenceCommandCfg(
            asset_name="robot",
            # Starts and stops, as the G1's tracker trains on: the same distribution of
            # plans on both bodies.
            resampling_time_range=(4.0, 8.0),
            rel_standing_envs=0.2,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=False,
            ranges=ReferenceCommandCfg.Ranges(
                lin_vel_x=(0.0, speed),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=(0.0, 0.0),
            ),
            contract=CONTRACT,
            base_body=BASE_BODY,
            foot_bodies=FOOT_BODIES,
            sole_points=sole_points(),
            sole_corners=sole_corners(),
            leg_length=NAO.leg_length,
            com_z_offset=nao_com_z_offset,
            flow_solver="midpoint",
            flow_steps=8,
            half_precision=True,
            # The NAO has no demonstrations of its own: most episodes begin inside the
            # task's motion as the contract describes it (seeded history, the
            # demonstration's command and CoM velocity in the NAO's units).
            start_windows=str(START_WINDOWS),
            start_fraction=0.8,
            autonomous=True,
            # No catching up with a body that falls behind: that let it veto the task
            # again. A body that leaves the task falls, and a fall ends the episode.
            resync_error=float("inf"),
            procedural_fraction=PROCEDURAL,
            procedural_calibration=str(CALIBRATION),
            load_space=LOAD_SPACE,
            resample_space=RESAMPLE_SPACE,
            plan_contact=PLAN_CONTACT,
            observe_units=OBSERVE_UNITS,
            procedural_load_shape=LOAD_SHAPE,
            procedural_duty=PROCEDURAL_DUTY,
            procedural_curriculum=CURRICULUM,
            procedural_curriculum_score=CURRICULUM_SCORE,
            procedural_curriculum_log=CURRICULUM_LOG,
            load_precision=str(LOAD_PRECISION),
            # The NAO has no states of its experts: each task seeds its history from
            # its expert's z* windows, as the walk does.
            tasks=task_specs(TASKS, REPO_ROOT, own_states=False) if TASKS else None,
            task_weights=TASK_WEIGHTS,
        )

        self.observations = NaoTrackObservationsCfg()

        # Rewards: nothing that prescribes a motion.
        rewards = self.rewards
        for prescribed in (
            "track_lin_vel_xy_exp",
            "track_ang_vel_z_exp",
            "lin_vel_z_l2",
            "ang_vel_xy_l2",
            "feet_air_time",
            "undesired_contacts",
            "flat_orientation_l2",
            "dof_torques_l2",
            "dof_acc_l2",
        ):
            setattr(rewards, prescribed, None)
        rewards.action_rate_l2.weight = -0.005
        rewards.dof_pos_limits.weight = -1.0
        rewards.dof_pos_limits.params["asset_cfg"] = ACTUATED

        # Terminations: a fall.
        self.terminations.base_contact = None
        self.terminations.base_low = DoneTerm(
            func=mdp.root_height_below_minimum, params={"minimum_height": 0.18}
        )
        self.terminations.tilted = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
        # A body that has left the task ends its episode, as a fall does.
        self.terminations.contract_left = DoneTerm(
            func=contract_left, params={"command_name": COMMAND, "lag": 0.5}
        )

        # Events: the G1 teacher's, on the NAO's base.
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        }


@configclass
class NaoTrackEnvCfg_PLAY(NaoTrackEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        command = self.commands.base_velocity
        command.ranges.lin_vel_x = (command.ranges.lin_vel_x[1],) * 2
        command.resampling_time_range = (10.0, 10.0)
        command.rel_standing_envs = 0.02
        command.start_fraction = 0.0
        command.procedural_fraction = 0.0
        # Captures count falls only.
        self.terminations.contract_left = None

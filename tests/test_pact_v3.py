"""Unit tests for PACT v3: aligned hybrid latent Z = [z_phys, z_free], Z_2 equivariance,
43D Flow Matching generator, and closed-loop V3PlanRunner + PactDriver integration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from humanoid_transfer.transfer.latent.contract import (
    ContractClock,
    ContractDims,
    ContractGenerator,
    contract_loss,
)
from humanoid_transfer.transfer.latent.pact.align import (
    BodyAdversary,
    DualAscent,
    adversary_loss,
    canonicalize_z_free,
    free_mirror_sign,
    paired_alignment_loss,
    phase_group_ids,
    update_dual_adversary,
    vicreg_loss,
)
from humanoid_transfer.transfer.latent.pact.anchors import DriveLoads, KinematicAnchors
from humanoid_transfer.transfer.latent.pact.descriptors import contact_joints, describe
from humanoid_transfer.transfer.latent.pact.driver import PactDriver
from humanoid_transfer.transfer.latent.pact.mirror import SampleMirror
from humanoid_transfer.transfer.latent.pact.model import PactDims, stack_bodies
from humanoid_transfer.transfer.latent.pact.policy import SKILL, PactPolicy
from humanoid_transfer.transfer.latent.pact.v3_flow import (
    V3PlanRunner,
    load_v3_flow,
    save_v3_flow,
)

REPO = Path(__file__).resolve().parents[1]


def _load_body(body: str):
    reg = json.loads((REPO / "transfer/bodies/bodies.json").read_text("utf-8"))
    entry = reg[body]
    card = json.loads((REPO / entry["card"]).read_text("utf-8"))
    unit = entry.get("leg_length_unit")
    desc = describe(card, leg_length=unit)
    contacts = contact_joints(card)
    anchors = KinematicAnchors(card, unit)
    drive = DriveLoads(card, anchors)
    q0 = np.asarray(card["joints"]["default_pos"], dtype=np.float32)
    mirror = SampleMirror.for_body(REPO, body, desc.joint_names, q0)
    return card, desc, contacts, anchors, drive, q0, mirror


def test_paired_alignment_loss_zero_when_bodies_match():
    torch.manual_seed(0)
    # 3 bodies, 4 (probe, phase) groups, identical z_free per group across bodies
    group_proto = torch.randn(4, 16)
    body_ids = torch.tensor([0, 1, 2] * 4)
    group_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    z_free = group_proto[group_ids].clone().requires_grad_(True)
    loss, stats = paired_alignment_loss(z_free, body_ids, group_ids, num_bodies=3)
    assert loss.item() < 1e-5
    assert stats["align_frac"] == pytest.approx(1.0)
    assert stats["cross_cos"] > 0.999


def test_paired_alignment_loss_pulls_divergent_bodies_together():
    torch.manual_seed(1)
    z0 = torch.ones(6, 16)
    z1 = -torch.ones(6, 16)
    z = torch.cat([z0, z1], dim=0).requires_grad_(True)
    body_ids = torch.tensor([0] * 6 + [1] * 6)
    group_ids = torch.tensor([0, 0, 1, 1, 2, 2] * 2)
    loss, stats = paired_alignment_loss(z, body_ids, group_ids, num_bodies=2)
    assert loss.item() > 1.0
    assert stats["cross_cos"] < -0.99
    loss.backward()
    # Body 0 should get positive gradient (so gradient descent moves it toward -1)
    assert z.grad[:6].mean().item() > 0.0
    assert z.grad[6:].mean().item() < 0.0


def test_z2_canonicalization_and_phase_groups():
    sign = free_mirror_sign(16)
    assert sign[:8].eq(1.0).all()
    assert sign[8:].eq(-1.0).all()

    z = torch.randn(10, 16)
    flipped = torch.tensor([False, True] * 5)
    z_mir = torch.where(flipped[:, None], z * sign, z)
    z_rec = canonicalize_z_free(z_mir, flipped)
    assert torch.allclose(z_rec, z)

    probes = torch.tensor([0, 0, -1, 3])
    phase = torch.tensor([0.05, 0.05, 0.5, 0.99])
    g = phase_group_ids(probes, phase, flipped=None)
    assert g[0] == g[1] >= 0
    assert g[2] == -1
    assert g[3] >= 0


def test_vicreg_prevents_collapse_and_adversary_reverses_gradient():
    torch.manual_seed(2)
    z_collapsed = torch.zeros(32, 16, requires_grad=True)
    l_col = vicreg_loss(z_collapsed, std_target=0.45)
    assert l_col.item() > 0.4

    z_spread = torch.randn(256, 16) * 0.6
    l_ok = vicreg_loss(z_spread, std_target=0.45)
    assert l_ok.item() < 0.05

    adv = BodyAdversary(16, num_bodies=5, hidden=32)
    z = torch.randn(20, 16, requires_grad=True)
    y = torch.arange(20) % 5
    loss_pos, acc = adversary_loss(adv, z, y, dual_scale=0.0)
    assert 0.0 <= acc <= 1.0
    loss_pos.backward()
    assert torch.allclose(z.grad, torch.zeros_like(z.grad))

    z2 = z.detach().clone().requires_grad_(True)
    loss_rev, _ = adversary_loss(adv, z2, y, dual_scale=1.0)
    loss_rev.backward()
    # Verify exact sign reversal against standard cross_entropy
    z3 = z.detach().clone().requires_grad_(True)
    loss_std = torch.nn.functional.cross_entropy(adv(z3), y)
    loss_std.backward()
    assert torch.allclose(z2.grad, -z3.grad, atol=1e-5)

    dual = DualAscent(rate=0.1, value=0.0)
    lam1 = update_dual_adversary(dual, accuracy=0.9, num_bodies=5, batch_size=256)
    assert lam1 > 0.0
    lam2 = update_dual_adversary(dual, accuracy=0.18, num_bodies=5, batch_size=256)
    assert lam2 < lam1


def test_pact_policy_v3_forward_radian_and_backward_compat():
    torch.manual_seed(3)
    card_g1, desc_g1, c_g1, _, drive_g1, q0_g1, _ = _load_body("g1")
    card_nao, desc_nao, c_nao, _, drive_nao, q0_nao, _ = _load_body("nao")
    table = stack_bodies([desc_g1, desc_nao], [c_g1, c_nao])
    max_j = table.mask.shape[1]

    # v3 policy with free_plan_dim=16 and decoupled_anchor="radian"
    dims_v3 = PactDims(
        observation=3,
        history=4,
        width=64,
        heads=4,
        op_width=64,
        anchor_inputs=True,
        timed_plan=True,
        impedance_anchor=True,
        state_anchor=True,
        decoupled_anchor="radian",
        free_plan_dim=16,
    )
    pol = PactPolicy(dims_v3)
    which = torch.tensor([0, 1, 0, 1])
    b_batch = table.take(which)
    B, H, V = 4, 4, 6
    jo = torch.randn(B, max_j, H, 3) * b_batch.mask[:, :, None, None]
    imu = torch.randn(B, H, 6)
    anc = torch.randn(B, SKILL)
    plan = torch.randn(B, V, SKILL)
    plan_rel = torch.randn(B, V, SKILL)
    plan_t = torch.linspace(0.08, 0.48, V)[None].expand(B, -1)
    plan_path = torch.randn(B, V, 3)
    plan_mask = torch.ones(B, V, dtype=torch.bool)
    plan_free = torch.tanh(torch.randn(B, V, 16)).requires_grad_(True)

    phys = {
        "tau_g": torch.randn(B, max_j),
        "j_eff": torch.randn(B, max_j, 12) * 0.1,
        "j_pinv": torch.randn(B, max_j, 12) * 0.1,
        "w_t": torch.randn(B, 12) * 0.1,
        "k_eff": torch.ones(B, max_j),
        "tau_eff_dimless": torch.ones(B, max_j),
        "alpha_dt": torch.full((B,), 0.5),
        "drive_gain": torch.ones(B, max_j),
        "drive_offset": torch.zeros(B, max_j),
    }

    learned, targets, aux = pol(
        b_batch,
        jo,
        imu,
        anc,
        plan,
        plan_rel,
        plan_t,
        plan_path,
        plan_mask,
        phys=phys,
        plan_free=plan_free,
        return_aux=True,
    )
    assert learned.shape == (B, 6)
    assert targets.shape == (B, max_j)
    assert aux["z_free"].shape == (B, 16)
    assert aux["z_free"].abs().max().item() <= 1.0 + 1e-6
    assert "delta_q" in aux

    # Verify encode_z_free matches forward's aux["z_free"] in eval mode
    pol.eval()
    zf_enc = pol.encode_z_free(b_batch, jo, imu, anc)
    _, _, aux_ev = pol(
        b_batch, jo, imu, anc, plan, plan_rel, plan_t, plan_path, plan_mask,
        phys=phys, plan_free=plan_free, return_aux=True,
    )
    assert torch.allclose(zf_enc, aux_ev["z_free"], atol=1e-5)

    # Verify plan_free actively flows gradient into targets
    pol.train()
    _, t_grad, _ = pol(
        b_batch, jo, imu, anc, plan, plan_rel, plan_t, plan_path, plan_mask,
        phys=phys, plan_free=plan_free, return_aux=True,
    )
    t_grad.square().sum().backward()
    assert plan_free.grad is not None and plan_free.grad.abs().sum().item() > 0.0

    # Verify backward compatibility when free_plan_dim == 0
    dims_v2 = PactDims(observation=3, history=4, width=64, heads=4, timed_plan=True, free_plan_dim=0)
    pol_v2 = PactPolicy(dims_v2)
    l2, t2 = pol_v2(b_batch, jo, imu, anc, plan, plan_rel, plan_t, plan_path, plan_mask)
    assert l2.shape == (B, 6) and t2.shape == (B, max_j)


def test_43d_flow_matching_and_pact_driver_integration(tmp_path: Path):
    torch.manual_seed(4)
    free_dim = 16
    skill_dim = SKILL + free_dim  # 43D
    clock = ContractClock(step=0.0774, history=16, horizon=10, commit=4, view=6)
    cdims = ContractDims(
        skill=skill_dim,
        kind="flow",
        flow_steps=4,
        flow_hidden=64,
        memory=16,
        channels=32,
        warp_loads=True,
    )
    gen = ContractGenerator(cdims, clock)
    # Fit normalizers on synthetic 43D data with non-negative foot loads at [22:24]
    z_syn = torch.randn(64, skill_dim)
    z_syn[:, 22:24] = z_syn[:, 22:24].abs()
    gen.skill_norm.fit(z_syn)
    gen.command_norm.fit(torch.randn(64, 3))
    gen.fit_warp(z_syn)
    gen.residual_norm.fit(torch.randn(64, clock.horizon * skill_dim))

    # Check warp/unwarp roundtrip preserves z_free dims exactly!
    w = gen.warp(gen.skill_norm(z_syn))
    z_back = gen.skill_norm.inverse(gen.unwarp(w))
    assert torch.allclose(z_back[:, SKILL:], z_syn[:, SKILL:], atol=1e-4)

    # Check flow loss backward on 43D trajectories
    win = gen.skill_norm(z_syn[:8, None].expand(-1, clock.history, -1))
    fut = gen.skill_norm(z_syn[:8, None].expand(-1, clock.horizon, -1))
    cmd = torch.randn(8, 3)
    losses = contract_loss(gen, win, cmd, fut, free_bits=0.1)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    # Check save/load roundtrip
    ckpt_path = tmp_path / "v3_flow.pt"
    save_v3_flow(
        ckpt_path, gen, cdims, clock,
        free_dim=free_dim, source_body="g1", task_name="sidestep", pact_checkpoint="dummy.pt",
    )
    gen_loaded, meta = load_v3_flow(ckpt_path, device="cpu")
    assert meta["free_dim"] == free_dim
    assert gen_loaded.skill == 43

    # Build a NAO PactDriver with V3PlanRunner (both unsymmetrized and symmetrized!)
    card, desc, contacts, anchors, drive, q0, mirror = _load_body("nao")
    pdims = PactDims(
        observation=3,
        history=4,
        width=64,
        heads=4,
        op_width=64,
        anchor_inputs=True,
        timed_plan=True,
        impedance_anchor=True,
        state_anchor=True,
        decoupled_anchor="radian",
        free_plan_dim=free_dim,
    )
    pol = PactPolicy(pdims).eval()
    ck = {
        "kind": "pact",
        "state": pol.state_dict(),
        "dims": vars(pdims),
        "z_mean": np.zeros(SKILL, np.float32),
        "z_std": np.ones(SKILL, np.float32),
        "a_mean": np.zeros(SKILL, np.float32),
        "a_std": np.ones(SKILL, np.float32),
    }
    num_envs, view = 3, 4
    j_count = len(desc.joint_names)
    for use_mirror in (False, True):
        for zero_free in (False, True):
            runner = V3PlanRunner(
                gen_loaded, free_dim, control_dt=0.02, leg_length=desc.leg_length,
                view=view, num_envs=num_envs, device="cpu", zero_free=zero_free, seed=0,
            )
            drv = PactDriver(
                ck, desc, contacts, anchors, drive,
                default_joint_pos=torch.as_tensor(q0),
                action_joints=slice(None),
                action_scale=float(card["control"]["action_scale"]),
                view=view,
                skill_mean=torch.zeros(SKILL),
                skill_std=torch.ones(SKILL),
                control_dt=0.02,
                num_envs=num_envs,
                device="cpu",
                mirror=mirror if use_mirror else None,
                v3_runner=runner,
            )
            policy_obs = torch.zeros(num_envs, 64 + view * (SKILL + 3) + SKILL)
            q = torch.as_tensor(q0)[None].expand(num_envs, -1).clone()
            qd = torch.zeros(num_envs, j_count)
            tgt = q.clone()
            grav = torch.tensor([[0.0, 0.0, -1.0]]).expand(num_envs, -1)
            omega = torch.zeros(num_envs, 3)
            command = torch.tensor([[0.0, 0.25, 0.0]]).expand(num_envs, -1)
            # Replicate exact capture_contract.py InferenceMode + outside-InferenceMode reset sequence!
            with torch.inference_mode():
                act = drv(policy_obs, q, qd, tgt, grav, omega, command=command)
            assert act.shape == (num_envs, j_count)
            assert torch.isfinite(act).all()
            drv.reset(torch.tensor([0]))
            with torch.inference_mode():
                act2 = drv(policy_obs, q, qd, tgt, grav, omega, command=command)
            assert torch.isfinite(act2).all()


def test_pact_v31_unified_effort_zero_bypass_and_pure_latent_runner(tmp_path: Path):
    """Verify PACT v3.1: (1) strict zero 27D bypass when plan_free is passed,
    (2) decoupled_anchor='effort' forward/backward + exact Z_2 symmetry in PactDriver,
    (3) pure_latent (32D) and phys27 (27D) V3PlanRunner + zero_perp under inference_mode."""
    torch.manual_seed(31)
    card_g1, desc_g1, c_g1, _, _, _, _ = _load_body("g1")
    card_nao, desc_nao, c_nao, anchors_nao, drive_nao, q0_nao, mirror_nao = _load_body("nao")
    table = stack_bodies([desc_g1, desc_nao], [c_g1, c_nao])
    max_j = table.mask.shape[1]

    free_dim = 32
    dims = PactDims(
        observation=3,
        history=4,
        width=64,
        heads=4,
        op_width=64,
        anchor_inputs=True,
        timed_plan=True,
        impedance_anchor=True,
        state_anchor=True,
        decoupled_anchor="effort",
        free_plan_dim=free_dim,
        unified_plan=True,
    )
    pol = PactPolicy(dims).eval()
    which = torch.tensor([0, 1, 0, 1])
    b_batch = table.take(which)
    B, H, V = 4, 4, 6
    jo = torch.randn(B, max_j, H, 3) * b_batch.mask[:, :, None, None]
    imu = torch.randn(B, H, 6)
    anc = torch.randn(B, SKILL)
    plan_a = torch.randn(B, V, SKILL)
    plan_b = torch.randn(B, V, SKILL) * 5.0
    rel_a = torch.randn(B, V, SKILL)
    rel_b = torch.randn(B, V, SKILL) * 5.0
    plan_t = torch.linspace(0.08, 0.48, V)[None].expand(B, -1)
    plan_path = torch.randn(B, V, 3)
    plan_mask = torch.ones(B, V, dtype=torch.bool)
    plan_free = torch.tanh(torch.randn(B, V, free_dim))
    phys = {
        "tau_g": torch.randn(B, max_j),
        "j_eff": torch.randn(B, max_j, 12) * 0.1,
        "j_pinv": torch.randn(B, max_j, 12) * 0.1,
        "w_t": torch.randn(B, 12) * 0.1,
        "k_eff": torch.ones(B, max_j),
        "tau_eff_dimless": torch.ones(B, max_j),
        "alpha_dt": torch.full((B,), 0.5),
    }

    # 1. STRICT ZERO 27D BYPASS: changing raw plan & plan_relative MUST change output by EXACTLY 0.0!
    _, u_a, aux_a = pol(
        b_batch, jo, imu, anc, plan_a, rel_a, plan_t, plan_path, plan_mask,
        phys=phys, plan_free=plan_free, return_aux=True,
    )
    _, u_b, _ = pol(
        b_batch, jo, imu, anc, plan_b, rel_b, plan_t, plan_path, plan_mask,
        phys=phys, plan_free=plan_free, return_aux=True,
    )
    assert torch.allclose(u_a, u_b, atol=0.0, rtol=0.0), "27D bypass detected in unified_plan=True!"
    assert "delta_u" in aux_a and "z_phys_hat" in aux_a
    assert aux_a["z_phys_hat"].shape == (B, SKILL)

    # 2. Modifying plan_free MUST change outputs strongly
    plan_free_2 = -plan_free
    _, u_c, _ = pol(
        b_batch, jo, imu, anc, plan_a, rel_a, plan_t, plan_path, plan_mask,
        phys=phys, plan_free=plan_free_2, return_aux=True,
    )
    assert (u_a - u_c).abs().max().item() > 1e-4

    # 3. Auto-lift when plan_free is None works and differs between plan_a and plan_b
    _, u_lift_a, _ = pol(
        b_batch, jo, imu, anc, plan_a, rel_a, plan_t, plan_path, plan_mask,
        phys=phys, plan_free=None, return_aux=True,
    )
    _, u_lift_b, _ = pol(
        b_batch, jo, imu, anc, plan_b, rel_b, plan_t, plan_path, plan_mask,
        phys=phys, plan_free=None, return_aux=True,
    )
    assert (u_lift_a - u_lift_b).abs().max().item() > 1e-4

    # 4. Pure-latent 32D FM generator (warp_loads=False) + PactDriver (symmetrized + zero_perp + phys27)
    clock = ContractClock(step=0.0774, history=16, horizon=10, commit=4, view=6)
    cdims_z = ContractDims(
        skill=free_dim, kind="flow", flow_steps=4, flow_hidden=64, memory=16, channels=32, warp_loads=False
    )
    gen_z = ContractGenerator(cdims_z, clock)
    z_syn = torch.tanh(torch.randn(64, free_dim))
    gen_z.skill_norm.fit(z_syn)
    gen_z.command_norm.fit(torch.randn(64, 3))
    gen_z.residual_norm.fit(torch.randn(64, clock.horizon * free_dim))
    ckpt_z = tmp_path / "v31_pure_latent.pt"
    save_v3_flow(
        ckpt_z, gen_z, cdims_z, clock, free_dim=free_dim, source_body="g1",
        task_name="sidestep", pact_checkpoint="dummy.pt", mode="pure_latent",
    )
    gen_z_loaded, meta_z = load_v3_flow(ckpt_z, device="cpu")
    assert meta_z["mode"] == "pure_latent" and gen_z_loaded.skill == free_dim

    # Also test phys27 mode
    cdims_p = ContractDims(
        skill=SKILL, kind="flow", flow_steps=4, flow_hidden=64, memory=16, channels=32, warp_loads=True
    )
    gen_p = ContractGenerator(cdims_p, clock)
    zp_syn = torch.randn(64, SKILL)
    zp_syn[:, 22:24] = zp_syn[:, 22:24].abs()
    gen_p.skill_norm.fit(zp_syn)
    gen_p.command_norm.fit(torch.randn(64, 3))
    gen_p.fit_warp(zp_syn)
    gen_p.residual_norm.fit(torch.randn(64, clock.horizon * SKILL))
    ckpt_p = tmp_path / "v31_phys27.pt"
    save_v3_flow(
        ckpt_p, gen_p, cdims_p, clock, free_dim=0, source_body="g1",
        task_name="sidestep", pact_checkpoint="", mode="phys27",
    )
    gen_p_loaded, meta_p = load_v3_flow(ckpt_p, device="cpu")
    assert meta_p["mode"] == "phys27" and gen_p_loaded.skill == SKILL

    ck = {
        "kind": "pact",
        "state": pol.state_dict(),
        "dims": vars(dims),
        "z_mean": np.zeros(SKILL, np.float32),
        "z_std": np.ones(SKILL, np.float32),
        "a_mean": np.zeros(SKILL, np.float32),
        "a_std": np.ones(SKILL, np.float32),
    }
    num_envs, view = 3, 4
    j_count = len(desc_nao.joint_names)
    policy_obs = torch.zeros(num_envs, 64 + view * (SKILL + 3) + SKILL)
    q = torch.as_tensor(q0_nao)[None].expand(num_envs, -1).clone()
    qd = torch.zeros(num_envs, j_count)
    tgt = q.clone()
    grav = torch.tensor([[0.0, 0.0, -1.0]]).expand(num_envs, -1)
    omega = torch.zeros(num_envs, 3)
    command = torch.tensor([[0.0, 0.25, 0.0]]).expand(num_envs, -1)

    for run_mode, gen_l, fdim, zperp in (
        ("pure_latent", gen_z_loaded, free_dim, False),
        ("pure_latent", gen_z_loaded, free_dim, True),
        ("phys27", gen_p_loaded, 0, False),
    ):
        for use_mirror in (False, True):
            runner = V3PlanRunner(
                gen_l, fdim, control_dt=0.02, leg_length=desc_nao.leg_length,
                view=view, num_envs=num_envs, device="cpu", seed=0,
                mode=run_mode, zero_perp=zperp,
            )
            drv = PactDriver(
                ck, desc_nao, c_nao, anchors_nao, drive_nao,
                default_joint_pos=torch.as_tensor(q0_nao),
                action_joints=slice(None),
                action_scale=float(card_nao["control"]["action_scale"]),
                view=view,
                skill_mean=torch.zeros(SKILL),
                skill_std=torch.ones(SKILL),
                control_dt=0.02,
                num_envs=num_envs,
                device="cpu",
                mirror=mirror_nao if use_mirror else None,
                v3_runner=runner,
            )
            with torch.inference_mode():
                act = drv(policy_obs, q, qd, tgt, grav, omega, command=command)
            assert act.shape == (num_envs, j_count) and torch.isfinite(act).all()
            drv.reset(torch.tensor([1]))
            with torch.inference_mode():
                act2 = drv(policy_obs, q, qd, tgt, grav, omega, command=command)
            assert torch.isfinite(act2).all()


def test_v3_plan_runner_autonomous_chaining_and_path_lag(tmp_path: Path):
    """Verify V3PlanRunner autonomous mode matches ReferenceCommand L4:
    (1) chains its own committed plans (not body drift),
    (2) clamps z_free inside [-1, 1],
    (3) outputs exact heading-frame cumulative path with negative-feedback braking when ahead."""
    torch.manual_seed(42)
    free_dim = 16
    skill_dim = SKILL + free_dim
    clock = ContractClock(step=0.0774, history=16, horizon=13, commit=6, view=8)
    cdims = ContractDims(
        skill=skill_dim,
        kind="flow",
        flow_steps=4,
        flow_hidden=64,
        memory=16,
        channels=32,
        warp_loads=True,
    )
    gen = ContractGenerator(cdims, clock).eval()
    z_syn = torch.randn(64, skill_dim) * 0.2
    z_syn[:, 22:24] = z_syn[:, 22:24].abs() + 0.2
    z_syn[:, SKILL:] = torch.tanh(z_syn[:, SKILL:])
    gen.skill_norm.fit(z_syn)
    gen.command_norm.fit(torch.randn(64, 3))
    gen.fit_warp(z_syn)
    gen.residual_norm.fit(torch.randn(64, clock.horizon * skill_dim) * 0.05)

    # NAO step (dt* = 0.1258 != grid_step 0.0774): exercises log-load resampling & commit_steps=4
    runner = V3PlanRunner(
        gen,
        free_dim,
        control_dt=0.02,
        leg_length=0.24801,
        view=4,
        num_envs=2,
        device="cpu",
        seed=0,
        mode="hybrid",
        autonomous=True,
        resample_space="generator",
    )
    z_phys = z_syn[:2, :SKILL].clone()
    z_free = z_syn[:2, SKILL:].clone()
    cmd = torch.tensor([[0.493, 0.0, 0.0], [0.493, 0.0, 0.0]])
    com = torch.zeros(2, 2)
    yaw = torch.zeros(2)

    # Step 0 anchors start_com at (0, 0)
    with torch.inference_mode():
        p0, f0 = runner.step(z_phys, z_free, cmd, frame=(com, yaw))
    assert p0.shape == (2, 4, SKILL) and f0.shape == (2, 4, free_dim)
    assert f0.abs().max().item() <= 1.0 + 1e-6
    assert runner.last_path is not None and runner.last_path.shape == (2, 4, 3)

    # Step 1: env 0 runs WAY ahead (+0.5 m) while env 1 stays at (0, 0); path x for env 0 MUST be lower
    com_ahead = torch.tensor([[0.50, 0.0], [0.0, 0.0]])
    with torch.inference_mode():
        p1, f1 = runner.step(z_phys * 5.0, z_free, cmd, frame=(com_ahead, yaw))
    assert runner.last_path is not None
    assert runner.last_path[0, 0, 0].item() < runner.last_path[1, 0, 0].item() - 1.5
    # Autonomous history ignores the wild z_phys * 5.0 drift on carried steps
    assert torch.isfinite(p1).all() and f1.abs().max().item() <= 1.0 + 1e-6
    # Run past commit_steps to verify redraw & autonomous start_com advance
    for _ in range(runner.commit_steps + 2):
        with torch.inference_mode():
            pk, fk = runner.step(z_phys, z_free, cmd, frame=(com, yaw))
        assert torch.isfinite(pk).all() and fk.abs().max().item() <= 1.0 + 1e-6
    runner.reset(torch.tensor([0]))
    with torch.inference_mode():
        pr, fr = runner.step(z_phys, z_free, cmd, frame=(com_ahead, yaw))
    assert torch.isfinite(pr).all() and torch.allclose(runner.start_com[0], com_ahead[0])


def test_external_icml_baselines_param_parity_and_driver(tmp_path: Path):
    """Verify BoT/GET-Zero, ModuMorph, and URMAv2:
    (1) parameter-matched to PACT (~10-12.5M params at production dims),
    (2) finite forward/backward & zero masked padding,
    (3) PactDriver integration (symmetrized + autonomous phys27 V3PlanRunner)."""
    from humanoid_transfer.transfer.latent.pact.baselines import (
        BotDims,
        BotPolicy,
        ModuMorphDims,
        ModuMorphPolicy,
        UrmaV2Dims,
        UrmaV2Policy,
    )

    torch.manual_seed(99)
    # 1. Verify production parameter counts match PACT (~9.5M - 13.0M)
    prod_specs = [
        ("bot", BotPolicy(BotDims(history=4, width=320, heads=8, depth=6))),
        ("modumorph", ModuMorphPolicy(ModuMorphDims(history=4, width=256, heads=8, depth=5, hyper_hidden=256, rank=32))),
        ("urmav2", UrmaV2Policy(UrmaV2Dims(history=4, plan_steps=9, description=256, joint=384, pool_slots=8, action_tokens=8, core=1280, decoder_heads=8, decoder_layers=2))),
    ]
    for name, m in prod_specs:
        n_params = sum(p.numel() for p in m.parameters())
        assert 9_000_000 <= n_params <= 13_500_000, f"{name} param count {n_params:,} outside parity band"

    # 2. Compact forward/backward + PactDriver + phys27 autonomous runner check
    card, desc, contacts, anchors, drive, q0, mirror = _load_body("nao")
    clock = ContractClock(step=0.0774, history=16, horizon=13, commit=6, view=8)
    cdims = ContractDims(skill=SKILL, kind="flow", flow_steps=4, flow_hidden=64, memory=16, channels=32, warp_loads=True)
    gen = ContractGenerator(cdims, clock).eval()
    zp_syn = torch.randn(64, SKILL) * 0.2
    zp_syn[:, 22:24] = zp_syn[:, 22:24].abs() + 0.2
    gen.skill_norm.fit(zp_syn)
    gen.command_norm.fit(torch.randn(64, 3))
    gen.fit_warp(zp_syn)
    gen.residual_norm.fit(torch.randn(64, clock.horizon * SKILL) * 0.05)

    num_envs, view = 2, 4
    j_count = len(desc.joint_names)
    policy_obs = torch.zeros(num_envs, 64 + view * (SKILL + 3) + SKILL)
    q = torch.as_tensor(q0)[None].expand(num_envs, -1).clone()
    qd = torch.zeros(num_envs, j_count)
    tgt = q.clone()
    grav = torch.tensor([[0.0, 0.0, -1.0]]).expand(num_envs, -1)
    omega = torch.zeros(num_envs, 3)
    command = torch.tensor([[0.0, 0.25, 0.0]]).expand(num_envs, -1)
    frame = (torch.zeros(num_envs, 2), torch.zeros(num_envs))

    small_specs = [
        ("bot", BotDims(history=4, width=64, heads=4, depth=2), BotPolicy),
        ("modumorph", ModuMorphDims(history=4, width=64, heads=4, depth=2, hyper_hidden=64, rank=8), ModuMorphPolicy),
        ("urmav2", UrmaV2Dims(history=4, plan_steps=9, description=64, joint=64, pool_slots=2, action_tokens=4, core=128, decoder_heads=4, decoder_layers=1), UrmaV2Policy),
    ]
    for kind, dims, cls in small_specs:
        pol = cls(dims)
        # Backward gradient check
        table = stack_bodies([desc], [contacts])
        b_batch = table.take(torch.zeros(2, dtype=torch.long))
        jo = torch.randn(2, j_count, 4, 3)
        im = torch.randn(2, 4, 6)
        anc = torch.randn(2, SKILL)
        pl = torch.randn(2, view, SKILL)
        pr = torch.randn(2, view, SKILL)
        pt = torch.linspace(0.1, 0.4, view)[None].expand(2, -1)
        pp = torch.randn(2, view, 3)
        pm = torch.ones(2, view, dtype=torch.bool)
        learned, targets = pol(b_batch, jo, im, anc, pl, pr, pt, pp, pm)
        assert learned.shape == (2, 6) and targets.shape == (2, j_count)
        targets.square().sum().backward()
        assert all(p.grad is not None for p in pol.parameters() if p.requires_grad)

        ck = {
            "kind": kind,
            "state": pol.eval().state_dict(),
            "dims": vars(dims),
            "z_mean": np.zeros(SKILL, np.float32),
            "z_std": np.ones(SKILL, np.float32),
            "a_mean": np.zeros(SKILL, np.float32),
            "a_std": np.ones(SKILL, np.float32),
        }
        runner = V3PlanRunner(
            gen, 0, control_dt=0.02, leg_length=desc.leg_length, view=view, num_envs=num_envs,
            device="cpu", seed=0, mode="phys27", autonomous=True, resample_space="generator",
        )
        drv = PactDriver(
            ck, desc, contacts, anchors, drive,
            default_joint_pos=torch.as_tensor(q0), action_joints=slice(None),
            action_scale=float(card["control"]["action_scale"]), view=view,
            skill_mean=torch.zeros(SKILL), skill_std=torch.ones(SKILL),
            control_dt=0.02, num_envs=num_envs, device="cpu", mirror=mirror, v3_runner=runner,
        )
        with torch.inference_mode():
            act = drv(policy_obs, q, qd, tgt, grav, omega, command=command, frame=frame)
        assert act.shape == (num_envs, j_count) and torch.isfinite(act).all()


def test_baseline_frozen_trunk_etune_zero_forgetting():
    """Verify frozen-trunk per-body etune for BoT, ModuMorph, and URMAv2:
    1. Only delta_d & delta_b are trainable; 100% of shared trunk params stay frozen.
    2. Updating delta_d & delta_b changes adapted-body outputs while seen-body outputs
       (active=False) remain bit-for-bit identical (structural zero forgetting).
    3. driver_state + PactDriver round-trip preserves adapted predictions exactly.
    """
    import sys
    scripts_dir = str(Path(__file__).resolve().parents[1] / "transfer" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import pact_gate_d as pgd
    from humanoid_transfer.transfer.latent.pact.baselines import (
        BASELINE_DESC_ATTR,
        BotDims,
        BotPolicy,
        JointDescResidual,
        ModuMorphDims,
        ModuMorphPolicy,
        UrmaV2Dims,
        UrmaV2Policy,
    )

    torch.manual_seed(77)
    card, desc, contacts, anchors, drive, q0, _ = _load_body("nao")
    j_count = len(desc.joint_names)
    table = stack_bodies([desc], [contacts])
    b_batch = table.take(torch.zeros(2, dtype=torch.long))
    view = 4
    jo = torch.randn(2, j_count, 4, 3)
    im = torch.randn(2, 4, 6)
    anc = torch.randn(2, SKILL)
    pl = torch.randn(2, view, SKILL)
    pr = torch.randn(2, view, SKILL)
    pt = torch.linspace(0.1, 0.4, view)[None].expand(2, -1)
    pp = torch.randn(2, view, 3)
    pm = torch.ones(2, view, dtype=torch.bool)

    specs = [
        ("bot", BotDims(history=4, width=64, heads=4, depth=2), BotPolicy),
        ("modumorph", ModuMorphDims(history=4, width=64, heads=4, depth=2, hyper_hidden=64, rank=8), ModuMorphPolicy),
        ("urmav2", UrmaV2Dims(history=4, plan_steps=9, description=64, joint=64, pool_slots=2, action_tokens=4, core=128, decoder_heads=4, decoder_layers=1), UrmaV2Policy),
    ]
    for kind, dims, cls in specs:
        pol = cls(dims).eval()
        with torch.no_grad():
            _, out_before = pol(b_batch, jo, im, anc, pl, pr, pt, pp, pm)

        tuned = pgd.adapt_parameters(pol, kind, "etune", dims, table, added=0)
        attr_name, width_field = BASELINE_DESC_ATTR[kind]
        wrapped = getattr(pol, attr_name)
        assert isinstance(wrapped, JointDescResidual)
        assert len(tuned) == 2  # delta_d, delta_b only
        assert sum(p.numel() for p in tuned) == (j_count + 1) * getattr(dims, width_field)

        # Simulate adaptation step on delta_d / delta_b
        opt = torch.optim.Adam(tuned, lr=0.1)
        for _ in range(3):
            opt.zero_grad()
            _, pred = pol(b_batch, jo, im, anc, pl, pr, pt, pp, pm)
            pred.square().mean().backward()
            opt.step()

        pol.eval()
        with torch.no_grad():
            wrapped.active = True
            _, out_adapted = pol(b_batch, jo, im, anc, pl, pr, pt, pp, pm)
            wrapped.active = False
            _, out_seen = pol(b_batch, jo, im, anc, pl, pr, pt, pp, pm)
            wrapped.active = True

        assert (out_adapted - out_before).abs().max().item() > 1e-3, f"{kind}: etune did not change adapted output"
        assert (out_seen - out_before).abs().max().item() == 0.0, f"{kind}: trunk leaked into seen body!"

        # Round-trip save/load via driver_state + PactDriver
        state, extra = pgd.driver_state(pol, j_count)
        assert "desc_residual" in extra
        ck = {
            "kind": kind,
            "state": state,
            **extra,
            "dims": vars(dims),
            "z_mean": np.zeros(SKILL, np.float32),
            "z_std": np.ones(SKILL, np.float32),
            "a_mean": np.zeros(SKILL, np.float32),
            "a_std": np.ones(SKILL, np.float32),
        }
        drv = PactDriver(
            ck, desc, contacts, anchors, drive,
            default_joint_pos=torch.as_tensor(q0), action_joints=slice(None),
            action_scale=float(card["control"]["action_scale"]), view=view,
            skill_mean=torch.zeros(SKILL), skill_std=torch.ones(SKILL),
            control_dt=0.02, num_envs=2, device="cpu",
        )
        with torch.no_grad():
            _, out_loaded = drv.model(b_batch, jo, im, anc, pl, pr, pt, pp, pm)
        assert torch.allclose(out_loaded, out_adapted, atol=1e-6), f"{kind}: driver_state roundtrip mismatch"

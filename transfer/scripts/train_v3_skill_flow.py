"""Train a PACT v3 hybrid 43D Flow Matching generator on a single-embodiment expert.

Takes a frozen, cross-embodiment aligned PACT v3 checkpoint (``free_plan_dim > 0``) and
one or more single-robot expert captures (e.g. G1 ``base_sidestep_dart.npz``,
``base_backward_dart.npz``, ``flat_dart.npz``, ``base_jog_dart.npz``), encodes each
trajectory into ``Z = [z_phys (27D), z_free (D_free)]`` with exact sagittal mirror
augmentation, and fits a :class:`ContractGenerator` (Flow Matching with log-warped foot
loads) in ``Z`` space.

At closed-loop deployment, ANY embodiment (G1, NAO, H1, Cassie, Digit) rolls this single
generator forward in its own body-time units via :class:`V3PlanRunner`.

Usage::

    python transfer/scripts/train_v3_skill_flow.py \
        --name sidestep --pact-model logs/pact_v3/models/v3_aligned_s0.pt \
        --data g1/rollouts/base_sidestep_dart.npz \
        --out logs/pact_v3/generators/v3_sidestep.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "source" / "humanoid_transfer"))

from humanoid_transfer.common.similarity import TIME, UnitSystem  # noqa: E402
from humanoid_transfer.transfer.latent.contract import (  # noqa: E402
    ContractClock,
    ContractDims,
    contract_loss,
)
from humanoid_transfer.transfer.latent.dataset import (  # noqa: E402
    dimensionless_command,
    falling_steps,
)
from humanoid_transfer.transfer.latent.pact.policy import SKILL  # noqa: E402
from humanoid_transfer.transfer.latent.pact.v3_flow import (  # noqa: E402
    encode_expert_capture,
    save_v3_flow,
)
from humanoid_transfer.transfer.latent.sequences import Streams, _column_bounds  # noqa: E402
from humanoid_transfer.transfer.latent.train_contract import (  # noqa: E402
    ContractConfig,
    contract_steps,
    futures,
    new_generator,
    train_generator,
    windows,
)


def build_streams(encoded_list: list[dict[str, np.ndarray]]) -> tuple[Streams, float, int]:
    """Assemble encoded ``(S, N, 27 + D_free)`` captures into a flat :class:`Streams`."""
    parts: dict[str, list[np.ndarray]] = {k: [] for k in Streams.__dataclass_fields__}
    offset = 0
    dt_star = 0.0
    first_envs = 0
    for cap_i, enc in enumerate(encoded_list):
        z_full = enc["skill_state"]  # (S, N, D)
        done = enc["done"]
        terminated = enc["terminated"]
        steps, envs = done.shape
        if cap_i == 0:
            first_envs = envs
            units = UnitSystem(float(enc["leg_length"]), 1.0)
            dt_star = float(units.to_dimensionless(float(enc["control_dt"]), TIME))
        else:
            units = UnitSystem(float(enc["leg_length"]), 1.0)

        def cols(arr: np.ndarray) -> np.ndarray:
            return np.swapaxes(arr, 0, 1).reshape(-1, *arr.shape[2:])

        parts["obs"].append(np.zeros((steps * envs, 1), dtype=np.float32))
        parts["action"].append(np.zeros((steps * envs, 1), dtype=np.float32))
        parts["skill"].append(cols(z_full))
        parts["command"].append(cols(dimensionless_command(enc["command"], units)))
        parts["falling"].append(cols(falling_steps(terminated)))
        parts["capture"].append(np.full(steps * envs, cap_i, dtype=np.int64))
        parts["env"].append(np.repeat(np.arange(envs, dtype=np.int64), steps))
        parts["target"].append(np.ones(steps * envs, dtype=bool))
        for e in range(envs):
            st, en = _column_bounds(done[:, e])
            parts["start"].append(st + offset)
            parts["end"].append(en + offset)
            offset += steps

    def stack(key: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.concatenate(parts[key]), dtype=dtype)

    streams = Streams(
        obs=stack("obs", torch.float32),
        skill=stack("skill", torch.float32),
        command=stack("command", torch.float32),
        action=stack("action", torch.float32),
        falling=stack("falling", torch.bool),
        start=stack("start", torch.long),
        end=stack("end", torch.long),
        capture=stack("capture", torch.long),
        env=stack("env", torch.long),
        target=stack("target", torch.bool),
    )
    return streams, dt_star, first_envs


@torch.no_grad()
def evaluate_v3_flow(
    generator,
    streams: Streams,
    val_steps: torch.Tensor,
    sigma: torch.Tensor,
    free_bits: float,
    seed: int = 0,
    n_eval: int = 2048,
    mode: str = "hybrid",
) -> dict[str, float]:
    """Measure held-out Flow Matching velocity loss and rollout MSE."""
    generator.eval()
    if len(val_steps) == 0:
        return {"val_loss": 0.0, "mse_phys": 0.0, "mse_free": 0.0, "cos_free": 0.0}
    rng = torch.Generator(device=val_steps.device).manual_seed(seed)
    idx = val_steps[torch.randperm(len(val_steps), generator=rng, device=val_steps.device)[: min(n_eval, len(val_steps))]]
    win = windows(generator, streams, idx, sigma)
    fut = futures(generator, streams, idx)
    cmd = streams.command[idx]
    losses = contract_loss(generator, win, cmd, fut, free_bits)

    sub = min(512, len(idx))
    noise = torch.randn(sub, generator.noise_size, generator=rng, device=val_steps.device)
    pred_norm = generator.sample(win[:sub], cmd[:sub], noise)
    pred_raw = generator.skill_norm.inverse(pred_norm)
    true_raw = generator.skill_norm.inverse(fut[:sub])
    if mode == "pure_latent":
        mse_phys = 0.0
        mse_free = float((pred_raw - true_raw).square().mean().item())
        cos_free = float(
            torch.nn.functional.cosine_similarity(
                pred_raw.reshape(-1, pred_raw.shape[-1]),
                true_raw.reshape(-1, true_raw.shape[-1]),
                dim=-1,
                eps=1e-6,
            )
            .mean()
            .item()
        )
    elif mode == "phys27":
        mse_phys = float((pred_raw - true_raw).square().mean().item())
        mse_free = 0.0
        cos_free = 0.0
    else:
        mse_phys = float((pred_raw[..., :SKILL] - true_raw[..., :SKILL]).square().mean().item())
        mse_free = float((pred_raw[..., SKILL:] - true_raw[..., SKILL:]).square().mean().item())
        cos_free = float(
            torch.nn.functional.cosine_similarity(
                pred_raw[..., SKILL:].reshape(-1, pred_raw.shape[-1] - SKILL),
                true_raw[..., SKILL:].reshape(-1, true_raw.shape[-1] - SKILL),
                dim=-1,
                eps=1e-6,
            )
            .mean()
            .item()
        )
    return {
        "val_loss": float(losses["total"].item()),
        "mse_phys": mse_phys,
        "mse_free": mse_free,
        "cos_free": cos_free,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help="Skill name (e.g. sidestep, backward, walk, jog).")
    ap.add_argument(
        "--pact-model",
        type=Path,
        default=None,
        help="Frozen PACT v3 checkpoint (.pt); omit with --phys-only for 27D-only FM control.",
    )
    ap.add_argument(
        "--phys-only",
        action="store_true",
        help="Train pure 27D z_phys Flow Matching control (no learned latent).",
    )
    ap.add_argument(
        "--data",
        type=Path,
        action="append",
        required=True,
        help="Single-robot expert rollout capture (.npz); repeatable.",
    )
    ap.add_argument("--body", default="g1", help="Source expert embodiment (default: g1).")
    ap.add_argument("--out", type=Path, required=True, help="Output path for v3 Flow Matching .pt.")
    ap.add_argument("--results", type=Path, default=None, help="Optional JSON metrics path.")
    ap.add_argument("--val-envs", type=int, default=16, help="Held-out envs per half from first capture.")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--flow-steps", type=int, default=32)
    ap.add_argument("--flow-hidden", type=int, default=512)
    ap.add_argument("--memory", type=int, default=64)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--history", type=int, default=26)
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--commit", type=int, default=6)
    ap.add_argument("--view", type=int, default=8)
    ap.add_argument("--phys-noise", type=float, default=0.15, help="History noise (norm units) on z_phys.")
    ap.add_argument("--free-noise", type=float, default=0.10, help="History noise (norm units) on z_free.")
    ap.add_argument("--no-mirror", action="store_true", help="Disable sagittal mirror augmentation.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    include_mirror = not args.no_mirror
    pact_path = None
    if not args.phys_only:
        if args.pact_model is None:
            raise SystemExit("--pact-model is required unless --phys-only is set")
        pact_path = args.pact_model if args.pact_model.is_absolute() else (REPO_ROOT / args.pact_model)
        ck_peek = torch.load(pact_path, map_location="cpu", weights_only=False)
        mode = "pure_latent" if ck_peek.get("dims", {}).get("unified_plan", False) else "hybrid"
    else:
        mode = "phys27"

    encoded = []
    for p in args.data:
        path = p if p.is_absolute() else (REPO_ROOT / p)
        enc = encode_expert_capture(
            path,
            pact_path,
            REPO_ROOT,
            body=args.body,
            device=args.device,
            include_mirror=include_mirror,
            mode=mode,
        )
        encoded.append(enc)
        print(
            f"[encode] {path.name}: mode={mode} Z shape={enc['skill_state'].shape} "
            f"(mirror={include_mirror})",
            flush=True,
        )

    skill_dim = int(encoded[0]["skill_state"].shape[-1])
    free_dim = skill_dim if mode == "pure_latent" else (0 if mode == "phys27" else skill_dim - SKILL)
    streams, dt_star, first_envs = build_streams(encoded)
    streams = streams.to(args.device)

    # Hold out the last val_envs of the original half (and matching mirrored half if mirrored)
    if include_mirror:
        half = first_envs // 2
        ve = min(args.val_envs, max(1, half // 4))
        held_out = (streams.capture == 0) & (
            ((streams.env >= half - ve) & (streams.env < half))
            | (streams.env >= first_envs - ve)
        )
    else:
        ve = min(args.val_envs, max(1, first_envs // 4))
        held_out = (streams.capture == 0) & (streams.env >= first_envs - ve)

    clock = ContractClock(
        step=dt_star,
        history=args.history,
        horizon=args.horizon,
        commit=args.commit,
        view=args.view,
    )
    dims = ContractDims(
        skill=skill_dim,
        kind="flow",
        flow_steps=args.flow_steps,
        flow_hidden=args.flow_hidden,
        warp_loads=(mode != "pure_latent"),
        memory=args.memory,
        channels=args.channels,
    )
    config = ContractConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        dims=dims,
    )
    planned = contract_steps(streams, clock.horizon)
    train_steps = planned[~held_out[planned]]
    val_steps = planned[held_out[planned]]
    print(
        f"[streams] mode={mode} skill_dim={skill_dim} free_dim={free_dim} dt*={dt_star:.4f} "
        f"train={len(train_steps)} val={len(val_steps)}",
        flush=True,
    )

    sigma = torch.empty(skill_dim, device=args.device, dtype=torch.float32)
    if mode == "pure_latent":
        sigma[:] = args.free_noise
    elif mode == "phys27":
        sigma[:] = args.phys_noise
    else:
        sigma[:SKILL] = args.phys_noise
        sigma[SKILL:] = args.free_noise

    generator = new_generator(streams, train_steps, config, clock)
    history = train_generator(streams, train_steps, generator, sigma, config)
    val_metrics = evaluate_v3_flow(
        generator, streams, val_steps, sigma, config.free_bits, args.seed, mode=mode
    )
    elapsed = time.time() - t0

    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    save_v3_flow(
        out_path,
        generator,
        dims,
        clock,
        free_dim=free_dim,
        source_body=args.body,
        task_name=args.name,
        pact_checkpoint=str(args.pact_model or ""),
        sigma=sigma,
        mode=mode,
    )
    summary = {
        "name": args.name,
        "mode": mode,
        "source_body": args.body,
        "pact_model": str(args.pact_model or ""),
        "data": [str(p) for p in args.data],
        "skill_dim": skill_dim,
        "free_dim": free_dim,
        "train_steps": int(len(train_steps)),
        "val_steps": int(len(val_steps)),
        "epochs": args.epochs,
        "train_loss_start": float(history[0]["total"]) if history else 0.0,
        "train_loss_end": float(history[-1]["total"]) if history else 0.0,
        "val": val_metrics,
        "seconds": round(elapsed, 1),
        "output": str(out_path),
    }
    print(
        f"[done] {args.name} ({elapsed:.0f}s) train_loss={summary['train_loss_end']:.4f} "
        f"val_loss={val_metrics['val_loss']:.4f} mse_phys={val_metrics['mse_phys']:.4f} "
        f"mse_free={val_metrics['mse_free']:.4f} cos_free={val_metrics['cos_free']:.3f}",
        flush=True,
    )
    if args.results is not None:
        res_path = args.results if args.results.is_absolute() else (REPO_ROOT / args.results)
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Cross-embodiment alignment and morphology-invariance losses for PACT v3 ``z_free``.

PACT v3 extends the 27D Buckingham-Pi physical contract ``z_phys`` with a compact
learned latent ``z_free`` (e.g. 16D, bounded in ``[-1, 1]`` by ``tanh``) emitted from
the ``free_tokens`` of :class:`~.model.StateEncoder`.  For a Flow Matching generator
trained on a single source expert (e.g. G1) to transfer zero-shot to every other
embodiment (NAO, H1, Cassie, Digit), ``z_free`` must satisfy three properties:

1. **Cross-embodiment semantic alignment (:func:`paired_alignment_loss`):** different
   bodies executing the same dimensionless probe at the same gait phase (and mirror
   polarity) must map to the same ``z_free``.  Computed via a vectorized leave-one-body-out
   cross-body prototype over ``(probe, flip, phase_bin)`` groups.
2. **Non-collapse (:func:`vicreg_loss`):** variance hinge + covariance decorrelation keep
   every dimension active and non-redundant (Bardes et al., 2022).
3. **Zero body leakage (:class:`BodyAdversary` + :func:`adversary_loss`):** a body-ID
   classifier reading ``reverse_gradient(z_free, lambda)`` trained with Lagrangian
   :class:`~...free_latent.DualAscent` (Ganin & Lempitsky, 2015) drives body identity
   out of ``z_free`` (into ``E_b``) whenever body accuracy exceeds chance + 2 SE.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from humanoid_transfer.transfer.latent.free_latent import DualAscent, reverse_gradient

PHASE_BINS = 16
"""Number of discrete gait-phase bins on ``[0, 1)`` used for cross-body pairing."""


class BodyAdversary(nn.Module):
    """Multi-class body-ID probe over ``z_free``: the witness for morphology invariance."""

    def __init__(self, free_dim: int, num_bodies: int, hidden: int = 128) -> None:
        super().__init__()
        self.free_dim = free_dim
        self.num_bodies = num_bodies
        self.net = nn.Sequential(
            nn.Linear(free_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_bodies),
        )

    def forward(self, z_free: torch.Tensor) -> torch.Tensor:
        return self.net(z_free)


def adversary_loss(
    adversary: BodyAdversary,
    z_free: torch.Tensor,
    body_ids: torch.Tensor,
    dual_scale: float,
) -> tuple[torch.Tensor, float]:
    """Cross-entropy through a gradient-reversal layer; returns ``(loss, accuracy)``.

    When ``dual_scale == 0.0``, the adversary still learns to classify bodies from
    ``z_free`` while sending zero reversed gradient into the encoder.
    """
    logits = adversary(reverse_gradient(z_free, float(dual_scale)))
    loss = F.cross_entropy(logits, body_ids)
    with torch.no_grad():
        acc = float((logits.argmax(dim=-1) == body_ids).float().mean().item())
    return loss, acc


def update_dual_adversary(
    dual: DualAscent,
    accuracy: float,
    num_bodies: int,
    batch_size: int,
    max_scale: float = 1.5,
) -> float:
    """Lagrangian update: raise ``dual.value`` only while body accuracy beats chance + 2 SE."""
    chance = 1.0 / max(num_bodies, 2)
    se = math.sqrt(chance * (1.0 - chance) / max(batch_size, 1))
    violation = accuracy - (chance + 2.0 * se)
    dual.step(violation)
    dual.value = min(max(dual.value, 0.0), max_scale)
    return dual.value


def free_mirror_sign(
    free_dim: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sagittal ``Z_2`` parity vector on ``z_free``: first half even (``+1``), second half odd (``-1``)."""
    half = free_dim // 2
    sign = torch.ones(free_dim, device=device, dtype=dtype)
    sign[half:] = -1.0
    return sign


def canonicalize_z_free(z_free: torch.Tensor, flipped: torch.Tensor | None) -> torch.Tensor:
    """Undo sagittal mirror parity on flipped rows so original and reflected states share coordinates."""
    if flipped is None or not flipped.any():
        return z_free
    sign = free_mirror_sign(z_free.shape[-1], device=z_free.device, dtype=z_free.dtype)
    return torch.where(flipped[:, None], z_free * sign, z_free)


def phase_group_ids(
    probe_index: torch.Tensor,
    biped_phase: torch.Tensor,
    flipped: torch.Tensor | None = None,
    phase_bins: int = PHASE_BINS,
) -> torch.Tensor:
    """Encode ``(probe_index, [flipped], phase_bin)`` as an int64 group key (``-1`` if unpaired).

    When ``flipped`` is ``None`` (after :func:`canonicalize_z_free`), original and sagittally
    reflected samples from the same ``(probe_index, phase_bin)`` share one group, doubling
    cross-body pairing density and jointly enforcing ``Z_2`` sagittal equivariance.
    """
    valid = probe_index >= 0
    phase = torch.remainder(biped_phase.float(), 1.0)
    pbin = torch.clamp((phase * phase_bins).long(), 0, phase_bins - 1)
    if flipped is None:
        gid = probe_index.long() * phase_bins + pbin
    else:
        gid = (probe_index.long() * 2 + flipped.long()) * phase_bins + pbin
    return torch.where(valid, gid, torch.full_like(gid, -1))


def paired_alignment_loss(
    z_free: torch.Tensor,
    body_ids: torch.Tensor,
    group_ids: torch.Tensor,
    num_bodies: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Leave-one-body-out cross-embodiment prototype alignment on paired ``(probe, phase)`` states.

    For every group ``g`` present on at least two distinct bodies in the batch, each body
    ``b`` is pulled toward the unweighted mean of the *other* bodies' ``z_free`` in group ``g``
    (detached target), combining MSE and cosine distance.
    """
    zero = z_free.new_zeros(())
    valid = group_ids >= 0
    if int(valid.sum()) < 4:
        return zero, {"align_frac": 0.0, "cross_cos": 0.0}

    zv = z_free[valid]
    bv = body_ids[valid].long()
    gv = group_ids[valid].long()
    uniq, inv = torch.unique(gv, return_inverse=True)
    n_groups = int(uniq.shape[0])
    dim = zv.shape[-1]

    # Accumulate sum and count per (group, body)
    flat_idx = inv * num_bodies + bv
    gb_sum = z_free.new_zeros((n_groups * num_bodies, dim))
    gb_cnt = z_free.new_zeros((n_groups * num_bodies,))
    gb_sum.index_add_(0, flat_idx, zv.detach())
    gb_cnt.index_add_(0, flat_idx, torch.ones_like(bv, dtype=z_free.dtype))

    gb_sum = gb_sum.view(n_groups, num_bodies, dim)
    gb_cnt = gb_cnt.view(n_groups, num_bodies)
    present = gb_cnt > 0  # (G, B)
    gb_mean = gb_sum / gb_cnt.clamp_min(1.0).unsqueeze(-1)  # (G, B, D)

    bodies_in_g = present.sum(dim=1)  # (G,)
    g_sum_means = (gb_mean * present.unsqueeze(-1)).sum(dim=1)  # (G, D)

    # Leave-one-body-out prototype for each sample (inv, bv):
    n_other = bodies_in_g[inv] - 1  # (Nv,)
    has_other = n_other >= 1
    if not has_other.any():
        return zero, {"align_frac": 0.0, "cross_cos": 0.0}

    z_act = zv[has_other]
    inv_act = inv[has_other]
    b_act = bv[has_other]
    other_sum = g_sum_means[inv_act] - gb_mean[inv_act, b_act]
    proto = (other_sum / n_other[has_other].to(z_free.dtype).unsqueeze(-1)).detach()

    mse = (z_act - proto).square().mean()
    cos_sim = F.cosine_similarity(z_act, proto, dim=-1, eps=1e-6)
    cos_loss = (1.0 - cos_sim).mean()
    loss = mse + 0.25 * cos_loss
    stats = {
        "align_frac": float(has_other.float().mean().item()),
        "cross_cos": float(cos_sim.mean().item()),
    }
    return loss, stats


def vicreg_loss(z_free: torch.Tensor, std_target: float = 0.45) -> torch.Tensor:
    """Variance-invariance-covariance anti-collapse regularizer on ``z_free (B, D)``."""
    if z_free.shape[0] < 4:
        return z_free.new_zeros(())
    std = torch.sqrt(z_free.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(std_target - std).mean()
    centered = z_free - z_free.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(z_free.shape[0] - 1, 1)
    dim = cov.shape[0]
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.square().sum() / max(dim * (dim - 1), 1)
    return var_loss + cov_loss


def per_body_vicreg_loss(
    z_free: torch.Tensor,
    body_ids: torch.Tensor,
    num_bodies: int,
    std_target: float = 0.45,
) -> torch.Tensor:
    """Apply :func:`vicreg_loss` separately within every body in the batch.

    Forbids two collapse shortcuts that pooled VICReg permits: (1) encoding body identity
    into static cluster centers across bodies while keeping within-body variance near zero,
    and (2) exploiting sagittal flip signs on a constant vector.
    """
    losses = []
    for b in range(num_bodies):
        mask = body_ids == b
        if int(mask.sum()) >= 4:
            losses.append(vicreg_loss(z_free[mask], std_target=std_target))
    if not losses:
        return vicreg_loss(z_free, std_target=std_target)
    return torch.stack(losses).mean()


__all__ = [
    "PHASE_BINS",
    "BodyAdversary",
    "DualAscent",
    "adversary_loss",
    "canonicalize_z_free",
    "free_mirror_sign",
    "paired_alignment_loss",
    "per_body_vicreg_loss",
    "phase_group_ids",
    "reverse_gradient",
    "update_dual_adversary",
    "vicreg_loss",
]

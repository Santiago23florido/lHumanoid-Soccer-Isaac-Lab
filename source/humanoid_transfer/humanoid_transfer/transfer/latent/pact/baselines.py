"""External published cross-embodiment baselines for ICML benchmarking (parameter-matched to PACT).

All three models expose the exact same ``forward`` signature as :class:`~.policy.PactPolicy`
(accepting and ignoring ``anchor_in``, returning ``(zeros(B, 6), targets(B, J))``) and have ZERO
per-body parameters, so they evaluate identically on G-D0, G-D1 (DAgger), closed-loop single-expert
transfer (``phys27`` autonomous Flow Matching), legacy R2, unseen-body LOO, and G-N3 adaptation:

1. **Body Transformer / GET-Zero (:class:`BotPolicy`, CoRL 2024):**
   Sferrazza et al., *"Body Transformer: Leveraging Robot Embodiment for Policy Learning"* (CoRL
   2024, arXiv:2408.06316) + Patel et al., *"GET-Zero"* (arXiv:2407.15002). Alternating 2-hop
   kinematic-graph masked local self-attention and global self-attention (``BoT-Mix``) with
   shortest-path & directed ancestor/descendant :class:`~.model.GraphBias`, reading timed plan
   tokens via cross-attention. Isolates PACT's operational-space ZMP anchor, ``E_b``, and ``z_free``.

2. **ModuMorph (:class:`ModuMorphPolicy`, ICML 2023):**
   Xiong et al., *"Universal Morphology Control via Contextual Modulation"* (ICML 2023,
   arXiv:2302.11070). Hypernetwork generates per-joint linear encoder weights and per-joint action
   readout weights dynamically from each joint's morphology descriptor ``d_j``, paired with FiLM
   morphology-modulated global Transformer layers over joints and timed plan tokens.

3. **URMAv2 (:class:`UrmaV2Policy`, 2025):**
   Bohlinger et al., *"Extreme Embodiment Randomization / URMAv2"* (arXiv:2509.02815). Upgrades
   URMA v1's single-vector pooling and concat-MLP decoder with WeightNorm layers, multi-slot
   temperature-scaled attention pooling, and an attention-based joint action decoder where each
   joint's description latent queries global action latent tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from humanoid_transfer.transfer.latent.pact.descriptors import BODY_FEATURES, JOINT_FEATURES
from humanoid_transfer.transfer.latent.pact.model import (
    Block,
    BodyBatch,
    GraphBias,
    descriptor_inputs,
)

SKILL = 27
LEARNED = 6


# ---------------------------------------------------------------------------
# 1. Body Transformer / GET-Zero (CoRL 2024)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BotDims:
    """Sizes of the Body Transformer / GET-Zero baseline (~11.3M params at width=320)."""

    observation: int = 3
    imu: int = 6
    history: int = 4
    width: int = 320
    heads: int = 8
    ff_mult: int = 4
    depth: int = 6
    max_distance: int = 16
    local_hops: int = 2


class BotPolicy(nn.Module):
    """BoT-Mix (alternating 2-hop graph-masked & global self-attention) + GET-Zero GraphBias."""

    def __init__(self, dims: BotDims) -> None:
        super().__init__()
        self.dims = dims
        w = dims.width
        self.joint_desc = nn.Sequential(
            nn.LayerNorm(len(JOINT_FEATURES)),
            nn.Linear(len(JOINT_FEATURES), w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.joint_obs = nn.Sequential(
            nn.LayerNorm(dims.history * dims.observation),
            nn.Linear(dims.history * dims.observation, w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.body_proj = nn.Sequential(
            nn.LayerNorm(len(BODY_FEATURES)),
            nn.Linear(len(BODY_FEATURES), w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.imu_proj = nn.Sequential(
            nn.LayerNorm(dims.history * dims.imu),
            nn.Linear(dims.history * dims.imu, w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        plan_in = 2 * SKILL + 3 + 1
        self.plan_proj = nn.Sequential(
            nn.LayerNorm(plan_in),
            nn.Linear(plan_in, w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.bias = GraphBias(dims.heads, dims.max_distance)
        self.self_layers = nn.ModuleList(
            Block(w, dims.heads, dims.ff_mult, cross=False) for _ in range(dims.depth)
        )
        self.cross_layers = nn.ModuleList(
            Block(w, dims.heads, dims.ff_mult, cross=True) for _ in range(dims.depth // 2)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(w),
            nn.Linear(w, w),
            nn.GELU(),
            nn.Linear(w, 1),
        )

    def forward(
        self,
        bodies: BodyBatch,
        joint_obs: torch.Tensor,
        imu: torch.Tensor,
        anchor_in: torch.Tensor,
        plan: torch.Tensor,
        plan_relative: torch.Tensor,
        plan_time: torch.Tensor,
        plan_path: torch.Tensor,
        plan_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del anchor_in  # no physical anchor inputs
        batch, count = joint_obs.shape[:2]
        mask = bodies.mask

        j_tok = (
            self.joint_desc(descriptor_inputs(bodies.joints))
            + self.joint_obs(joint_obs.reshape(batch, count, -1))
            + self.body_proj(bodies.body.to(joint_obs.dtype))[:, None, :]
        )
        imu_tok = self.imu_proj(imu.reshape(batch, 1, -1))
        plan_feat = torch.cat([plan, plan_relative, plan_path, plan_time[..., None]], dim=-1)
        plan_tok = self.plan_proj(plan_feat)
        memory = torch.cat([imu_tok, plan_tok], dim=1)
        memory_mask = torch.cat([plan_mask.new_ones(batch, 1), plan_mask], dim=1)

        bias = self.bias(bodies.distance, bodies.ancestor)
        local_mask = bodies.distance <= self.dims.local_hops
        local_bias = bias.masked_fill(~local_mask[:, None, :, :], -1e4)

        x = j_tok
        for i, layer in enumerate(self.self_layers):
            # BoT-Mix: even layers restricted to local 2-hop kinematic neighbourhood, odd global
            x = layer(x, bias=(local_bias if i % 2 == 0 else bias), key_mask=mask)
            if i % 2 == 1:
                x = self.cross_layers[i // 2](x, memory=memory, key_mask=memory_mask)
        out = self.head(x)[..., 0] * mask
        return joint_obs.new_zeros(batch, LEARNED), out


# ---------------------------------------------------------------------------
# 2. ModuMorph (ICML 2023) — Hypernetwork + FiLM Morphology Modulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModuMorphDims:
    """Sizes of the ModuMorph hypernetwork baseline (~11.4M params at width=320)."""

    observation: int = 3
    imu: int = 6
    history: int = 4
    width: int = 320
    heads: int = 8
    ff_mult: int = 4
    depth: int = 5
    hyper_hidden: int = 256
    rank: int = 32


class ModuMorphBlock(nn.Module):
    """Transformer block with descriptor-generated FiLM modulation (ModuMorph, ICML 2023)."""

    def __init__(self, width: int, heads: int, ff_mult: int) -> None:
        super().__init__()
        self.attn_block = Block(width, heads, ff_mult, cross=False)
        self.cross_block = Block(width, heads, ff_mult, cross=True)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        morph_ctx: torch.Tensor,
        memory: torch.Tensor,
        key_mask: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> torch.Tensor:
        scale, shift = self.film(morph_ctx).chunk(2, dim=-1)
        x = x * (1.0 + scale) + shift
        x = self.attn_block(x, key_mask=key_mask)
        x = self.cross_block(x, memory=memory, key_mask=memory_mask)
        return x


class ModuMorphPolicy(nn.Module):
    """Hypernetwork per-joint encoder/decoder weights + FiLM-modulated Transformer."""

    def __init__(self, dims: ModuMorphDims) -> None:
        super().__init__()
        self.dims = dims
        w = dims.width
        obs_dim = dims.history * dims.observation
        hh = dims.hyper_hidden
        r = dims.rank

        self.morph_enc = nn.Sequential(
            nn.LayerNorm(len(JOINT_FEATURES)),
            nn.Linear(len(JOINT_FEATURES), hh),
            nn.GELU(),
            nn.Linear(hh, w),
            nn.LayerNorm(w),
        )
        self.body_proj = nn.Sequential(
            nn.LayerNorm(len(BODY_FEATURES)),
            nn.Linear(len(BODY_FEATURES), w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.obs_norm = nn.LayerNorm(obs_dim)

        # Hypernetwork 1: generates per-joint encoder weights W_enc (obs_dim -> w) and bias (w)
        self.hyper_enc_w = nn.Sequential(
            nn.Linear(w, hh), nn.GELU(), nn.Linear(hh, obs_dim * w)
        )
        self.hyper_enc_b = nn.Sequential(nn.Linear(w, hh), nn.GELU(), nn.Linear(hh, w))

        self.imu_proj = nn.Sequential(
            nn.LayerNorm(dims.history * dims.imu),
            nn.Linear(dims.history * dims.imu, w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        plan_in = 2 * SKILL + 3 + 1
        self.plan_proj = nn.Sequential(
            nn.LayerNorm(plan_in),
            nn.Linear(plan_in, w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.blocks = nn.ModuleList(
            ModuMorphBlock(w, dims.heads, dims.ff_mult) for _ in range(dims.depth)
        )
        self.out_norm = nn.LayerNorm(w)

        # Hypernetwork 2: generates low-rank per-joint readout MLP (w -> r -> 1) from d_j
        self.hyper_dec_u = nn.Sequential(nn.Linear(w, hh), nn.GELU(), nn.Linear(hh, w * r))
        self.hyper_dec_v = nn.Sequential(nn.Linear(w, hh), nn.GELU(), nn.Linear(hh, r))
        self.hyper_dec_b = nn.Sequential(nn.Linear(w, hh), nn.GELU(), nn.Linear(hh, 1))
        # Scale hypernetwork output layers so initial activations stay well-conditioned
        nn.init.normal_(self.hyper_enc_w[-1].weight, std=0.02)
        nn.init.zeros_(self.hyper_enc_w[-1].bias)
        nn.init.normal_(self.hyper_dec_v[-1].weight, std=0.02)
        nn.init.zeros_(self.hyper_dec_v[-1].bias)
        nn.init.zeros_(self.hyper_dec_b[-1].weight)
        nn.init.zeros_(self.hyper_dec_b[-1].bias)

    def forward(
        self,
        bodies: BodyBatch,
        joint_obs: torch.Tensor,
        imu: torch.Tensor,
        anchor_in: torch.Tensor,
        plan: torch.Tensor,
        plan_relative: torch.Tensor,
        plan_time: torch.Tensor,
        plan_path: torch.Tensor,
        plan_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del anchor_in
        batch, count = joint_obs.shape[:2]
        w = self.dims.width
        obs_dim = self.dims.history * self.dims.observation
        r = self.dims.rank
        mask = bodies.mask

        morph = self.morph_enc(descriptor_inputs(bodies.joints))  # (B, J, W)
        body_ctx = self.body_proj(bodies.body.to(joint_obs.dtype))[:, None, :]
        morph_ctx = morph + body_ctx

        obs_n = self.obs_norm(joint_obs.reshape(batch, count, obs_dim))  # (B, J, O)
        w_enc = self.hyper_enc_w(morph_ctx).view(batch, count, obs_dim, w) * (obs_dim**-0.5)
        b_enc = self.hyper_enc_b(morph_ctx)
        x = torch.einsum("bjo,bjow->bjw", obs_n, w_enc) + b_enc + morph_ctx

        imu_tok = self.imu_proj(imu.reshape(batch, 1, -1))
        plan_feat = torch.cat([plan, plan_relative, plan_path, plan_time[..., None]], dim=-1)
        plan_tok = self.plan_proj(plan_feat)
        memory = torch.cat([imu_tok, plan_tok], dim=1)
        memory_mask = torch.cat([plan_mask.new_ones(batch, 1), plan_mask], dim=1)

        for blk in self.blocks:
            x = blk(x, morph_ctx, memory, key_mask=mask, memory_mask=memory_mask)
        x = self.out_norm(x)

        u_dec = self.hyper_dec_u(morph_ctx).view(batch, count, w, r) * (w**-0.5)
        v_dec = self.hyper_dec_v(morph_ctx)  # (B, J, r)
        b_dec = self.hyper_dec_b(morph_ctx)[..., 0]  # (B, J)
        h_dec = F.gelu(torch.einsum("bjw,bjwr->bjr", x, u_dec))
        out = ((h_dec * v_dec).sum(dim=-1) * (r**-0.5) + b_dec) * mask
        return joint_obs.new_zeros(batch, LEARNED), out


# ---------------------------------------------------------------------------
# 3. URMAv2 (2025) — WeightNorm + Multi-Slot Pooling + Attention Action Decoder
# ---------------------------------------------------------------------------


def _wn_linear(in_f: int, out_f: int) -> nn.Module:
    return weight_norm(nn.Linear(in_f, out_f))


def _wn_mlp(in_f: int, *widths: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in widths:
        layers += [_wn_linear(in_f, width), nn.LayerNorm(width), nn.ELU()]
        in_f = width
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class UrmaV2Dims:
    """Sizes of the URMAv2 attention-decoder baseline (~11.3M params at defaults)."""

    observation: int = 3
    imu: int = 6
    history: int = 4
    plan_steps: int = 9
    description: int = 256
    joint: int = 384
    pool_slots: int = 8
    action_tokens: int = 8
    core: int = 1280
    decoder_heads: int = 8
    decoder_layers: int = 2


class UrmaV2Policy(nn.Module):
    """URMAv2: WeightNorm encoders, multi-slot temperature attention pooling, and
    multi-head attention action decoder (joint description queries -> action latent tokens)."""

    def __init__(self, dims: UrmaV2Dims) -> None:
        super().__init__()
        self.dims = dims
        d, j = dims.description, dims.joint
        self.describe = nn.Sequential(
            nn.LayerNorm(len(JOINT_FEATURES)),
            _wn_mlp(len(JOINT_FEATURES), d, d),
        )
        self.observe = nn.LayerNorm(dims.history * dims.observation)
        self.encode = _wn_mlp(dims.history * dims.observation + d, j, j)

        # Multi-slot learnable-temperature attention pooling over arbitrary joint sets
        self.pool_attn = nn.Linear(d, dims.pool_slots * j)
        self.log_temperature = nn.Parameter(torch.zeros(dims.pool_slots, 1))

        plan_width = dims.plan_steps * (2 * SKILL + 3 + 1 + 1)
        self.imu_norm = nn.LayerNorm(dims.history * dims.imu)
        self.body_norm = nn.LayerNorm(len(BODY_FEATURES))
        self.plan_norm = nn.LayerNorm(plan_width)
        general = dims.history * dims.imu + len(BODY_FEATURES) + plan_width

        # Core trunk outputs M global action latent tokens of width d
        self.core_in = _wn_mlp(dims.pool_slots * j + general, dims.core, dims.core)
        self.core_out = _wn_linear(dims.core, dims.action_tokens * d)

        # Attention-based action decoder: joint description + joint latent query action tokens
        self.query_proj = _wn_mlp(d + j, d)
        self.dec_layers = nn.ModuleList(
            Block(d, dims.decoder_heads, ff_mult=4, cross=True) for _ in range(dims.decoder_layers)
        )
        self.out_head = nn.Sequential(
            nn.LayerNorm(d),
            _wn_linear(d, d),
            nn.ELU(),
            nn.Linear(d, 1),
        )

    def forward(
        self,
        bodies: BodyBatch,
        joint_obs: torch.Tensor,
        imu: torch.Tensor,
        anchor_in: torch.Tensor,
        plan: torch.Tensor,
        plan_relative: torch.Tensor,
        plan_time: torch.Tensor,
        plan_path: torch.Tensor,
        plan_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del anchor_in
        batch, count = joint_obs.shape[:2]
        mask = bodies.mask
        d, j = self.dims.description, self.dims.joint
        slots = self.dims.pool_slots

        e = self.describe(descriptor_inputs(bodies.joints))  # (B, J, d)
        h = self.encode(
            torch.cat([self.observe(joint_obs.reshape(batch, count, -1)), e], dim=-1)
        )  # (B, J, j)

        # Multi-slot temperature attention pooling: (B, J, slots, j) -> (B, slots * j)
        logits = self.pool_attn(e).view(batch, count, slots, j)
        logits = logits / self.log_temperature.exp()[None, None, :, :]
        logits = logits.masked_fill(~mask[:, :, None, None], float("-inf"))
        weights = torch.softmax(logits, dim=1)
        pooled = (weights * h[:, :, None, :]).sum(dim=1).reshape(batch, slots * j)

        steps = plan.shape[1]
        if steps > self.dims.plan_steps:
            raise ValueError(f"a plan of {steps} steps; this model reads {self.dims.plan_steps}")
        keep = plan_mask.to(plan.dtype)[..., None]
        per_step = torch.cat(
            [plan, plan_relative, plan_path, plan_time[..., None], torch.ones_like(plan_time)[..., None]],
            dim=-1,
        ) * keep
        padded = per_step.new_zeros(batch, self.dims.plan_steps, per_step.shape[-1])
        padded[:, :steps] = per_step
        general = torch.cat(
            [
                self.imu_norm(imu.reshape(batch, -1)),
                self.body_norm(bodies.body.to(imu.dtype)),
                self.plan_norm(padded.flatten(1)),
            ],
            dim=-1,
        )
        act_tokens = self.core_out(self.core_in(torch.cat([pooled, general], dim=-1))).view(
            batch, self.dims.action_tokens, d
        )

        # Attention-based action decoder: each joint queries global action latent tokens
        q = self.query_proj(torch.cat([e, h], dim=-1))
        for dec in self.dec_layers:
            q = dec(q, memory=act_tokens)
        out = self.out_head(q)[..., 0] * mask
        return joint_obs.new_zeros(batch, LEARNED), out


# ---------------------------------------------------------------------------
# Frozen-trunk per-body adaptation wrapper (fair zero-forgetting etune)
# ---------------------------------------------------------------------------

BASELINE_DESC_ATTR: dict[str, tuple[str, str]] = {
    "bot": ("joint_desc", "width"),
    "modumorph": ("morph_enc", "width"),
    "urmav2": ("describe", "description"),
}


class JointDescResidual(nn.Module):
    """Per-body learned residual on a baseline's joint-descriptor embeddings.

    Freezes the entire shared trunk (structural zero forgetting on previously-seen bodies)
    and adapts only a compact per-body residual ``delta_d`` (per joint) + ``delta_b``
    (body-level offset) — matching the parameter budget and continual-learning protocol of
    PACT's :class:`~.actor.BodyResidual`.
    """

    def __init__(self, inner: nn.Module, joints: int, width: int) -> None:
        super().__init__()
        self.inner = inner
        self.delta_d = nn.Parameter(torch.zeros(joints, width))
        self.delta_b = nn.Parameter(torch.zeros(1, width))
        self.active: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        if not self.active:
            return out
        j = out.shape[1]
        return out + self.delta_d[:j][None] + self.delta_b[None]


__all__ = [
    "BASELINE_DESC_ATTR",
    "BotDims",
    "BotPolicy",
    "JointDescResidual",
    "ModuMorphDims",
    "ModuMorphPolicy",
    "UrmaV2Dims",
    "UrmaV2Policy",
]

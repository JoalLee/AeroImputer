"""Patch-latent aerosol imputation model from the thesis."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from .support import N_SUPPORT, support_features

WIDTH = 64
PATCH_HOURS = 3
FAMILY_LATENT = 32


class FlowTimeEmbedding(nn.Module):
    """Checkpoint-compatible regression conditioning evaluated at tau=0."""

    def __init__(self, d_model: int, time_scale: float, max_period: float = 10000.0):
        super().__init__()
        half = d_model // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half) / half)
        self.register_buffer("freqs", freqs, persistent=False)
        self.time_scale = time_scale
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )

    def sinusoids(self, tau: Tensor) -> Tensor:
        phase = tau.view(-1, 1).to(self.freqs.dtype) * self.time_scale * self.freqs.view(1, -1)
        return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)

    def forward(self, tau: Tensor) -> Tensor:
        return self.mlp(self.sinusoids(tau))


class RotaryAttention(nn.Module):
    """Multi-head self-attention with rotary position encoding along the sequence axis.

    Scores depend on the *offset* between two steps, so a query can address the
    neighbour one step away wherever it sits in the window. Same call signature as
    ``nn.MultiheadAttention`` for the self-attention case.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float, max_period: float = 10000.0):
        super().__init__()
        self.n_heads, self.head_dim, self.dropout = n_heads, d_model // n_heads, dropout
        if self.head_dim % 2:
            raise ValueError("rope needs an even head dimension")
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        exponent = torch.arange(0, self.head_dim, 2) / self.head_dim
        self.register_buffer("freqs", max_period**-exponent, persistent=False)

    def rotate(self, x: Tensor) -> Tensor:
        """x [N, H, T, head_dim]: rotate each channel pair by its step times its frequency."""
        angle = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)[:, None] * self.freqs.float()
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        first, second = x[..., 0::2], x[..., 1::2]
        return torch.stack(
            [first * cos - second * sin, first * sin + second * cos], dim=-1
        ).flatten(-2)

    def forward(self, x, _key, _value, key_padding_mask=None, need_weights=False):
        n, t, d = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        mask = None if key_padding_mask is None else (~key_padding_mask)[:, None, None, :]
        out = torch.nn.functional.scaled_dot_product_attention(
            self.rotate(q), self.rotate(k), v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )  # fmt: skip
        return self.proj(out.transpose(1, 2).reshape(n, t, d)), None


def _key_padding(available: Tensor) -> Tensor:
    """Unmask one dummy slot for rows without keys; their update is discarded."""
    pad = ~available
    pad[:, 0] &= ~pad.all(dim=-1)
    return pad


class _FiLMBlock(nn.Module):
    """h + W2 gelu(FiLM_z(conv_dilated(norm h))); identity at initialisation."""

    def __init__(self, width: int, dz: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)          # per hour, over channels only
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.film = nn.Linear(dz, 2 * width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(width, width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: Tensor, cond: Tensor) -> Tensor:
        """h [B, W, T]; cond [B, T, film_in] (z per hour, optionally with side info)."""
        u = self.conv(self.norm(h.transpose(1, 2)).transpose(1, 2))
        scale, shift = self.film(cond).transpose(1, 2).chunk(2, dim=1)
        u = u * (1.0 + scale) + shift
        return h + self.out(self.drop(nn.functional.gelu(u)))


class AxialBlock(nn.Module):
    """Time attention with RoPE, variable attention, and a token-wise FFN."""

    def __init__(self):
        super().__init__()
        self.time_norm = nn.LayerNorm(WIDTH)
        self.time_attn = RotaryAttention(WIDTH, 4, 0.0)
        self.variate_norm = nn.LayerNorm(WIDTH)
        self.variate_attn = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        # The research checkpoint includes a constant context projection and
        # time-step FiLM. Regression always uses tau=0 and no external memory.
        self.cross_norm = nn.LayerNorm(WIDTH)
        self.cross_attn = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.ffn_norm = nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(),
                                 nn.Dropout(0.0), nn.Linear(2 * WIDTH, WIDTH))
        self.film = nn.Linear(WIDTH, 8 * WIDTH)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, grid, available, memory, condition):
        batch, hours, tokens, width = grid.shape
        modulation = self.film(condition).chunk(8, dim=-1)

        def modulate(h, index):
            shift, scale = modulation[index:index + 2]
            return h * (1.0 + scale[:, None, None]) + shift[:, None, None]

        time = modulate(self.time_norm(grid), 0)
        time = time.transpose(1, 2).reshape(batch * tokens, hours, width)
        keys = available.transpose(1, 2).reshape(batch * tokens, hours)
        mixed, _ = self.time_attn(time, time, time, key_padding_mask=_key_padding(keys))
        mixed = mixed.masked_fill(~keys.any(-1)[:, None, None], 0.0)
        grid = grid + mixed.reshape(batch, tokens, hours, width).transpose(1, 2)

        variates = modulate(self.variate_norm(grid), 2).reshape(batch * hours, tokens, width)
        keys = available.reshape(batch * hours, tokens)
        mixed, _ = self.variate_attn(variates, variates, variates,
                                     key_padding_mask=_key_padding(keys), need_weights=False)
        mixed = mixed.masked_fill(~keys.any(-1)[:, None, None], 0.0)
        grid = grid + mixed.reshape(batch, hours, tokens, width)

        value = nn.functional.linear(
            memory, self.cross_attn.in_proj_weight[2 * width:],
            self.cross_attn.in_proj_bias[2 * width:],
        )
        grid = grid + self.cross_attn.out_proj(value)
        return grid + self.ffn(modulate(self.ffn_norm(grid), 6))


class PatchPool(nn.Module):
    def __init__(self, tokens):
        super().__init__()
        self.token_proj = nn.Linear(WIDTH, 8)
        self.hour_proj = nn.Linear(tokens * 8, 256)
        self.patch_proj = nn.Linear(PATCH_HOURS * 256, 128)
        self.hour_norm = nn.LayerNorm(256)
        self.out_norm = nn.LayerNorm(128)

    def forward(self, grid):
        batch, hours, tokens, _ = grid.shape
        hourly = self.token_proj(grid).reshape(batch, hours, tokens * 8)
        hourly = self.hour_norm(nn.functional.gelu(self.hour_proj(hourly)))
        patches = hourly.reshape(batch, hours // PATCH_HOURS, PATCH_HOURS * 256)
        return self.out_norm(nn.functional.gelu(self.patch_proj(patches)))


class FamilyDecoder(nn.Module):
    def __init__(self, n_chem, n_codes, n_aux):
        super().__init__()
        self.expand = nn.Linear(2 * FAMILY_LATENT, PATCH_HOURS * WIDTH)
        self.cond_proj = nn.Linear(n_aux + 6, WIDTH)
        self.blocks = nn.ModuleList(
            _FiLMBlock(WIDTH, 2 * FAMILY_LATENT, dilation, 0.3)
            for dilation in (1, 2, 4, 8, 1, 2)
        )
        self.out_norm = nn.LayerNorm(WIDTH)
        self.chem_head = nn.Linear(WIDTH, n_chem) if n_chem else None
        self.psd_head = nn.Linear(WIDTH, n_codes) if n_codes else None
        # Registered for exact transfer of the research state dict.
        self.chem_ctx = nn.Linear(WIDTH, WIDTH)
        self.chem_embed = nn.Parameter(torch.empty(n_chem, WIDTH))
        nn.init.normal_(self.chem_embed, std=0.02)
        self.psd_ctx = nn.Linear(WIDTH, WIDTH)

    def forward(self, z, condition):
        batch, patches, _ = z.shape
        hours = patches * PATCH_HOURS
        hidden = self.expand(z).reshape(batch, hours, WIDTH) + self.cond_proj(condition)
        hidden = hidden.transpose(1, 2)
        film = nn.functional.interpolate(z.transpose(1, 2), size=hours, mode="linear",
                                         align_corners=False).transpose(1, 2)
        for block in self.blocks:
            hidden = block(hidden, film)
        return self.out_norm(hidden.transpose(1, 2))


@dataclass
class Decoded:
    chem: Tensor
    psd: Tensor
    chem_logvar: Tensor
    psd_logvar: Tensor


class AeroImputer(nn.Module):
    """One joint model with a shared encoder and two patch-latent decoders."""

    def __init__(self, n_chem, n_psd_bins, n_aux, n_psd_codes):
        super().__init__()
        self.n_chem = n_chem
        tokens = n_chem + n_psd_codes
        self.value_proj = nn.Linear(1, WIDTH)
        self.status_embed = nn.Embedding(3, WIDTH)
        self.column_embed = nn.Embedding(tokens, WIDTH)
        self.bin_proj = nn.Linear(8, WIDTH)
        self.support_proj = nn.Linear(N_SUPPORT, WIDTH)
        self.aux_proj = nn.Linear(n_aux, WIDTH) if n_aux else None
        self.time_proj = nn.Linear(6, WIDTH)
        self.context_proj = nn.Linear(WIDTH, WIDTH)
        self.tau_embed = FlowTimeEmbedding(WIDTH, 1000.0)
        self.censor_embed = nn.Embedding(2, WIDTH)
        nn.init.normal_(self.censor_embed.weight, std=0.02)
        self.blocks = nn.ModuleList(AxialBlock() for _ in range(2))
        self.pool = PatchPool(tokens)
        self.latent = nn.Linear(128, FAMILY_LATENT)
        self.logvar = nn.Linear(128, FAMILY_LATENT)
        self.latent_psd = nn.Linear(128, FAMILY_LATENT)
        self.logvar_psd = nn.Linear(128, FAMILY_LATENT)
        self.decoder = FamilyDecoder(n_chem, n_psd_codes, n_aux)
        self.decoder_psd = FamilyDecoder(n_chem, n_psd_codes, n_aux)
        self.z_null = nn.Parameter(torch.zeros(2 * FAMILY_LATENT))
        self.chem_logvar = nn.Linear(WIDTH, n_chem) if n_chem else None
        self.psd_logvar = nn.Linear(WIDTH, n_psd_bins) if n_psd_bins else None
        for head in (self.chem_logvar, self.psd_logvar):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        position = torch.zeros(tokens, 8)
        psd_coordinate = torch.arange(n_psd_codes) / max(n_psd_codes - 1, 1)
        for k in range(4):
            phase = (k + 1) * math.pi * psd_coordinate
            position[n_chem:, 2 * k] = phase.sin()
            position[n_chem:, 2 * k + 1] = phase.cos()
        self.register_buffer("bin_position", position, persistent=False)

    def encode(self, values, observed, query, censored, aux, time):
        """Return patch posterior parameters with shape [B, hours / 3, 64]."""
        if values.shape[1] % PATCH_HOURS:
            raise ValueError("window length must be divisible by 3")
        status = torch.where(observed, 0, torch.where(query, 1, 2))
        values = torch.where(observed, values, 0.0)
        met = self.aux_proj(aux).unsqueeze(2) if self.aux_proj is not None else 0
        grid = (
            self.value_proj(values.unsqueeze(-1))
            + self.status_embed(status)
            + self.column_embed.weight[None, None]
            + self.bin_proj(self.bin_position)[None, None]
            + self.support_proj(support_features(observed, query))
            + met
            + self.time_proj(time).unsqueeze(2)
            + self.censor_embed((censored & observed).long())
        )
        condition = self.tau_embed(values.new_zeros(values.shape[0]))
        for block in self.blocks:
            grid = block(grid, observed | query, self.context_proj.bias, condition)
        pooled = self.pool(grid)
        mean = torch.cat((self.latent(pooled), self.latent_psd(pooled)), dim=-1)
        logvar = torch.cat((self.logvar(pooled), self.logvar_psd(pooled)), dim=-1)
        return mean.float(), logvar.float().clamp(-10.0, 10.0)

    def decode(self, z, aux, time):
        if self.training:
            keep = torch.rand(z.shape[:2], device=z.device) >= 0.2
            z = torch.where(keep.unsqueeze(-1), z, self.z_null.to(z.dtype))
        condition = torch.cat((aux, time), dim=-1)
        empty = condition[..., :0].float()
        chem_values = chem_logvar = psd_values = psd_logvar = empty
        if self.chem_logvar is not None:
            chem = self.decoder(z, condition)
            chem_values = self.decoder.chem_head(chem).float()
            chem_logvar = self.chem_logvar(chem).float().clamp(-10.0, 5.0)
        if self.psd_logvar is not None:
            psd = self.decoder_psd(z, condition)
            psd_values = self.decoder_psd.psd_head(psd).float()
            psd_logvar = self.psd_logvar(psd.detach()).float().clamp(-10.0, 5.0)
        return Decoded(chem_values, psd_values, chem_logvar, psd_logvar)

    def forward(self, values, observed, query, censored, aux, time):
        mean, logvar = self.encode(values, observed, query, censored, aux, time)
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return self.decode(z, aux, time), mean, logvar

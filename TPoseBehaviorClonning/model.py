import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sinusoidal_embedding(timesteps, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / (half - 1)).to(timesteps.device)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class AdaLayerNorm(nn.Module):
    def __init__(self, normalized_dim, cond_dim, eps=1e-5):
        super().__init__()
        self.normalized_dim = normalized_dim
        self.eps = eps
        self.proj = nn.Linear(cond_dim, normalized_dim * 2)

    def forward(self, x, cond):
        gamma_beta = self.proj(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        if x.dim() == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        x_norm = F.layer_norm(x, (self.normalized_dim,), weight=None, bias=None, eps=self.eps)
        return x_norm * (1 + gamma) + beta


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, cond_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.adaln1 = AdaLayerNorm(hidden_dim, cond_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.adaln2 = AdaLayerNorm(hidden_dim, cond_dim)

    def forward(self, x, cond):
        residual = x
        x_attn, _ = self.attn(x, x, x)
        x = residual + x_attn
        x = self.adaln1(x, cond)

        residual = x
        x = self.ff(x)
        x = residual + x
        x = self.adaln2(x, cond)
        return x


class DiffusionModel(nn.Module):
    def __init__(
            self,
            action_dim=2,
            action_sequence_length=20,
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
            cond_dim=64,
    ):
        super().__init__()
        self.action_sequence_length = action_sequence_length
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim

        self.input_proj = nn.Linear(action_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, action_sequence_length, hidden_dim))

        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.state_mlp = nn.Sequential(
            nn.Linear(6, cond_dim),  # Always 6D state
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, cond_dim) for _ in range(num_layers)
        ])
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, action_dim)

    def forward(self, x_noisy, t, state_cond):
        x = self.input_proj(x_noisy) + self.pos_embed
        t_emb = sinusoidal_embedding(t, self.cond_dim)
        t_m = self.time_mlp(t_emb)
        s_m = self.state_mlp(state_cond)
        cond = t_m + s_m
        for b in self.blocks:
            x = b(x, cond)
        x = self.final_ln(x)
        return self.output(x)


class DiffusionPolicy(nn.Module):
    def __init__(self, model, num_timesteps=50):
        super().__init__()
        self.model = model
        self.num_timesteps = num_timesteps

        betas = torch.linspace(0.0001, 0.02, num_timesteps).float()
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("posterior_variance",
                             betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod))

    def preprocess_state(self, state):
        s = state
        orig_was_1d = False
        if s.dim() == 1:
            s = s.unsqueeze(0)
            orig_was_1d = True

        # Always 6D: [x, y, block_x, block_y, sin(angle), cos(angle)]
        coords = s[:, :4]
        sin_cos = s[:, 4:]

        # Normalize coordinates from [0, 512] -> [-1, 1]
        coords_norm = (coords / 256.0) - 1.0

        # Normalize sin/cos to unit circle
        sin_cos_norms = torch.norm(sin_cos, dim=1, keepdim=True).clamp(min=1e-8)
        sin_cos_norm = sin_cos / sin_cos_norms

        out = torch.cat([coords_norm, sin_cos_norm], dim=-1)
        return out if not orig_was_1d else out.squeeze(0)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_acp = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_om_acp = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sqrt_acp * x_start + sqrt_om_acp * noise

    def p_losses(self, x_start, state, t, mask=None):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        s_proc = self.preprocess_state(state)
        noise_pred = self.model(x_noisy, t, s_proc)

        if mask is None:
            return F.mse_loss(noise_pred, noise)
        else:
            m = mask.to(noise_pred.device).unsqueeze(-1)
            se = (noise_pred - noise) ** 2
            se = se * m
            denom = m.sum() * x_start.shape[-1]
            denom = denom.clamp(min=1.0)
            return se.sum() / denom

    @torch.no_grad()
    def p_sample(self, x, t, state):
        s_proc = self.preprocess_state(state)
        eps_pred = self.model(x, t, s_proc)
        betas_t = self.betas[t].view(-1, 1, 1)
        sqrt_om_acp_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_recip_alphas_t = 1.0 / torch.sqrt(self.alphas[t]).view(-1, 1, 1)

        model_mean = sqrt_recip_alphas_t * (x - betas_t / sqrt_om_acp_t * eps_pred)

        posterior_var_t = self.posterior_variance[t].view(-1, 1, 1)
        noise = torch.randn_like(x)
        nonzero_mask = (t > 0).view(-1, 1, 1).float()
        x_prev = model_mean + nonzero_mask * torch.sqrt(posterior_var_t) * noise
        return x_prev

    def forward(self, state, action_sequence=None, mask=None):
        if action_sequence is not None:
            B = action_sequence.shape[0]
            t = torch.randint(0, self.num_timesteps, (B,), device=action_sequence.device).long()
            return self.p_losses(action_sequence, state, t, mask=mask)
        else:
            B = state.shape[0]
            shape = (B, self.model.action_sequence_length, self.model.action_dim)
            device = next(self.model.parameters()).device
            x = torch.randn(shape, device=device)
            for i in reversed(range(self.num_timesteps)):
                t_batch = torch.full((B,), i, device=device, dtype=torch.long)
                x = self.p_sample(x, t_batch, state)
            return x

    def get_parameter_count(self):
        total = count_parameters(self)
        model_only = count_parameters(self.model)
        return total, model_only
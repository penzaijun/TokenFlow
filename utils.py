import math
import torch
import torch.nn as nn

def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    t: (B,) in [0,1]
    returns: (B, dim)
    """
    device = t.device
    half = dim // 2
    freqs = torch.exp(
        torch.linspace(math.log(1.0), math.log(10000.0), half, device=device)
    )
    ang = t[:, None] * freqs[None, :]  # (B, half)
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # (B, dim)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb

def sinusoidal_position_embedding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    """(length, dim) sinusoidal positional embedding for sequences."""
    pe = torch.zeros(length, dim, device=device)
    position = torch.arange(0, length, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

def normaliz_prob(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Clamp to non-negative and renormalize over the last dimension.
    Keeps tensors on the simplex to behave like probabilities.
    """
    x = torch.clamp(x, min=eps)
    x = x / x.sum(dim=-1, keepdim=True)
    return x

def sample_tokens(probs:torch.Tensor):
    B,N,C=probs.shape
    flat = probs.view(-1, C)
    x = torch.multinomial(flat, num_samples=1).squeeze(-1) 
    return x.view(B, N)

def sample_tokens_from_interpolant(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    B, _, _ = x1.shape
    t_ = t.view(B, 1, 1)
    probs_t = (1.0 - t_) * x0 + t_ * x1  # (B, N, K)
    return sample_tokens(probs_t)

def forward_velocity(model, xt, t, pt, y=None):
    B, N, C = pt.shape
    if y is None:
        p1 = torch.softmax(model(xt, t), dim=-1)
    else:
        p1 = torch.softmax(model(xt, t, y), dim=-1)
    coeff = 1 / (1 - t)
    u = (p1 - pt) * coeff[:, None, None].repeat(1, N, C)
    return u

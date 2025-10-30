import math
import torch
import torch.nn as nn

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

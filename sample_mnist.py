import argparse
import os
from pathlib import Path

import torch
from PIL import Image
from src.dataset import QuantizedMNIST
from src.model import TokenFlowModel, ConditionalTokenFlowModel
from utils import *

def parse_args():
    p = argparse.ArgumentParser(description="Sample new images from a trained TokenFlowModel checkpoint.")
    p.add_argument("--ckpt", type=str, default='./checkpoints/best.pt', help="Path to checkpoint .pt file")
    p.add_argument("--num-samples", type=int, default=6, help="Number of base samples (columns) to generate")
    p.add_argument("--steps", type=int, default=100, help="ODE integration steps")
    p.add_argument("--out", type=str, default="./samples/sample_grid.png", help="Output grid image path")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducibility")
    p.add_argument("--class-id", type=int, default=1, help="MNIST class (0-9) for conditional sampling; if omitted and checkpoint is conditional, uses random labels")
    return p.parse_args()

@torch.no_grad()
def integrate_flow_snapshots(model,
                             num_samples: int,
                             steps: int,
                             device: torch.device,
                             num_snapshots: int = 6,
                             t_min: float = 1e-4,
                             y = None) -> torch.Tensor:
    """
    Returns: (num, B, N)
    """
    def x2prob(x, dict_size: int = model.vocab_size):
        x = torch.nn.functional.one_hot(x, num_classes=dict_size)
        return x
    
    model.eval()
    N = model.num_tokens
    C = model.vocab_size

    pxt = torch.zeros((num_samples, N, C), device=device)
    pxt[:, :, 0] = 1.0
    xt=sample_tokens(pxt)

    dt = 1 / steps
    t = t_min * torch.ones(num_samples, device=device)

    targets = torch.linspace(1.0 / num_snapshots, 1.0, steps=num_snapshots, device=device)
    snapshots_tokens = []
    step,snapstep=0,steps//num_snapshots

    while t.max() <= 1 - dt:
        if y is None:
            pt = pxt + dt * forward_velocity(model, xt, t, pxt)
        else:
            pt = pxt + dt * forward_velocity(model, xt, t, pxt, y=y)
        xt = sample_tokens(pt)
        pxt = x2prob(xt)
        t += dt
        step+=1
        if step%snapstep==0:
            xt_snap = xt.clone()  # (B, N)
            snapshots_tokens.append(xt_snap)
    snapshots_tokens[len(snapshots_tokens)-1]=xt.clone()
    return torch.stack(snapshots_tokens, dim=0)  # (T, B, N)

def build_model_from_ckpt_args(ckpt: dict, device: torch.device):
    args = ckpt.get("args", {}) or {}
    image_size = int(args.get("image_size", 28))
    num_tokens = image_size * image_size
    conditional = bool(args.get("conditional", False))
    if conditional:
        model = ConditionalTokenFlowModel(
            num_tokens=num_tokens,
            vocab_size=11,
            d_model=int(args.get("d_model", 128)),
            time_embed_dim=int(args.get("d_model", 128)),
            nhead=int(args.get("nhead", 8)),
            num_layers=int(args.get("layers", 6)),
            dim_feedforward=int(args.get("ffn_dim", 256)),
            dropout=float(args.get("dropout", 0.1)),
            cond_vocab_size=10,
            cond_len=4,
        ).to(device)
    else:
        model = TokenFlowModel(
            num_tokens=num_tokens,
            vocab_size=11,
            d_model=int(args.get("d_model", 128)),
            time_embed_dim=int(args.get("d_model", 128)),
            nhead=int(args.get("nhead", 8)),
            num_layers=int(args.get("layers", 6)),
            dim_feedforward=int(args.get("ffn_dim", 256)),
            dropout=float(args.get("dropout", 0.1)),
        ).to(device)
    return model

def tokens_to_grayscale(tokens: torch.Tensor) -> torch.Tensor:
    """
    tokens: (B, N) in {0..10} 
    """
    tok = tokens
    device = tok.device
    B, N = tok.shape
    # Map tokens to levels 0..9 (with class 0 -> 0)
    levels = torch.clamp(tok.to(torch.int64) - 1, min=0).to(torch.float32)  # (B, N)
    imgs = (levels + 0.5) / 10.0  # dequantize to [0,1]
    Ntok = imgs.shape[1]
    H = int(Ntok ** 0.5)
    assert H * H == Ntok, "Number of tokens is not a perfect square; cannot reshape to HxW."
    imgs = imgs.view(-1, 1, H, H)
    return imgs

def make_image_grid(imgs: torch.Tensor, nrow: int = 6) -> torch.Tensor:
    """
    imgs: (B, 1, H, W), values in [0,1]
    returns: (C, H, W) 
    """
    B, C, H, W = imgs.shape
    nrow = min(nrow, B)
    ncol = (B + nrow - 1) // nrow
    grid = torch.ones(C, ncol * H + (ncol - 1), nrow * W + (nrow - 1), device=imgs.device)
    idx = 0
    for r in range(ncol):
        for c in range(nrow):
            if idx >= B:
                break
            top = r * (H + 1)
            left = c * (W + 1)
            grid[:, top:top+H, left:left+W] = imgs[idx]
            idx += 1
    return grid.clamp(0, 1)

def main():
    args = parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location=device)
    model = build_model_from_ckpt_args(ckpt, device)
    model.load_state_dict(ckpt["model"])

    epoch = ckpt.get("epoch")
    val_loss = ckpt.get("val_loss")
    if epoch is not None:
        print(f"Loaded checkpoint: epoch={epoch}, val_loss={val_loss}")
    else:
        print("Loaded checkpoint.")

    # Prepare labels if model is conditional
    model_args = ckpt.get("args", {}) or {}
    is_conditional = bool(model_args.get("conditional", False))
    labels = None
    if is_conditional:
        if args.class_id is not None:
            c = int(args.class_id)
            if c < 0 or c > 9:
                raise ValueError("--class-id must be in [0,9]")
            labels = torch.full((args.num_samples,), c, dtype=torch.long, device=device)
        else:
            labels = torch.randint(0, 10, (args.num_samples,), dtype=torch.long, device=device)

    tokens_seq = integrate_flow_snapshots(model, args.num_samples, args.steps, device, num_snapshots=6, y=labels)  # (T,B,N)

    # Convert each token snapshot to grayscale images: list of (B,1,H,W)
    imgs_list = [tokens_to_grayscale(tokens_t) for tokens_t in tokens_seq]
    imgs_tb = torch.stack(imgs_list, dim=0)  # (T, B, 1, H, W)

    # Arrange order so that grid rows are times (1/8..8/8) and columns are samples (B)
    imgs_ordered = imgs_tb.reshape(-1, *imgs_tb.shape[2:])  # (T*B, 1, H, W)

    # Create an 8x6 grid (rows x cols) by setting nrow=6 (number of columns)
    grid = make_image_grid(imgs_ordered, nrow=args.num_samples)

    # Save PNG grid
    grid_np = (grid.clamp(0, 1).cpu().numpy() * 255).astype("uint8")
    grid_np = grid_np[0]
    mode = "L"

    Image.fromarray(grid_np, mode=mode).save(args.out)
    print(f"Saved 6x{args.num_samples} xt-snapshot grid to {args.out}")

if __name__ == "__main__":
    main()

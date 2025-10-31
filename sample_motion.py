import argparse
import os
from typing import List

import torch
from tqdm.auto import tqdm

from src.dataset import HumanML3DTokenDataset
from src.model import ConditionalTokenFlowVecCond
from src.vqvae import VQVae
from utils import forward_velocity, sample_tokens


def parse_args():
    p = argparse.ArgumentParser(description="Sample motion from conditional TokenFlow and decode with VQ-VAE.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to trained TokenFlow checkpoint")
    p.add_argument("--vqvae-ckpt", type=str, required=True, help="Path to trained VQVAE checkpoint for decoding")
    p.add_argument("--data-root", type=str, default="./data/HumanML3D", help="HumanML3D data root")
    p.add_argument("--tokens-npz", type=str, default="vq_tokens.npz")
    p.add_argument("--clip-npz", type=str, default="clip_text_embeddings.npz")
    p.add_argument("--split", type=str, default="test", choices=["test", "val", "train"], help="Dataset split to read texts from")
    p.add_argument("--out-dir", type=str, default="./samples/motion_joints")
    p.add_argument("--steps", type=int, default=200, help="ODE integration steps")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="Optional cap on number of sequences")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def build_model_from_ckpt(ckpt: dict, device: torch.device) -> ConditionalTokenFlowVecCond:
    args = ckpt.get("args", {}) or {}
    num_tokens = int(args.get("num_tokens"))
    vocab_size = int(args.get("vocab_size"))
    cond_dim = int(args.get("cond_dim"))
    model = ConditionalTokenFlowVecCond(
        num_tokens=num_tokens,
        vocab_size=vocab_size,
        d_model=int(args.get("d_model", 512)),
        time_embed_dim=int(args.get("d_model", 512)),
        nhead=int(args.get("nhead", 8)),
        num_layers=int(args.get("layers", 12)),
        dim_feedforward=int(args.get("ffn_dim", 1024)),
        dropout=float(args.get("dropout", 0.1)),
        cond_dim=cond_dim,
        cond_len=int(args.get("cond_len", 4)),
    ).to(device)
    return model


@torch.no_grad()
def integrate_flow_final(model: ConditionalTokenFlowVecCond,
                         cond: torch.Tensor,
                         steps: int,
                         device: torch.device,
                         t_min: float = 1e-4) -> torch.Tensor:
    """
    Integrate TokenFlow ODE forward and return final tokens xt at t=1.
    cond: (B, D)
    returns: tokens (B, N) in [0..K]
    """
    model.eval()
    B = cond.shape[0]
    N = model.num_tokens
    C = model.vocab_size

    pxt = torch.zeros((B, N, C), device=device)
    pxt[:, :, 0] = 1.0
    xt = sample_tokens(pxt)

    dt = 1.0 / steps
    t = t_min * torch.ones(B, device=device)

    for _ in range(steps):
        pt = pxt + dt * forward_velocity(model, xt, t, pxt, y=cond)
        xt = sample_tokens(pt)
        pxt = torch.nn.functional.one_hot(xt, num_classes=C).to(pt.dtype)
        t = torch.clamp(t + dt, max=1.0)

    return xt


def load_vqvae_from_ckpt(ckpt_path: str, device: torch.device) -> VQVae:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = ckpt.get("args", {})
    model = VQVae(
        nfeats=263,
        quantizer=args.get("quantizer", "ema_reset"),
        code_num=int(args.get("code_num", 512)),
        code_dim=int(args.get("code_dim", 512)),
        output_emb_width=int(args.get("code_dim", 512)),
        down_t=int(args.get("down_t", 3)),
        stride_t=int(args.get("stride_t", 2)),
        width=int(args.get("width", 512)),
        depth=int(args.get("depth", 3)),
        dilation_growth_rate=int(args.get("dilation_growth_rate", 3)),
        norm=args.get("norm", None),
        activation=args.get("activation", "relu"),
    ).to(device)
    model.load_state_dict(ckpt.get("model", ckpt), strict=True)
    model.eval()
    return model


def main():
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # Load TokenFlow
    flow_ckpt = torch.load(args.ckpt, map_location=device)
    flow_model = build_model_from_ckpt(flow_ckpt, device)
    flow_model.load_state_dict(flow_ckpt["model"])
    print(f"Loaded flow checkpoint: epoch={flow_ckpt.get('epoch')}, val_loss={flow_ckpt.get('val_loss')}")

    # Load VQ-VAE for decoding
    vqvae = load_vqvae_from_ckpt(args.vqvae_ckpt, device)

    # Dataset for conditions
    ds = HumanML3DTokenDataset(
        data_root=args.data_root,
        split=args.split,
        tokens_npz_name=args.tokens_npz,
        clip_npz_name=args.clip_npz,
    )
    names: List[str] = ds.names
    total = len(ds)
    if args.limit is not None:
        total = min(total, int(args.limit))
    print(f"Sampling {total} sequences from split='{args.split}'")

    # Iterate in batches over the first `total` items
    bs = args.batch_size
    for start in tqdm(range(0, total, bs)):
        end = min(start + bs, total)
        batch_idx = list(range(start, end))
        batch = [ds[i] for i in batch_idx]
        # p0, p1, tokens, cond
        cond = torch.stack([b[3] for b in batch], dim=0).to(device)  # (B, D)

        # Integrate to final tokens
        xt = integrate_flow_final(flow_model, cond, steps=args.steps, device=device)  # (B, N)
        # Map to code indices [0..K-1]
        z_idx = torch.clamp(xt.to(torch.long) - 1, min=0)

        # Decode each to feature vectors (T, 263) and save
        for i_in_batch, idx in enumerate(batch_idx):
            name = names[idx]
            zi = z_idx[i_in_batch].detach().cpu()
            joints = vqvae.decode(zi.to(device)).detach().cpu().numpy()[0]  # (T, 263)
            out_path = os.path.join(args.out_dir, f"{name}.npy")
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            import numpy as np
            np.save(out_path, joints)

    print(f"Saved decoded joints to {args.out_dir}")


if __name__ == "__main__":
    main()

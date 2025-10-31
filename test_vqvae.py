import argparse
import os
from typing import Optional

import numpy as np
import torch

from src.vqvae import VQVae
from src.motion_process import recover_from_ric, process_file

def load_vqvae_from_ckpt(ckpt_path: str, device: torch.device) -> VQVae:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = ckpt.get("args", {}) or {}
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
    sd = ckpt.get("model", ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model

def parse_args():
    p = argparse.ArgumentParser(description="VQ-VAE reconstruction and error report from joints")
    p.add_argument("--ckpt", type=str, default='./checkpoints/vqvae/vqvae.pt', help="Path to trained VQVAE checkpoint")
    p.add_argument("--joints", type=str, default='./data/HumanML3D/new_joint_vecs/000009.npy', help="Path to joints npy (T,22,3)")
    p.add_argument("--data-root", type=str, default="./data/HumanML3D", help="Dataset root for stats and skeleton")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae = load_vqvae_from_ckpt(args.ckpt, device)

    mean_path = os.path.join(args.data_root, "Mean.npy")
    std_path = os.path.join(args.data_root, "Std.npy")
    mean = np.load(mean_path).astype(np.float32).reshape(-1)
    std = np.load(std_path).astype(np.float32).reshape(-1)

    def normalize(features: torch.Tensor) -> torch.Tensor:
        return (features - mean) / std

    def denormalize(features: torch.Tensor) -> torch.Tensor:
        return features * std + mean

    def feats2joints(features):
        features = features * std + mean
        return recover_from_ric(features, joints_num=22)

    def joints2feats(joints: torch.Tensor) -> torch.Tensor:
        features = process_file(joints, 0.002)[0]
        return features

    # Load original joints and convert to model features
    joints_ref = np.load(args.joints)
    #feats = datamodule.joints2feats(joints_ref)            # (T, nfeats)
    features=normalize(joints_ref)                  # normalized features (or identity)
    features= torch.tensor(features).float().to(device).unsqueeze(0)

    with torch.no_grad():
        code_idx, _ = vae.encode(features)                
        features_rec = vae.decode(code_idx)            

    with torch.no_grad():
        feats_rec = features_rec.squeeze(0).detach().cpu().numpy()  # (T_rec, C)
        feats_rec_denorm = feats_rec * std + mean                   # numpy denorm
        feats_rec_denorm_t = torch.from_numpy(feats_rec_denorm).float().unsqueeze(0)  # (1, T_rec, C)
        joints_rec_b = recover_from_ric(feats_rec_denorm_t, joints_num=22)  # (1, T_rec, 22, 3)
        joints_rec = joints_rec_b.squeeze(0).cpu()

    # Also recover joints from the input normalized features for GT comparison
    with torch.no_grad():
        feats_ref = features.squeeze(0).detach().cpu().numpy()      # (T_ref, C) normalized
        feats_ref_denorm = feats_ref * std + mean
        feats_ref_denorm_t = torch.from_numpy(feats_ref_denorm).float().unsqueeze(0)
        joints_ref_b = recover_from_ric(feats_ref_denorm_t, joints_num=22)
        joints_ref_t = joints_ref_b.squeeze(0).cpu()

    # Align lengths for joints metrics
    T_ref = joints_ref_t.shape[0]
    T_rec = joints_rec.shape[0]
    T = min(T_ref, T_rec)
    joints_ref_c = joints_ref_t[:T]
    joints_rec_c = joints_rec[:T]

    # Compute errors in joint space
    mse_joints = torch.mean((joints_rec_c - joints_ref_c) ** 2).item()
    rmse_joints = float(np.sqrt(mse_joints))

    # Report feature-space MSE on normalized features (aligned)
    feats_ref_t = torch.from_numpy(feats_ref).float()
    feats_rec_t = torch.from_numpy(feats_rec).float()
    T_feat = min(feats_ref_t.shape[0], feats_rec_t.shape[0])
    feats_ref_c = feats_ref_t[:T_feat]
    feats_rec_c = feats_rec_t[:T_feat]
    mse_feats = torch.mean((feats_rec_c - feats_ref_c) ** 2).item()
    rmse_feats = float(np.sqrt(mse_feats))

    # Save joints outputs
    os.makedirs('./samples', exist_ok=True)
    base = os.path.splitext(os.path.basename(args.joints))[0]
    out_gt = os.path.join('./samples', f'{base}_gt_joints.npy')
    out_rec = os.path.join('./samples', f'{base}_rec_joints.npy')
    np.save(out_gt, joints_ref_t.numpy())
    np.save(out_rec, joints_rec.numpy())

    print("VQ-VAE Reconstruction Results")
    print(f"  joints/features file : {args.joints}")
    if args.ckpt:
        print(f"  loaded VAE checkpoint: {args.ckpt}")
    print(f"  device               : {device}")
    print(f"  time steps (ref/rec) : {T_ref}/{T_rec} (aligned {T})")
    print(f"  MSE  (joints space)  : {mse_joints:.6f}")
    print(f"  RMSE (joints space)  : {rmse_joints:.6f}")
    print(f"  MSE  (feature space) : {mse_feats:.6f} (normalized)")
    print(f"  RMSE (feature space) : {rmse_feats:.6f} (normalized)")
    print(f"  saved GT joints      : {out_gt}")
    print(f"  saved REC joints     : {out_rec}")


if __name__ == "__main__":
    main()

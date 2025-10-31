import argparse
import os
from typing import Optional

import numpy as np
import torch

from src.vqvae import VQVae
from src.motion_process import recover_from_ric, process_file
from src import paramUtil as param_util
from src.skeleton import Skeleton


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


class SimpleDataModule:
    """Minimal adapter providing joints<->features and normalization.

    - joints2feats: uses src.motion_process.process_file (Text2Motion settings)
    - feats2joints: optionally de-normalizes then calls recover_from_ric
    - normalize/denormalize: Mean.npy/Std.npy under data_root if present
    """

    def __init__(self, data_root: str, njoints: int = 22, nfeats: int = 263) -> None:
        self.njoints = njoints
        self.nfeats = nfeats
        self.hparams = type("HParams", (), {})()
        self.hparams.data_root = data_root

        # Load Mean/Std if available
        mean_path = os.path.join(data_root, "Mean.npy")
        std_path = os.path.join(data_root, "Std.npy")
        if os.path.isfile(mean_path) and os.path.isfile(std_path):
            self.hparams.mean = np.load(mean_path).astype(np.float32).reshape(-1)
            self.hparams.std = np.load(std_path).astype(np.float32).reshape(-1)
            # guard
            self.hparams.std[self.hparams.std == 0] = 1.0
        else:
            # Fallback to identity normalization
            self.hparams.mean = np.zeros((self.nfeats,), dtype=np.float32)
            self.hparams.std = np.ones((self.nfeats,), dtype=np.float32)

        # Configure motion_process globals for Text2Motion (HumanML3D)
        # These are used by process_file via module-level variables.
        self._init_motion_process_globals()

    def _init_motion_process_globals(self) -> None:
        # Global settings for HumanML3D (Text2Motion)
        # Lower legs
        import src.motion_process as mp
        mp.l_idx1, mp.l_idx2 = 5, 8
        # Right/Left foot
        mp.fid_r, mp.fid_l = [8, 11], [7, 10]
        # Face direction, r_hip, l_hip, sdr_r, sdr_l
        mp.face_joint_indx = [2, 1, 17, 16]
        # Raw offsets and kinematic chain
        mp.n_raw_offsets = torch.from_numpy(param_util.t2m_raw_offsets)
        mp.kinematic_chain = param_util.t2m_kinematic_chain

        # Determine tgt_offsets from an example joints file under data_root
        ex = self._load_example_joints()
        skel = Skeleton(mp.n_raw_offsets, mp.kinematic_chain, 'cpu')
        mp.tgt_offsets = skel.get_offsets_joints(ex[0])

    def _load_example_joints(self) -> torch.Tensor:
        # Prefer HumanML3D 'joints/000021.npy'; fallback to first file
        joints_dir_candidates = [
            os.path.join(self.hparams.data_root, 'joints'),
            os.path.join(self.hparams.data_root, 'new_joints'),
        ]
        example_path: Optional[str] = None
        for d in joints_dir_candidates:
            if os.path.isdir(d):
                cand = os.path.join(d, '000021.npy')
                if os.path.isfile(cand):
                    example_path = cand
                    break
                # fallback: pick first .npy
                files = [f for f in os.listdir(d) if f.endswith('.npy')]
                if files:
                    example_path = os.path.join(d, files[0])
                    break
        if example_path is None:
            raise FileNotFoundError("Could not locate example joints under data_root 'joints' or 'new_joints'.")
        arr = np.load(example_path)
        arr = arr.reshape(len(arr), -1, 3)
        return torch.from_numpy(arr.astype(np.float32))

    # Normalization helpers
    def normalize(self, features: torch.Tensor) -> torch.Tensor:
        mean = self.hparams.mean
        std = self.hparams.std
        return (features - mean) / std

    def denormalize(self, features: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.hparams.mean)
        std = torch.tensor(self.hparams.std)
        return features * std + mean

    def feats2joints(self, features):
        mean = torch.tensor(self.hparams.mean).to(features)
        std = torch.tensor(self.hparams.std).to(features)
        features = features * std + mean
        return recover_from_ric(features, self.njoints)

    def joints2feats(self, joints: torch.Tensor) -> torch.Tensor:
        example_data = np.load(os.path.join(self.hparams.data_root, 'new_joints', '000021.npy'))
        example_data = example_data.reshape(len(example_data), -1, 3)
        example_data = torch.from_numpy(example_data)
        features = process_file(joints, 0.002)[0]
        return features


def ensure_joints_tensor(path: str, device: torch.device) -> torch.Tensor:
    arr = np.load(path)
    return arr


def parse_args():
    p = argparse.ArgumentParser(description="VQ-VAE reconstruction and error report from joints")
    p.add_argument("--ckpt", type=str, default='./checkpoints/vqvae/vqvae.pt', help="Path to trained VQVAE checkpoint")
    p.add_argument("--joints", type=str, default='./data/HumanML3D/new_joint_vecs/M010223.npy', help="Path to joints npy (T,22,3)")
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
    joints_ref = ensure_joints_tensor(args.joints, device)[:100,:]  # (T, 22, 3)
    #feats = datamodule.joints2feats(joints_ref)            # (T, nfeats)
    feats=joints_ref
    feats_n = datamodule.normalize(feats)                  # normalized features (or identity)
    feats_n = torch.tensor(feats_n,dtype=torch.float32).to(device)
    # Batch dimension for VAE
    feats_b = feats_n.unsqueeze(0).to(device)  # (1, T, nfeats)
    joints_ref=torch.tensor(joints_ref).float().to(device)
    # Encode to discrete codes and decode back
    with torch.no_grad():
        out,_,_=vae(feats_b)
        d=torch.mean(feats_b-out)
        code_idx, _ = vae.encode(feats_b)                 # (1, Lz)
        feats_rec_b = vae.decode(code_idx)             # (1, T_rec, nfeats)

    feats_rec = feats_rec_b[0]

    # Map reconstructed features back to joints for error in joint space
    with torch.no_grad():
        joints_rec_b = datamodule.feats2joints(feats_rec.unsqueeze(0))  # (1, T_rec, 22, 3)
    joints_rec = joints_rec_b  # already squeezed in feats2joints

    # Align lengths
    T_ref = joints_ref.shape[0]
    T_rec = joints_rec.shape[0]
    T = min(T_ref, T_rec)
    joints_ref_c = joints_ref[:T]
    joints_rec_c = joints_rec[:T]

    # Compute errors in joint space
    mse_joints = torch.mean((joints_rec_c - joints_ref_c) ** 2).item()
    rmse_joints = float(np.sqrt(mse_joints))

    # Report feature-space MSE on normalized features (aligned)
    T_feat = min(feats_n.shape[0], feats_rec.shape[0])
    feats_ref_c = feats_n[:T_feat]
    feats_rec_c = feats_rec[:T_feat]
    mse_feats = torch.mean((feats_rec_c - feats_ref_c) ** 2).item()
    rmse_feats = float(np.sqrt(mse_feats))

    print("VQ-VAE Reconstruction Results")
    print(f"  joints file          : {args.joints}")
    if args.ckpt:
        print(f"  loaded VAE checkpoint: {args.ckpt}")
    print(f"  device               : {device}")
    print(f"  time steps (ref/rec) : {T_ref}/{T_rec} (aligned {T})")
    print(f"  MSE  (joints space)  : {mse_joints:.6f}")
    print(f"  RMSE (joints space)  : {rmse_joints:.6f}")
    print(f"  MSE  (feature space) : {mse_feats:.6f} (normalized)")
    print(f"  RMSE (feature space) : {rmse_feats:.6f} (normalized)")


if __name__ == "__main__":
    main()

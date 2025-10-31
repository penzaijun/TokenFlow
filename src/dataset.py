from typing import Tuple, Union, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import torch.nn.functional as F
import os
import numpy as np


class QuantizedMNIST(Dataset):
    """
    MNIST with 10-level quantization per pixel and flattened 1D tokens.
    Output (X0, X1) where shapes are (N, 11).
    """
    def __init__(self, root: str, train: bool = True, download: bool = True,
                 image_size: Union[int, Tuple[int, int]] = 28,
                 return_label: bool = False):
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = tuple(image_size)

        transform = transforms.Compose([
            transforms.Resize(self.image_size, interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])

        self.ds = datasets.MNIST(
            root=root,
            train=train,
            download=download,
            transform=transform,
        )
        self.return_label = return_label

    @staticmethod
    def quantize(x: torch.Tensor) -> torch.Tensor:
        q = torch.clamp((x * 10.0).floor(), min=0, max=9).to(torch.long)
        return q
    
    @staticmethod
    def dequantize(q: torch.Tensor) -> torch.Tensor:
        x = (q.to(torch.float32) + 0.5) / 10.0
        x = torch.clamp(x, 0, 1)
        return x

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx: int):
        img, label = self.ds[idx]  # img: (1, H, W)
        q = self.quantize(img)  # (1, H, W)
        tokens = q.view(-1) + 1  # (H*W,)
        p1 = F.one_hot(tokens, num_classes=11).to(torch.float32)  # (H*W, 11)
        p0 = torch.zeros_like(p1)
        p0[:, 0] = 1.0
        if self.return_label:
            return p0, p1, tokens, label
        else:
            return p0, p1, tokens


def mnist_loaders(data_root: str, batch_size: int, num_workers: int = 2,
                  image_size: Union[int, Tuple[int, int]] = 28,
                  return_label: bool = False) -> Tuple[DataLoader, DataLoader]:
    train_set = QuantizedMNIST(root=data_root, train=True, download=True, image_size=image_size, return_label=return_label)
    test_set = QuantizedMNIST(root=data_root, train=False, download=True, image_size=image_size, return_label=return_label)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True,persistent_workers=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,persistent_workers=True
    )
    return train_loader, test_loader


class HumanML3DVQVAEDataset(Dataset):
    """
    HumanML3D joint sequences for VQVAE training.
    Input shape (T, 263), output tensor (T, 263).
    """

    def __init__(
        self,
        data_root: str = "./data/HumanML3D",
        split: str = "train",  # one of train/val/test
        npz_name: str = "preprocessed_joints.npz",
        max_len: Optional[int] = None,
        segment_len: Optional[int] = None,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.normalize = normalize

        split_file = os.path.join(data_root, f"{split}.txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f"Split file not found: {split_file}")
        with open(split_file, "r", encoding="utf-8") as f:
            self.names: List[str] = [ln.strip() for ln in f if ln.strip()]

        self.npz_path = os.path.join(data_root, npz_name)
        if not os.path.isfile(self.npz_path):
            raise FileNotFoundError(f"Preprocessed NPZ not found: {self.npz_path}. Run preprocess_humanml3d().")

        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        if self.normalize:
            mean_path = os.path.join(data_root, "Mean.npy")
            std_path = os.path.join(data_root, "Std.npy")
            if os.path.isfile(mean_path) and os.path.isfile(std_path):
                self.mean = np.load(mean_path).astype(np.float32).reshape(-1)
                self.std = np.load(std_path).astype(np.float32).reshape(-1)
                self.std[self.std == 0] = 1.0
            else:
                self.normalize = False

        self.max_len = max_len
        self.segment_len = segment_len

        self._npz = np.load(self.npz_path, allow_pickle=False)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> torch.Tensor:
        name = self.names[idx]
        if name not in self._npz:
            raise KeyError(f"Sequence {name} not found in {self.npz_path}")
        arr = self._npz[name]  # (T, 263)
        if self.max_len is not None and arr.shape[0] > self.max_len:
            arr = arr[: self.max_len]
        if self.normalize and self.mean is not None and self.std is not None:
            arr = (arr - self.mean) / self.std
        if self.segment_len is not None:
            L = int(self.segment_len)
            T = arr.shape[0]
            if T >= L:
                s = np.random.randint(0, T - L + 1)
                arr = arr[s : s + L]
            else:
                pad = np.repeat(arr[-1:, :], L - T, axis=0)
                arr = np.concatenate([arr, pad], axis=0)
        x = torch.from_numpy(arr.astype(np.float32))  # (T, 263)
        return x


def humanml3d_vqvae_loaders(
    data_root: str,
    batch_size: int,
    num_workers: int = 4,
    npz_name: str = "preprocessed_joints.npz",
    max_len: Optional[int] = None,
    segment_len: Optional[int] = None,
    normalize: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    train_set = HumanML3DVQVAEDataset(
        data_root=data_root,
        split="train",
        npz_name=npz_name,
        max_len=max_len,
        segment_len=segment_len,
        normalize=normalize,
    )
    val_set = HumanML3DVQVAEDataset(
        data_root=data_root,
        split="val",
        npz_name=npz_name,
        max_len=max_len,
        segment_len=segment_len,
        normalize=normalize,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        drop_last=True,
        collate_fn=lambda batch: torch.stack(batch, dim=0),  # (B, T, 263)
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        drop_last=False,
        collate_fn=lambda batch: torch.stack(batch, dim=0),
    )
    return train_loader, val_loader

class HumanML3DTokenDataset(Dataset):
    """
    HumanML3D token dataset: tokens shape (T,), cond shape (D,).
    Output (p0, p1, tokens, cond) where p0/p1 are (T, K+1).
    """
    def __init__(
        self,
        data_root: str = './data/HumanML3D',
        split: str = 'train',
        tokens_npz_name: str = 'vq_tokens.npz',
        clip_npz_name: str = 'clip_text_embeddings.npz',
        segment_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.split = split

        split_file = os.path.join(data_root, f'{split}.txt')
        if not os.path.isfile(split_file):
            raise FileNotFoundError(f'Split file not found: {split_file}')
        with open(split_file, 'r', encoding='utf-8') as f:
            names = [ln.strip() for ln in f if ln.strip()]

        self.tokens_npz_path = os.path.join(data_root, tokens_npz_name)
        self.clip_npz_path = os.path.join(data_root, clip_npz_name)
        if not os.path.isfile(self.tokens_npz_path):
            raise FileNotFoundError(f'Tokens NPZ not found: {self.tokens_npz_path}')
        if not os.path.isfile(self.clip_npz_path):
            raise FileNotFoundError(f'CLIP NPZ not found: {self.clip_npz_path}')

        self.tokens_npz = np.load(self.tokens_npz_path, allow_pickle=False)
        self.clip_npz = np.load(self.clip_npz_path, allow_pickle=False)

        self.code_num = int(self.tokens_npz.get('code_num', 0)) or None
        self.names = [n for n in names if (n in self.tokens_npz) and (n in self.clip_npz)]
        if not self.names:
            raise RuntimeError('No overlapping names between split list and NPZ files.')
        self.segment_len = segment_len
        if self.code_num is None:
            sample = self.tokens_npz[self.names[0]]
            self.code_num = int(sample.max()) + 1
        self.num_classes = int(self.code_num) + 1

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        tok = self.tokens_npz[name].astype(np.int64)  # (T,)
        if self.segment_len is not None:
            L = int(self.segment_len)
            T = tok.shape[0]
            if T >= L:
                s = np.random.randint(0, T - L + 1)
                tok = tok[s : s + L]
            else:
                pad = np.repeat(tok[-1:], L - T, axis=0)
                tok = np.concatenate([tok, pad], axis=0)
        tokens = torch.from_numpy(tok) + 1  # (T,)
        tokens[tokens == 513] = 0
        p1 = F.one_hot(tokens, num_classes=self.num_classes).to(torch.float32)
        p0 = torch.zeros_like(p1)
        p0[:, 0] = 1.0

        cond_np = self.clip_npz[name].astype(np.float32)  # (N_sent, D)
        if cond_np.ndim == 1:
            cond_np = cond_np[None, :]
        cond = torch.from_numpy(cond_np.mean(axis=0))  # (D,)
        return p0, p1, tokens, cond


def humanml3d_token_loaders(
    data_root: str,
    batch_size: int,
    num_workers: int = 4,
    tokens_npz_name: str = 'vq_tokens.npz',
    clip_npz_name: str = 'clip_text_embeddings.npz',
    segment_len: Optional[int] = None,
):
    train_set = HumanML3DTokenDataset(
        data_root=data_root,
        split='train',
        tokens_npz_name=tokens_npz_name,
        clip_npz_name=clip_npz_name,
        segment_len=segment_len,
    )
    val_set = HumanML3DTokenDataset(
        data_root=data_root,
        split='val',
        tokens_npz_name=tokens_npz_name,
        clip_npz_name=clip_npz_name,
        segment_len=segment_len,
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader

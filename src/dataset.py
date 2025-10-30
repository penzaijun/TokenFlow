from typing import Tuple, Union

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import torch.nn.functional as F


class QuantizedMNIST(Dataset):
    """
    MNIST with 10-level quantization per pixel and flattened 1D tokens.
    Output is a pair of probability distributions (X0, X1):
      - X1: (N, 11) one-hot with an added special class 0 = "not generated";
            actual pixel levels 0..9 are mapped to classes 1..10 respectively.
      - X0: (N, 11) initial distribution with all mass on class 0 ("not generated").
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
        img, label = self.ds[idx]  # img: (1, H, W) in [0,1]
        q = self.quantize(img)  # (1, H, W) longs in {0..9}
        tokens = q.view(-1) + 1  # (H*W,)
        # Map levels 0..9 -> classes 1..10; class 0 reserved for "not generated"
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

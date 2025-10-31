import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary
from tqdm.auto import tqdm

from src.dataset import humanml3d_vqvae_loaders
from src.vqvae import VQVae


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="vqvae")
    p.add_argument("--data-root", type=str, default="./data/HumanML3D")
    p.add_argument("--save-dir", type=str, default="./checkpoints")
    p.add_argument("--log-dir", type=str, default="./runs")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-len", type=int, default=None, help="optional cap on sequence length")
    p.add_argument("--segment-len", type=int, default=None, help="fixed-length random segment for training")
    p.add_argument("--code-num", type=int, default=512)
    p.add_argument("--code-dim", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--down-t", type=int, default=3)
    p.add_argument("--stride-t", type=int, default=2)
    p.add_argument("--dilation-growth-rate", type=int, default=3)
    p.add_argument("--quantizer", type=str, default="ema_reset", choices=["ema_reset", "ema", "reset"])
    p.add_argument("--norm", type=str, default=None, choices=[None, "LN", "GN", "BN"],
                   help="normalization type inside residual blocks")
    p.add_argument("--activation", type=str, default="relu", choices=["relu", "silu", "gelu"])
    return p.parse_args()


@torch.no_grad()
def evaluate(model: VQVae, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_sum = 0.0
    count = 0
    for batch in loader:
        x = batch.to(device)
        x_out, loss_q, _ = model(x)
        bs = x.shape[0]
        loss_recon = nn.functional.l1_loss(x_out, x)
        loss = loss_recon + loss_q
        loss_sum += loss.item()
        count += 1
    return loss_sum / max(1, count)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = humanml3d_vqvae_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_len=args.max_len,
        segment_len=args.segment_len,
        normalize=False,
    )

    # inputs (B, T, 263)
    model = VQVae(
        nfeats=263,
        quantizer=args.quantizer,
        code_num=args.code_num,
        code_dim=args.code_dim,
        output_emb_width=args.code_dim,
        down_t=args.down_t,
        stride_t=args.stride_t,
        width=args.width,
        depth=args.depth,
        dilation_growth_rate=args.dilation_growth_rate,
        norm=args.norm,
        activation=args.activation,
    ).to(device)

    summary(model, input_data=(torch.zeros(1, 200, 263).to(device),))
    
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")

    args.save_dir = os.path.join(args.save_dir, args.name)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, args.name))

    for epoch in tqdm(range(1, args.epochs + 1)):
        model.train()
        epoch_loss_sum = 0.0
        epoch_seen = 0
        epoch_bar = tqdm(train_loader)
        for batch in epoch_bar:
            x = batch.to(device)
            x_out, loss_q, perplexity = model(x)

            loss_recon = nn.functional.l1_loss(x_out, x)

            loss = loss_recon + loss_q

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1000)
            opt.step()

            epoch_loss_sum += loss.item()
            epoch_seen += 1
            epoch_bar.set_postfix(train_loss=f"{epoch_loss_sum / max(1, epoch_seen):.6f}")

        scheduler.step()
        train_loss = epoch_loss_sum / max(1, epoch_seen)
        val_loss = evaluate(model, val_loader, device)

        print(f"\nEpoch{epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        writer.add_scalar("epoch/train_loss", train_loss, epoch)
        writer.add_scalar("epoch/val_loss", val_loss, epoch)
        writer.add_scalar("epoch/lr", scheduler.get_last_lr()[0], epoch)
        writer.flush()

        ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch}.pt")
        torch.save({
            "model": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "val_loss": val_loss,
        }, ckpt_path)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(args.save_dir, "best.pt")
            torch.save({
                "model": model.state_dict(),
                "args": vars(args),
                "epoch": epoch,
                "val_loss": val_loss,
            }, best_path)
            print(f"Saved best checkpoint to {best_path}")

    writer.close()


if __name__ == "__main__":
    args = parse_args()
    train(args)

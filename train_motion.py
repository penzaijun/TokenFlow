import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary
from tqdm.auto import tqdm

from src.dataset import humanml3d_token_loaders
from src.model import ConditionalTokenFlowVecCond
from utils import sample_tokens_from_interpolant


def parse_args():
    p = argparse.ArgumentParser(description="Train conditional TokenFlow on HumanML3D VQ tokens with CLIP text conditioning.")
    p.add_argument("--name", type=str, default="motion_tokenflow")
    p.add_argument("--data-root", type=str, default="./data/HumanML3D")
    p.add_argument("--tokens-npz", type=str, default="vq_tokens.npz")
    p.add_argument("--clip-npz", type=str, default="clip_text_embeddings.npz")
    p.add_argument("--save-dir", type=str, default="./checkpoints")
    p.add_argument("--log-dir", type=str, default="./runs")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)

    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--ffn-dim", dest="ffn_dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--cond-len", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def evaluate(model: ConditionalTokenFlowVecCond, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_sum = 0.0
    count = 0
    for batch in loader:
        x0, x1, tokens, cond = batch
        x0 = x0.to(device)
        x1 = x1.to(device)
        tokens = tokens.to(device)
        cond = cond.to(device)
        B = x1.shape[0]
        t = torch.rand(B, device=device)
        xt = sample_tokens_from_interpolant(x0, x1, t)
        logits = model(xt, t, cond)
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), tokens)
        loss_sum += loss.item()
        count += 1
    return loss_sum / max(1, count)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = humanml3d_token_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tokens_npz_name=args.tokens_npz,
        clip_npz_name=args.clip_npz,
    )

    # Probe one batch to determine shapes
    probe = next(iter(train_loader))
    p0, p1, tokens, cond = probe
    num_tokens = int(tokens.shape[1])
    vocab_size = int(p1.shape[-1])
    cond_dim = int(cond.shape[-1])
    print(f"num_tokens={num_tokens}, vocab_size={vocab_size}, cond_dim={cond_dim}")

    model = ConditionalTokenFlowVecCond(
        num_tokens=num_tokens,
        vocab_size=vocab_size,
        d_model=args.d_model,
        time_embed_dim=args.d_model,
        nhead=args.nhead,
        num_layers=args.layers,
        dim_feedforward=args.ffn_dim,
        dropout=args.dropout,
        cond_dim=cond_dim,
        cond_len=args.cond_len,
    ).to(device)

    summary(model, input_data=(
        torch.randint(0, vocab_size, (1, num_tokens), dtype=torch.long).to(device),
        torch.rand(1).to(device),
        torch.randn(1, cond_dim).to(device),
    ))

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
            x0, x1, tokens, cond = batch
            x0 = x0.to(device)
            x1 = x1.to(device)
            tokens = tokens.to(device)
            cond = cond.to(device)

            B = x1.shape[0]
            t = torch.rand(B, device=device)
            xt = sample_tokens_from_interpolant(x0, x1, t)
            logits = model(xt, t, cond)
            loss = nn.functional.cross_entropy(logits.transpose(1, 2), tokens)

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
        if hasattr(scheduler, "get_last_lr"):
            writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)
        writer.flush()

        ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch}.pt")
        torch.save({
            "model": model.state_dict(),
            "args": {
                **vars(args),
                "num_tokens": num_tokens,
                "vocab_size": vocab_size,
                "cond_dim": cond_dim,
            },
            "epoch": epoch,
            "val_loss": val_loss,
        }, ckpt_path)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(args.save_dir, "best.pt")
            torch.save({
                "model": model.state_dict(),
                "args": {
                    **vars(args),
                    "num_tokens": num_tokens,
                    "vocab_size": vocab_size,
                    "cond_dim": cond_dim,
                },
                "epoch": epoch,
                "val_loss": val_loss,
            }, best_path)
            print(f"Saved best checkpoint to {best_path}")

    writer.close()


if __name__ == "__main__":
    args = parse_args()
    train(args)


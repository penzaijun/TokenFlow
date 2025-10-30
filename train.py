import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torchinfo import summary
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from src.dataset import mnist_loaders
from src.model import TokenFlowModel, ConditionalTokenFlowModel
from utils import sample_tokens_from_interpolant

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="mnist_u")
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--save-dir", type=str, default="./checkpoints")
    p.add_argument("--log-dir", type=str, default="./runs", help="TensorBoard log directory")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--image-size", type=int, default=28, help="Target MNIST resolution (square), e.g., 28, 32, 64")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--ffn-dim", dest="ffn_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0)
    p.add_argument("--conditional", action="store_true", help="Enable class-conditional training on MNIST")
    return p.parse_args()

def evaluate(model, loader: DataLoader, device: torch.device, conditional: bool = False) -> float:
    model.eval()
    loss_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            if conditional:
                x0, x1, tokens, labels = batch
                labels = labels.to(device)
            else:
                x0, x1, tokens = batch
            x0 = x0.to(device)
            x1 = x1.to(device)
            tokens = tokens.to(device)
            B = x1.shape[0]
            t = torch.rand(B, device=device)
            x_tokens = sample_tokens_from_interpolant(x0, x1, t)
            if conditional:
                p1_logits_pred = model(x_tokens, t, labels)
            else:
                p1_logits_pred = model(x_tokens, t)
            loss = nn.functional.cross_entropy(p1_logits_pred.transpose(1, 2),tokens)
            loss_sum += loss.item()
            count += 1
    return loss_sum / max(1, count)


def train(args):
    args.conditional=True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = mnist_loaders(args.data_root, args.batch_size, args.num_workers,
                                              image_size=args.image_size,
                                              return_label=args.conditional)

    num_tokens = args.image_size * args.image_size
    if args.conditional:
        model = ConditionalTokenFlowModel(
            num_tokens=num_tokens,
            vocab_size=11,
            d_model=args.d_model,
            time_embed_dim=args.d_model,
            nhead=args.nhead,
            num_layers=args.layers,
            dim_feedforward=args.ffn_dim,
            dropout=args.dropout,
            cond_vocab_size=10,
            cond_len=4,
        ).to(device)
    else:
        model = TokenFlowModel(
            num_tokens=num_tokens,
            vocab_size=11,
            d_model=args.d_model,
            time_embed_dim=args.d_model,
            nhead=args.nhead,
            num_layers=args.layers,
            dim_feedforward=args.ffn_dim,
            dropout=args.dropout,
        ).to(device)

    if args.conditional:
        summary(model, input_data=(
            torch.randint(0,10,(1,num_tokens),dtype=torch.long).to(device),
            torch.rand(1).to(device),
            torch.randint(0,10,(1,),dtype=torch.long).to(device)
        ))
    else:
        summary(model, input_data=(
            torch.randint(0,10,(1,num_tokens),dtype=torch.long).to(device),
            torch.rand(1).to(device)
        ))

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    # Store checkpoints under ./checkpoint/<args.name>
    args.save_dir = os.path.join("./checkpoint", args.name)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.log_dir,args.name))

    for epoch in tqdm(range(1, args.epochs + 1)):
        model.train()
        epoch_loss_sum = 0.0
        epoch_seen = 0
        epoch_bar = tqdm(train_loader)
        for batch in epoch_bar:
            if args.conditional:
                x0, x1, tokens, labels = batch
                labels = labels.to(device)
            else:
                x0, x1, tokens = batch
            x0 = x0.to(device)
            x1 = x1.to(device)
            tokens = tokens.to(device)
            B = x1.shape[0]
            t = torch.rand(B, device=device)
            xt = sample_tokens_from_interpolant(x0, x1, t)
            if args.conditional:
                p1_logits_pred = model(xt, t, labels)
            else:
                p1_logits_pred = model(xt, t)
            loss = nn.functional.cross_entropy(p1_logits_pred.transpose(1, 2),tokens)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1000)
            opt.step()

            epoch_loss_sum += loss.item() 
            epoch_seen += 1
            epoch_bar.set_postfix(train_loss=f"{epoch_loss_sum / max(1, epoch_seen):.6f}")

        scheduler.step()
        train_loss = epoch_loss_sum / max(1, epoch_seen)
        val_loss = evaluate(model, test_loader, device, conditional=args.conditional)
        
        print(f"\nEpoch{epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        writer.add_scalar("epoch/train_loss", train_loss, epoch)
        writer.add_scalar("epoch/val_loss", val_loss, epoch)
        if hasattr(scheduler, "get_last_lr"):
            lr = scheduler.get_last_lr()[0]
            writer.add_scalar("lr", lr, epoch)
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

    # Close the TensorBoard writer
    writer.close()


if __name__ == "__main__":
    args = parse_args()
    train(args)

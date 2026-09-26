import os
import argparse
import random
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim
from torch.backends import cudnn

from model import FOP
from loss import FOPLoss
from dataset import find_dataset_dir, load_train_features, get_train_val_loaders


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_ce = 0.0
    total_opl = 0.0
    n_batches = 0

    for faces, voices, labels in loader:
        faces = faces.to(device)
        voices = voices.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        [fused, logits], _, _ = model(faces, voices)
        loss, ce_loss, opl_loss, _, _ = criterion(fused, logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_ce += ce_loss.item()
        total_opl += opl_loss.item()
        n_batches += 1

    return (
        total_loss / max(1, n_batches),
        total_ce / max(1, n_batches),
        total_opl / max(1, n_batches),
    )


@torch.no_grad()
def evaluate_val(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for faces, voices, labels in loader:
        faces = faces.to(device)
        voices = voices.to(device)
        labels = labels.to(device)

        [fused, logits], _, _ = model(faces, voices)
        loss, _, _, _, _ = criterion(fused, logits, labels)

        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        total_loss += loss.item() * labels.size(0)

    val_loss = total_loss / max(1, total_samples)
    val_acc = (total_correct / max(1, total_samples)) * 100.0
    return val_loss, val_acc


def run_training(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print(f"[Training] Using device: {device}")

    # Dataset resolution
    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()
    if dataset_dir is None:
        raise FileNotFoundError("Could not find dataset directory. Please specify --dataset_dir")

    print(f"[Training] Dataset directory: {dataset_dir}")
    face_feats, voice_feats, labels, _ = load_train_features(dataset_dir)
    n_classes = len(np.unique(labels))

    train_loader, val_loader = get_train_val_loaders(
        face_feats, voice_feats, labels,
        val_size=args.val_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Initialize FOP model
    model = FOP(
        face_feat_dim=face_feats.shape[1],
        voice_feat_dim=voice_feats.shape[1],
        dim_embed=args.dim_embed,
        n_class=n_classes,
        fusion=args.fusion,
        dropout=args.dropout,
    ).to(device)

    criterion = FOPLoss(alpha=args.alpha).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_ckpt_path = save_dir / "checkpoint_best.pth.tar"

    print(f"[Training] Starting training for {args.epochs} epochs (batch_size={args.batch_size}, lr={args.lr}, alpha={args.alpha})...")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_ce, train_opl = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate_val(model, val_loader, criterion, device)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "args": vars(args),
            }, best_ckpt_path)
        else:
            patience_counter += 1

        if epoch % args.log_interval == 0 or is_best or epoch == args.epochs:
            star = " *" if is_best else ""
            print(
                f"Epoch [{epoch:03d}/{args.epochs:03d}] | "
                f"Train Loss: {train_loss:.4f} (CE: {train_ce:.4f}, OPL: {train_opl:.4f}) | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%{star}"
            )

        if patience_counter >= args.patience:
            print(f"[Training] Early stopping triggered after {epoch} epochs. Best epoch: {best_epoch} with val_loss: {best_val_loss:.4f}")
            break

    print(f"[Training] Complete! Best model saved to: {best_ckpt_path}")
    return str(best_ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Baseline FOP for FLAG 2027")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Root path of dataset")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=100, help="Max number of epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size (OPL needs >= 32)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--alpha", type=float, default=2.0, help="Weight of Orthogonal Projection Loss")
    parser.add_argument("--dim_embed", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--fusion", type=str, default="gated", choices=["gated", "linear"], help="Fusion type")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout probability")
    parser.add_argument("--val_size", type=float, default=0.15, help="Validation split size")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cuda", action="store_true", default=True, help="Use CUDA if available")
    parser.add_argument("--log_interval", type=int, default=5, help="Logging epoch interval")

    args = parser.parse_args()
    run_training(args)

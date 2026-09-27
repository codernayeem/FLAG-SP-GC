import os
import sys
import argparse
from pathlib import Path

# Add current folder to sys.path
sys.path.insert(0, str(Path(__file__).parent))

from dataset import find_dataset_dir
from train import run_training
from infer import run_inference


def main():
    parser = argparse.ArgumentParser(description="End-to-End Baseline FOP Pipeline for FLAG 2027")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Root path of dataset")
    parser.add_argument("--save_dir", type=str, default="baseline_v1/checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--output_dir", type=str, default="baseline_v1/submission", help="Directory to save submission outputs")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--alpha", type=float, default=2.0, help="Orthogonal projection loss weight")
    parser.add_argument("--fusion", type=str, default="gated", choices=["gated", "linear"], help="Fusion type")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--smoke_test", action="store_true", help="Run a quick 3-epoch smoke test")
    parser.add_argument("--skip_train", action="store_true", help="Skip training and use existing checkpoint")
    parser.add_argument("--ckpt", type=str, default=None, help="Existing checkpoint path if skipping training")

    args = parser.parse_args()

    if args.smoke_test:
        print("[Pipeline] Running in SMOKE TEST mode (3 epochs, quick validation)...")
        args.epochs = 3
        args.patience = 5

    # Locate dataset
    if args.dataset_dir is None:
        args.dataset_dir = find_dataset_dir()
    if args.dataset_dir is None:
        print("[Error] Dataset directory could not be located automatically.")
        print("Please provide --dataset_dir pointing to the extracted dataset folder.")
        sys.exit(1)

    print(f"[Pipeline] Using dataset directory: {args.dataset_dir}")

    # Set parameters for train and inference
    args.cuda = True
    args.weight_decay = 1e-4
    args.dim_embed = 128
    args.dropout = 0.5
    args.val_size = 0.15
    args.log_interval = 1 if args.smoke_test else 5

    # Step 1: Train
    if not args.skip_train:
        print("\n" + "=" * 60)
        print(" STEP 1: TRAINING BASELINE FOP MODEL")
        print("=" * 60)
        ckpt_path = run_training(args)
    else:
        if args.ckpt is None:
            ckpt_path = str(Path(args.save_dir) / "checkpoint_best.pth.tar")
        else:
            ckpt_path = args.ckpt
        print(f"[Pipeline] Skipping training. Using checkpoint: {ckpt_path}")

    # Step 2: Infer & Package Submission
    print("\n" + "=" * 60)
    print(" STEP 2: GENERATING DEV SCORES & SUBMISSION ARCHIVE")
    print("=" * 60)
    args.ckpt = ckpt_path
    zip_path = run_inference(args)

    print("\n" + "=" * 60)
    print(" PIPELINE FINISHED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Model Checkpoint: {ckpt_path}")
    print(f"CodaBench Submission Archive: {zip_path}")
    print("You can submit 'submission.zip' directly to CodaBench Competition 18062.")


if __name__ == "__main__":
    main()

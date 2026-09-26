import os
import argparse
from pathlib import Path
import numpy as np
import torch

from model import FOP
from dataset import find_dataset_dir, load_dev_track
from evaluate import package_submission


def generate_scores_for_track(model, face_feats, voice_feats, pair_ids, device):
    """
    Computes pairwise distance/similarity score for verification pairs.
    Following official computeScore.py:
    score = ||face_embed - voice_embed||_2
    """
    model.eval()
    t_faces = torch.as_tensor(face_feats, dtype=torch.float32).to(device)
    t_voices = torch.as_tensor(voice_feats, dtype=torch.float32).to(device)

    with torch.no_grad():
        face_embeds, voice_embeds = model.get_embeddings(t_faces, t_voices)
        face_embeds = face_embeds.cpu().numpy()
        voice_embeds = voice_embeds.cpu().numpy()

    # Euclidean distance
    distances = np.linalg.norm(face_embeds - voice_embeds, axis=1)
    return distances


def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print(f"[Inference] Using device: {device}")

    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()
    if dataset_dir is None:
        raise FileNotFoundError("Could not find dataset directory. Please specify --dataset_dir")

    print(f"[Inference] Loading checkpoint: {args.ckpt}")
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)

    ckpt_args = checkpoint.get("args", {})
    dim_embed = ckpt_args.get("dim_embed", args.dim_embed)
    fusion = ckpt_args.get("fusion", args.fusion)
    n_class = ckpt_args.get("n_class", 70)

    model = FOP(
        face_feat_dim=4096,
        voice_feat_dim=192,
        dim_embed=dim_embed,
        n_class=n_class,
        fusion=fusion,
    ).to(device)

    state_dict = checkpoint["state_dict"]
    new_state_dict = {}
    for k, v in state_dict.items():
        nk = k.replace("face_branch.fc.", "face_branch.fc1.") \
              .replace("voice_branch.fc.", "voice_branch.fc1.") \
              .replace("fusion.", "fusion_layer.")
        new_state_dict[nk] = v
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    print("[Inference] Model weights successfully loaded.")

    output_dir = Path(args.output_dir)
    (output_dir / "no_gender").mkdir(parents=True, exist_ok=True)
    (output_dir / "gender").mkdir(parents=True, exist_ok=True)

    tracks_config = [
        # (track, lang, cond, filename)
        ("no_gender", "English", "heard", "sub_score_v4_English_heard.txt"),
        ("no_gender", "Bangla", "unheard", "sub_score_v4_Bangla_unheard.txt"),
        ("gender", "English", "heard", "sub_score_v4_English_heard.txt"),
        ("gender", "Bangla", "unheard", "sub_score_v4_Bangla_unheard.txt"),
    ]

    for track, lang, cond, fname in tracks_config:
        print(f"\n[Inference] Processing track='{track}', lang='{lang}' ({cond})...")
        pair_ids, face_feats, voice_feats = load_dev_track(dataset_dir, track=track, lang=lang)
        print(f"  + Loaded {len(pair_ids)} pairs.")

        scores = generate_scores_for_track(model, face_feats, voice_feats, pair_ids, device)

        out_path = output_dir / track / fname
        with open(out_path, "w") as f:
            for pid, sc in zip(pair_ids, scores):
                f.write(f"{pid} {sc:.6f}\n")

        print(f"  + Written {len(pair_ids)} score lines to: {out_path}")

    # Package into submission.zip
    zip_path = output_dir / "submission.zip"
    package_submission(output_dir, zip_path)
    print(f"\n[Inference] Done! Ready for CodaBench upload: {zip_path}")
    return str(zip_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate FLAG 2027 Submission Scores")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint (.pth.tar)")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Root path of dataset")
    parser.add_argument("--output_dir", type=str, default="submission_output", help="Directory to save scores")
    parser.add_argument("--dim_embed", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--fusion", type=str, default="gated", help="Fusion type")
    parser.add_argument("--cuda", action="store_true", default=True, help="Use CUDA if available")

    args = parser.parse_args()
    run_inference(args)

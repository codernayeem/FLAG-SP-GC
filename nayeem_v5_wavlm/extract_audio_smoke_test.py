import os
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector


def extract_wavlm_embedding(audio_path, model, feature_extractor, device="cpu"):
    # Load audio
    wav, sr = sf.read(audio_path)
    if len(wav.shape) > 1:
        wav = np.mean(wav, axis=1)  # Mono
    if sr != 16000:
        # Resample if needed via simple linear interpolation or librosa
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Ensure float32
    wav = wav.astype(np.float32)

    # Process through feature extractor
    inputs = feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        outputs = model(input_values)
        embeddings = outputs.embeddings
        embeddings = F.normalize(embeddings, dim=-1)

    return embeddings.squeeze(0).cpu().numpy()


def run_smoke_test():
    print("=" * 60)
    print(" SMOKE TEST: Microsoft WavLM-Base-Plus-SV Audio Encoder")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_id = "microsoft/wavlm-base-plus-sv"
    print(f"Loading {model_id}...")
    t0 = time.time()
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModelForAudioXVector.from_pretrained(model_id).to(device)
    model.eval()
    print(f"Model loaded in {time.time() - t0:.2f}s | Params: {sum(p.numel() for p in model.parameters()):,}")

    # Find 5 voice files from train set
    train_txt = Path("f:/FLAG-SP-GC/dataset/train_set/train_set/train_English.txt")
    root_dir = train_txt.parent

    test_samples = []
    with open(train_txt, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                vpath = root_dir / parts[2]
                if vpath.exists():
                    test_samples.append((parts[0], str(vpath), parts[4]))  # (pair_id, path, speaker_id)
            if len(test_samples) >= 5:
                break

    print(f"\nTesting extraction on {len(test_samples)} voice files:")
    embeddings = []
    for i, (pid, vpath, spk) in enumerate(test_samples, 1):
        t_start = time.time()
        emb = extract_wavlm_embedding(vpath, model, feature_extractor, device=device)
        elapsed = time.time() - t_start
        embeddings.append(emb)

        wav_info = sf.info(vpath)
        print(f"  [{i}/5] Pair: {pid} | Speaker: {spk} | Duration: {wav_info.duration:.2f}s | Shape: {emb.shape} | Norm: {np.linalg.norm(emb):.4f} | Time: {elapsed:.3f}s")

    embeddings = np.array(embeddings)
    print(f"\nExtracted batch shape: {embeddings.shape}")
    assert embeddings.shape == (5, 512), f"Unexpected shape {embeddings.shape}"
    assert not np.isnan(embeddings).any(), "NaN detected in embeddings"

    # Pairwise cosine similarities
    sim_matrix = np.dot(embeddings, embeddings.T)
    print("\nPairwise Cosine Similarity Matrix (5x5):")
    print(np.round(sim_matrix, 3))

    print("\n" + "=" * 60)
    print(" SMOKE TEST PASSED PERFECTLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_test()

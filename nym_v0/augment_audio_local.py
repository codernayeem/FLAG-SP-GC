import os
import sys
from pathlib import Path
import soundfile as sf
import scipy.signal as signal
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import time

repo_root = Path(__file__).resolve().parent.parent
RAW_VOICES_DIR = repo_root / "dataset/train_set/train_set/voices"
OUT_VOICES_DIR = repo_root / "nym_data/augmented/voices"

def augment_clip_worker(args):
    wav_path, raw_dir, out_base_dir = args
    try:
        y, sr = sf.read(str(wav_path))
        if len(y.shape) > 1:
            y = y.mean(axis=1) # Mono conversion
            
        rel_path = wav_path.relative_to(raw_dir)
        
        # 1. Speed 0.9x (slower speaking rate: resample up by 10/9)
        out_09 = out_base_dir / "speed_09" / rel_path
        out_09.parent.mkdir(parents=True, exist_ok=True)
        if not out_09.exists():
            n_samples_09 = int(len(y) / 0.9)
            y_09 = signal.resample(y, n_samples_09).astype(np.float32)
            sf.write(str(out_09), y_09, sr)
            
        # 2. Speed 1.1x (faster speaking rate: resample down by 10/11)
        out_11 = out_base_dir / "speed_11" / rel_path
        out_11.parent.mkdir(parents=True, exist_ok=True)
        if not out_11.exists():
            n_samples_11 = int(len(y) / 1.1)
            y_11 = signal.resample(y, n_samples_11).astype(np.float32)
            sf.write(str(out_11), y_11, sr)
            
        # 3. Additive Background Noise (SNR = 20 dB)
        out_noise = out_base_dir / "noise_20db" / rel_path
        out_noise.parent.mkdir(parents=True, exist_ok=True)
        if not out_noise.exists():
            noise = np.random.normal(0, np.std(y) * 0.10, len(y)).astype(np.float32)
            y_noise = y + noise
            sf.write(str(out_noise), y_noise, sr)
            
        return True
    except Exception as e:
        print(f"[!] Error on {wav_path.name}: {e}")
        return False

def main(max_clips=None, num_workers=6):
    print("=" * 80)
    print(" [nym_v0] RUNNING LOCAL AUDIO AUGMENTATION ENGINE (MULTIPROCESSING)")
    print("=" * 80)
    
    wav_files = sorted(list(RAW_VOICES_DIR.rglob("*.wav")))
    if max_clips is not None:
        wav_files = wav_files[:max_clips]
        
    print(f"[*] Found {len(wav_files)} raw training audio clips to augment.")
    print(f"[*] Output directory: {OUT_VOICES_DIR.resolve()}")
    print(f"[*] Spawning {num_workers} parallel worker processes...")
    
    start_t = time.time()
    tasks = [(p, RAW_VOICES_DIR, OUT_VOICES_DIR) for p in wav_files]
    
    success = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for idx, ok in enumerate(executor.map(augment_clip_worker, tasks, chunksize=25)):
            if ok:
                success += 1
            if (idx + 1) % 500 == 0 or idx == len(tasks) - 1:
                elapsed = time.time() - start_t
                rate = (idx + 1) / max(1, elapsed)
                print(f"  Processed {idx + 1:5d} / {len(tasks)} clips ({rate:.1f} clips/sec)...")
                
    total_augmented = success * 3
    total_time = time.time() - start_t
    print(f"\n[+] Audio Augmentation Complete in {total_time:.1f}s!")
    print(f"[+] Generated {total_augmented} new audio files across 3 variants (speed_09, speed_11, noise_20db).")

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)


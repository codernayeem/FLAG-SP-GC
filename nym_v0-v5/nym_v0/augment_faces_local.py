import os
import sys
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from concurrent.futures import ProcessPoolExecutor
import time

repo_root = Path(__file__).resolve().parent.parent
RAW_FACES_DIR = repo_root / "dataset/train_set/train_set/faces"
OUT_FACES_DIR = repo_root / "nym_data/augmented/faces"

def augment_image_worker(args):
    img_path, raw_dir, out_base_dir = args
    try:
        img = Image.open(img_path).convert("RGB")
        rel_path = img_path.relative_to(raw_dir)
        
        # 1. Horizontal Flip
        out_flip = out_base_dir / "flip" / rel_path
        out_flip.parent.mkdir(parents=True, exist_ok=True)
        if not out_flip.exists():
            img_flip = img.transpose(Image.FLIP_LEFT_RIGHT)
            img_flip.save(str(out_flip), quality=95)
            
        # 2. Gaussian Blur (simulating compression / defocus)
        out_blur = out_base_dir / "blur" / rel_path
        out_blur.parent.mkdir(parents=True, exist_ok=True)
        if not out_blur.exists():
            img_blur = img.filter(ImageFilter.GaussianBlur(radius=1.2))
            img_blur.save(str(out_blur), quality=95)
            
        # 3. Brightness Scaling (illumination shift)
        out_bright = out_base_dir / "bright" / rel_path
        out_bright.parent.mkdir(parents=True, exist_ok=True)
        if not out_bright.exists():
            img_bright = ImageEnhance.Brightness(img).enhance(1.20)
            img_bright.save(str(out_bright), quality=95)
            
        return True
    except Exception as e:
        print(f"[!] Error on {img_path.name}: {e}")
        return False

def main(max_faces=None, num_workers=6):
    print("=" * 80)
    print(" [nym_v0] RUNNING LOCAL FACE AUGMENTATION ENGINE (MULTIPROCESSING)")
    print("=" * 80)
    
    img_files = sorted(list(RAW_FACES_DIR.rglob("*.jpg")))
    if max_faces is not None:
        img_files = img_files[:max_faces]
        
    print(f"[*] Found {len(img_files)} raw training face images to augment.")
    print(f"[*] Output directory: {OUT_FACES_DIR.resolve()}")
    print(f"[*] Spawning {num_workers} parallel worker processes...")
    
    start_t = time.time()
    tasks = [(p, RAW_FACES_DIR, OUT_FACES_DIR) for p in img_files]
    
    success = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for idx, ok in enumerate(executor.map(augment_image_worker, tasks, chunksize=50)):
            if ok:
                success += 1
            if (idx + 1) % 1000 == 0 or idx == len(tasks) - 1:
                elapsed = time.time() - start_t
                rate = (idx + 1) / max(1, elapsed)
                print(f"  Processed {idx + 1:5d} / {len(tasks)} faces ({rate:.1f} faces/sec)...")
                
    total_augmented = success * 3
    total_time = time.time() - start_t
    print(f"\n[+] Face Augmentation Complete in {total_time:.1f}s!")
    print(f"[+] Generated {total_augmented} new face images across 3 variants (flip, blur, bright).")

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)


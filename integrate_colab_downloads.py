"""
Helper script to unpack and integrate downloaded Colab master embedding zip files
into master-embedding/data.
"""

import sys
import zipfile
import shutil
from pathlib import Path

repo_root = Path(__file__).resolve().parent
MASTER_DATA = repo_root / "master-embedding/data"

def unpack_archive(zip_path):
    zp = Path(zip_path)
    if not zp.exists():
        print(f"[!] Archive not found: {zp}")
        return False
        
    print(f"\n[*] Processing: {zp.name} ({zp.stat().st_size:,} bytes)...")
    temp_dir = repo_root / "temp_unpack"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    with zipfile.ZipFile(zp, 'r') as zf:
        zf.extractall(temp_dir)
        names = zf.namelist()
        print(f"  [+] Extracted {len(names)} files:")
        for n in names:
            print(f"    - {n}")
            
    # Route files to appropriate master-embedding/data directories
    for csv in temp_dir.glob("*.csv"):
        target_dir = None
        lower = csv.name.lower()
        if "face" in lower or "inception" in lower or "arcface" in lower:
            if "gender_english" in lower:
                target_dir = MASTER_DATA / "face/dev/gender/English"
            elif "gender_bangla" in lower:
                target_dir = MASTER_DATA / "face/dev/gender/Bangla"
            elif "no_gender_english" in lower:
                target_dir = MASTER_DATA / "face/dev/no_gender/English"
            elif "no_gender_bangla" in lower:
                target_dir = MASTER_DATA / "face/dev/no_gender/Bangla"
        elif "voice" in lower or "ecapa" in lower or "wespeaker" in lower:
            if "gender_english" in lower:
                target_dir = MASTER_DATA / "voice/dev/gender/English"
            elif "gender_bangla" in lower:
                target_dir = MASTER_DATA / "voice/dev/gender/Bangla"
            elif "no_gender_english" in lower:
                target_dir = MASTER_DATA / "voice/dev/no_gender/English"
            elif "no_gender_bangla" in lower:
                target_dir = MASTER_DATA / "voice/dev/no_gender/Bangla"
                
        if target_dir is not None:
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / csv.name
            shutil.copy2(csv, dest)
            print(f"  [STORED] {csv.name} -> {dest.relative_to(repo_root)}")
            
    shutil.rmtree(temp_dir)
    print(f"[+] Successfully integrated {zp.name} into Master Dataset!")
    return True

if __name__ == "__main__":
    candidates = [
        Path.home() / "Downloads/master_face_embeddings.zip",
        Path.home() / "Downloads/master_voice_embeddings.zip",
        repo_root / "master_face_embeddings.zip",
        repo_root / "master_voice_embeddings.zip",
    ]
    
    if len(sys.argv) > 1:
        candidates = [Path(sys.argv[1])]
        
    found = False
    for c in candidates:
        if c.exists():
            unpack_archive(c)
            found = True
            
    if not found:
        print("[!] No downloaded master embedding zip found in Downloads/ or workspace root.")
        print("    Usage: python integrate_colab_downloads.py <path_to_zip>")

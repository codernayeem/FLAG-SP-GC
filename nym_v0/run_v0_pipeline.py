"""
nym_v0: Master Orchestrator for Phase 0 Pre-Step.
Executes local audio augmentation, local face augmentation, and verification pair mining.
"""

import sys
import subprocess
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent

def main():
    print("=" * 80)
    print(" [nym_v0] EXECUTING COMPLETE PRE-STEP PIPELINE")
    print("=" * 80)
    
    # 1. Mine verification pairs
    print("\n--- Step 1: Mining Verification Pairs & 5-Fold CV Splits ---")
    subprocess.run([sys.executable, str(repo_root / "nym_v0/mine_master_pairs.py")], check=True)
    
    # 2. Local Face Augmentation
    print("\n--- Step 2: Local Face Augmentation ---")
    subprocess.run([sys.executable, str(repo_root / "nym_v0/augment_faces_local.py")], check=True)
    
    # 3. Local Audio Augmentation
    print("\n--- Step 3: Local Audio Augmentation ---")
    subprocess.run([sys.executable, str(repo_root / "nym_v0/augment_audio_local.py")], check=True)
    
    print("\n" + "=" * 80)
    print(" [nym_v0] PRE-STEP PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()

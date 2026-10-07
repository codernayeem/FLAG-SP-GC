"""Batch t13 (GPU 1): NG base t12_e30k + extra encoders (adaface, arcface r50, language-ID embedding/probs)."""
SEEDS = 3
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
N = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=MIX, epoch_size=30000, hard_batches=0.3, win_p=0.3)
CONFIGS = [
    {**N, "tag": "t13_lid", "voice": ["wes", "ecapa", "lid", "vage"]},
    {**N, "tag": "t13_lidp", "voice": ["wes", "ecapa", "vage", "lidp"]},
    {**N, "tag": "t13_lid_lidp", "voice": ["wes", "ecapa", "lid", "vage", "lidp"]},
    {**N, "tag": "t13_ada", "face": ["fnet", "r100", "ada", "fage"]},
    {**N, "tag": "t13_r50", "face": ["fnet", "r100", "r50", "fage"]},
    {**N, "tag": "t13_ada_lid", "face": ["fnet", "r100", "ada", "fage"], "voice": ["wes", "ecapa", "lid", "vage"]},
    {**N, "tag": "t13_all", "face": ["fnet", "r100", "ada", "r50", "fage"], "voice": ["wes", "ecapa", "lid", "vage"]},
    {**N, "tag": "t13_ada_nor100", "face": ["fnet", "ada", "fage"]},
]

"""Batch t15 (GPU 1): NG family. Re-runs of the best NG configs with new seeds (seed0=10) and age-aware hard
batches; every head also writes window-level dev scores (_wm, _we)."""
SEEDS = 3
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
VB = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.4, "vox2test": 0.1, "voxblink2": 0.2}
N = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=MIX, epoch_size=50000, hard_batches=0.3, win_p=0.3, seed0=10)
CONFIGS = [
    {**N, "tag": "t15_e30k", "epoch_size": 30000},
    {**N, "tag": "t15_vb", "src": VB},
    {**N, "tag": "t15_hbw"},
    {**N, "tag": "t15_k128", "hard_ids": 128},
    {**N, "tag": "t15_d128", "dim": 128},
    {**N, "tag": "t15_win05", "win_p": 0.5},
    {**N, "tag": "t15_age05", "epoch_size": 30000, "hard_age": 0.5},
    {**N, "tag": "t15_age1", "epoch_size": 30000, "hard_age": 1.0},
    {**N, "tag": "t15_age1_hb05", "epoch_size": 30000, "hard_age": 1.0, "hard_batches": 0.5},
]

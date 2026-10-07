"""Batch t12 (GPU 2): NG family around t9_hb03_win03 (attributes, mixed sources, hard batches 0.3, windows 0.3)."""
SEEDS = 3
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
N = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=MIX, epoch_size=50000, hard_batches=0.3, win_p=0.3)
CONFIGS = [
    {**N, "tag": "t12_t015", "temp": 0.15},
    {**N, "tag": "t12_attr1", "attr_w": 1.0},
    {**N, "tag": "t12_win05", "win_p": 0.5},
    {**N, "tag": "t12_hb02", "hard_batches": 0.2},
    {**N, "tag": "t12_h2048", "hidden": 2048},
    {**N, "tag": "t12_w34", "voice": ["wes", "w34", "ecapa", "vage"]},
    {**N, "tag": "t12_vb", "src": {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.4, "vox2test": 0.1,
                                   "voxblink2": 0.2}},
    {**N, "tag": "t12_e30k", "epoch_size": 30000},
    {**N, "tag": "t12_k128", "hard_ids": 128},
]

"""Batch t14 (GPU 2): G base t11_wg03 (within-gender 0.3, hard batches 0.6) + extra encoders."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
G = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=S, epoch_size=50000, wg=0.3, hard_batches=0.6)
CONFIGS = [
    {**G, "tag": "t14_lid", "voice": ["wes", "ecapa", "lid", "vage"]},
    {**G, "tag": "t14_lidp", "voice": ["wes", "ecapa", "vage", "lidp"]},
    {**G, "tag": "t14_ada", "face": ["fnet", "r100", "ada", "fage"]},
    {**G, "tag": "t14_r50", "face": ["fnet", "r100", "r50", "fage"]},
    {**G, "tag": "t14_ada_lid", "face": ["fnet", "r100", "ada", "fage"], "voice": ["wes", "ecapa", "lid", "vage"]},
    {**G, "tag": "t14_all", "face": ["fnet", "r100", "ada", "r50", "fage"], "voice": ["wes", "ecapa", "lid", "vage"]},
    {**G, "tag": "t14_e30k", "epoch_size": 30000},
    {**G, "tag": "t14_e30k_lid", "epoch_size": 30000, "voice": ["wes", "ecapa", "lid", "vage"]},
]

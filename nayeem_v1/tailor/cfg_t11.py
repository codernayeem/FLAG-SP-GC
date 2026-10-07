"""Batch t11 (GPU 1): G family around t10_wg05_hb06 (within-gender 0.5 + hard batches 0.6, attributes)."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
G = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=S, epoch_size=50000, wg=0.5, hard_batches=0.6)
CONFIGS = [
    {**G, "tag": "t11_win03", "win_p": 0.3},
    {**G, "tag": "t11_mix", "src": MIX},
    {**G, "tag": "t11_mix_win03", "src": MIX, "win_p": 0.3},
    {**G, "tag": "t11_hb08", "hard_batches": 0.8},
    {**G, "tag": "t11_wg03", "wg": 0.3},
    {**G, "tag": "t11_d128", "dim": 128},
    {**G, "tag": "t11_e30k", "epoch_size": 30000},
    {**G, "tag": "t11_t015", "temp": 0.15},
    {**G, "tag": "t11_k128", "hard_ids": 128},
]

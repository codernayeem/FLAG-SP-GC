"""Batch t10 (GPU 2): G family (t7 base: wg=1 + attributes) + hard identity batches / window augmentation."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
G = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=S, epoch_size=50000, wg=1.0)
CONFIGS = [
    {**G, "tag": "t10_hb03", "hard_batches": 0.3},
    {**G, "tag": "t10_win03", "win_p": 0.3},
    {**G, "tag": "t10_hb03_win03", "hard_batches": 0.3, "win_p": 0.3},
    {**G, "tag": "t10_hb06", "hard_batches": 0.6},
    {**G, "tag": "t10_hb03_k32", "hard_batches": 0.3, "hard_ids": 32},
    {**G, "tag": "t10_mix_hb03_win03", "src": MIX, "hard_batches": 0.3, "win_p": 0.3},
    {**G, "tag": "t10_wg05_hb06", "wg": 0.5, "hard_batches": 0.6},
    {**G, "tag": "t10_hb06_win03_w34", "hard_batches": 0.6, "win_p": 0.3, "voice": ["wes", "w34", "ecapa", "vage"]},
]

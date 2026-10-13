"""Batch t9 (GPU 1): NG family (t8 base: attributes, mixed sources) + hard identity batches / window augmentation."""
SEEDS = 3
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
N = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=MIX, epoch_size=50000)
CONFIGS = [
    {**N, "tag": "t9_win03", "win_p": 0.3},
    {**N, "tag": "t9_hb03", "hard_batches": 0.3},
    {**N, "tag": "t9_hb03_win03", "hard_batches": 0.3, "win_p": 0.3},
    {**N, "tag": "t9_win06", "win_p": 0.6},
    {**N, "tag": "t9_hb06", "hard_batches": 0.6},
    {**N, "tag": "t9_hb03_k32", "hard_batches": 0.3, "hard_ids": 32},
    {**N, "tag": "t9_d128_hb03_win03", "dim": 128, "hard_batches": 0.3, "win_p": 0.3},
    {**N, "tag": "t9_hb03_win03_e100k", "hard_batches": 0.3, "win_p": 0.3, "epoch_size": 100000},
]

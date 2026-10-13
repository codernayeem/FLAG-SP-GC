"""Batch t16 (GPU 2): G family. Re-runs of the best G configs with new seeds (seed0=10) and age-aware hard
batches; every head also writes window-level dev scores (_wm, _we)."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
G = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=S, epoch_size=50000, wg=0.3, hard_batches=0.6, seed0=10)
CONFIGS = [
    {**G, "tag": "t16_wg03"},
    {**G, "tag": "t16_wg05", "wg": 0.5},
    {**G, "tag": "t16_k128", "hard_ids": 128},
    {**G, "tag": "t16_mix_win03", "src": MIX, "win_p": 0.3},
    {**G, "tag": "t16_age05", "hard_age": 0.5},
    {**G, "tag": "t16_age1", "hard_age": 1.0},
    {**G, "tag": "t16_age2", "hard_age": 2.0},
    {**G, "tag": "t16_age1_hb08", "hard_age": 1.0, "hard_batches": 0.8},
    {**G, "tag": "t16_age1_win03", "hard_age": 1.0, "win_p": 0.3},
]

"""Batch t17 (GPU 1): light VoxBlink2 check (3 seeds). NG base = t12_e30k recipe, G base = t16_mix_win03 recipe.
vb0: VoxBlink2 share moved to VoxCeleb2-dev; vb01: current 0.1; vb02: 0.2; clean: label-free identity cleaning."""
SEEDS = 3
def mix(vb, v2=0.5):
    return {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": v2, "vox2test": 0.1, "voxblink2": vb}
N = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, epoch_size=30000, hard_batches=0.3, win_p=0.3, seed0=20)
G = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, epoch_size=50000, wg=0.3, hard_batches=0.6, win_p=0.3, seed0=20)
CONFIGS = [
    {**N, "tag": "t17_n_vb0", "src": mix(0.0, 0.6)},
    {**N, "tag": "t17_n_vb01", "src": mix(0.1)},
    {**N, "tag": "t17_n_vb02", "src": mix(0.2, 0.4)},
    {**N, "tag": "t17_n_vb01_clean", "src": mix(0.1), "clean_ids": ["voxblink2"]},
    {**G, "tag": "t17_g_vb0", "src": mix(0.0, 0.6)},
    {**G, "tag": "t17_g_vb01", "src": mix(0.1)},
    {**G, "tag": "t17_g_vb01_clean", "src": mix(0.1), "clean_ids": ["voxblink2"]},
]

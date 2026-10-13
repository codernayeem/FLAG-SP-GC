"""Batch t1 (GPU 1): source mix. Parity with b1 first, then VoxCeleb2-dev at several shares."""
SEEDS = 3
B = dict(face=["fnet", "vgg"], voice=["wes", "ecapa"], hidden=1024, dropout=0.6, in_drop=0.5, temp=0.2, epochs=15)
M = {"mavv1": 0.1, "mavv3": 0.1}
CONFIGS = [
    {**B, "tag": "t1_par", "natural": True, "src": {"challenge": 1, "mavv1": 1, "mavv3": 1}},
    {**B, "tag": "t1_v30", "src": {"challenge": 0.5, **M, "vox2dev": 0.3}, "epoch_size": 200000},
    {**B, "tag": "t1_v50", "src": {"challenge": 0.3, **M, "vox2dev": 0.5}, "epoch_size": 200000},
    {**B, "tag": "t1_v75", "src": {"challenge": 0.15, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.75}, "epoch_size": 200000},
    {**B, "tag": "t1_v2only", "src": {"vox2dev": 1.0}, "epoch_size": 200000},
    {**B, "tag": "t1_cv50", "src": {"challenge": 0.5, "vox2dev": 0.5}, "epoch_size": 200000},
    {**B, "tag": "t1_all", "src": {"challenge": 0.25, **{"mavv1": 0.05, "mavv3": 0.05}, "vox2test": 0.05,
                                   "voxblink2": 0.05, "vox2dev": 0.55}, "epoch_size": 200000},
    {**B, "tag": "t1_v50_fn", "face": ["fnet"], "src": {"challenge": 0.3, **M, "vox2dev": 0.5}, "epoch_size": 200000},
    {**B, "tag": "t1_v50_big", "hidden": 2048, "dim": 512, "dropout": 0.3, "in_drop": 0.3, "epochs": 30,
     "src": {"challenge": 0.3, **M, "vox2dev": 0.5}, "epoch_size": 200000},
]

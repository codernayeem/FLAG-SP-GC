"""Batch t3 (GPU 1): fnet+r100 faces; FLAG exposure (steps, share) and source mixes."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
B = dict(face=["fnet", "r100"], voice=["wes", "ecapa"], hidden=1024, dropout=0.6, in_drop=0.5, temp=0.2, epochs=15,
         src=S, epoch_size=200000)
CONFIGS = [
    {**B, "tag": "t3_e50k", "epoch_size": 50000},
    {**B, "tag": "t3_e100k", "epoch_size": 100000},
    {**B, "tag": "t3_vgg_e50k", "face": ["fnet", "vgg", "r100"], "epoch_size": 50000},
    {**B, "tag": "t3_c10", "src": {"challenge": 0.1, "vox2dev": 0.9}},
    {**B, "tag": "t3_c0", "src": {"vox2dev": 1.0}},
    {**B, "tag": "t3_r100only", "face": ["r100"]},
    {**B, "tag": "t3_senet", "face": ["fnet", "r100", "senet"]},
    {**B, "tag": "t3_w34", "voice": ["wes", "w34", "ecapa"]},
    {**B, "tag": "t3_mix", "src": {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1,
                                   "voxblink2": 0.1}},
    {**B, "tag": "t3_c10_e50k", "src": {"challenge": 0.1, "vox2dev": 0.9}, "epoch_size": 50000},
]

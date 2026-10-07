"""Batch t7 (GPU 1): gender-track family (within-gender term wg=1 + attributes), variants for the G ensemble."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
G = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=S, epoch_size=50000, wg=1.0)
CONFIGS = [
    {**G, "tag": "t7_mix", "src": MIX},
    {**G, "tag": "t7_t015", "temp": 0.15},
    {**G, "tag": "t7_w34", "voice": ["wes", "w34", "ecapa", "vage"]},
    {**G, "tag": "t7_e30k", "epoch_size": 30000},
    {**G, "tag": "t7_senet", "face": ["fnet", "r100", "senet", "fage"]},
    {**G, "tag": "t7_h2048", "hidden": 2048},
    {**G, "tag": "t7_attr1", "attr_w": 1.0},
    {**G, "tag": "t7_wg15_mix", "wg": 1.5, "src": MIX},
    {**G, "tag": "t7_vgg_mix", "face": ["fnet", "vgg", "r100", "fage"], "src": MIX},
]

"""Batch t8 (GPU 2): no-gender-track family (attributes, mixed sources), variants for the NG ensemble."""
SEEDS = 3
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
N = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=MIX, epoch_size=50000)
CONFIGS = [
    {**N, "tag": "t8_t015", "temp": 0.15},
    {**N, "tag": "t8_attr1", "attr_w": 1.0},
    {**N, "tag": "t8_e30k", "epoch_size": 30000},
    {**N, "tag": "t8_w34", "voice": ["wes", "w34", "ecapa", "vage"]},
    {**N, "tag": "t8_senet", "face": ["fnet", "r100", "senet", "fage"]},
    {**N, "tag": "t8_d128", "dim": 128},
    {**N, "tag": "t8_vb", "src": {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.4, "vox2test": 0.1,
                                  "voxblink2": 0.2}},
    {**N, "tag": "t8_eorg", "voice": ["wes", "ecapa", "eorg", "vage"]},
    {**N, "tag": "t8_h2048", "hidden": 2048},
]

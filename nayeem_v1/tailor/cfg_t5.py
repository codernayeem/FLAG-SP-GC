"""Batch t5 (GPU 1): age/gender attribute inputs (mivolo face, audeering voice) on the t3_e50k base."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
E = dict(face=["fnet", "r100"], voice=["wes", "ecapa"], hidden=1024, dropout=0.6, in_drop=0.5, temp=0.2, epochs=15,
         src=S, epoch_size=50000)
A = {**E, "face": ["fnet", "r100", "fage"], "voice": ["wes", "ecapa", "vage"]}
CONFIGS = [
    {**A, "tag": "t5_attr"},
    {**A, "tag": "t5_attr1", "attr_w": 1.0},
    {**A, "tag": "t5_attr02", "attr_w": 0.25},
    {**A, "tag": "t5_attr_vgg", "face": ["fnet", "vgg", "r100", "fage"]},
    {**A, "tag": "t5_attr_c10", "src": {"challenge": 0.1, "vox2dev": 0.9}},
    {**A, "tag": "t5_attr_all4", "face": ["fnet", "vgg", "r100", "senet", "fage"], "voice": ["wes", "w34", "ecapa", "vage"]},
    {**A, "tag": "t5_attr_mix", "src": {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5,
                                        "vox2test": 0.1, "voxblink2": 0.1}},
    {**A, "tag": "t5_attr_t015", "temp": 0.15},
]

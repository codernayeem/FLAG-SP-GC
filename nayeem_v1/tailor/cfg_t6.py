"""Batch t6 (GPU 2): within-gender supcon term (cross-gender negatives masked), with and without attributes."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
E = dict(face=["fnet", "r100"], voice=["wes", "ecapa"], hidden=1024, dropout=0.6, in_drop=0.5, temp=0.2, epochs=15,
         src=S, epoch_size=50000)
A = {**E, "face": ["fnet", "r100", "fage"], "voice": ["wes", "ecapa", "vage"]}
CONFIGS = [
    {**E, "tag": "t6_wg05", "wg": 0.5},
    {**E, "tag": "t6_wg1", "wg": 1.0},
    {**A, "tag": "t6_wg05_attr", "wg": 0.5},
    {**A, "tag": "t6_wg1_attr", "wg": 1.0},
    {**A, "tag": "t6_wg2_attr", "wg": 2.0},
    {**A, "tag": "t6_wg1_attr_c10", "wg": 1.0, "src": {"challenge": 0.1, "vox2dev": 0.9}},
    {**A, "tag": "t6_wg1_attr_vgg", "wg": 1.0, "face": ["fnet", "vgg", "r100", "fage"]},
    {**E, "tag": "t6_wg1_vgg", "wg": 1.0, "face": ["fnet", "vgg", "r100"]},
]

"""Batch t4 (GPU 2): fnet+vgg faces with less FLAG exposure; capacity and gender variants on fnet+r100."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
B = dict(face=["fnet", "vgg"], voice=["wes", "ecapa"], hidden=1024, dropout=0.6, in_drop=0.5, temp=0.2, epochs=15,
         src=S, epoch_size=200000)
R = {**B, "face": ["fnet", "r100"]}
CONFIGS = [
    {**B, "tag": "t4_e50k", "epoch_size": 50000},
    {**B, "tag": "t4_e30k", "epoch_size": 30000},
    {**B, "tag": "t4_c10", "src": {"challenge": 0.1, "vox2dev": 0.9}},
    {**B, "tag": "t4_c20_e100k", "src": {"challenge": 0.2, "vox2dev": 0.8}, "epoch_size": 100000},
    {**B, "tag": "t4_all4", "face": ["fnet", "vgg", "r100", "senet"], "voice": ["wes", "w34", "ecapa"]},
    {**R, "tag": "t4_r_d128", "dim": 128},
    {**R, "tag": "t4_r_h2048", "hidden": 2048},
    {**R, "tag": "t4_r_adv01", "gender_adv": 0.1},
    {**R, "tag": "t4_r_t015", "temp": 0.15},
    {**R, "tag": "t4_r_lin", "hidden": 0, "in_drop": 0.3},
]

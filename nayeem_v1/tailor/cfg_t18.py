"""Batch t18 (GPU 2): new training ideas on the NG base (t12_e30k recipe), 5 seeds each."""
SEEDS = 5
MIX = {"challenge": 0.2, "mavv1": 0.05, "mavv3": 0.05, "vox2dev": 0.5, "vox2test": 0.1, "voxblink2": 0.1}
N = dict(face=["fnet", "r100", "fage"], voice=["wes", "ecapa", "vage"], hidden=1024, dropout=0.6, in_drop=0.5,
         temp=0.2, epochs=15, src=MIX, epoch_size=30000, hard_batches=0.3, win_p=0.3, seed0=30)
CONFIGS = [
    {**N, "tag": "t18_base"},
    {**N, "tag": "t18_rep03", "repair_p": 0.3},
    {**N, "tag": "t18_rep05", "repair_p": 0.5},
    {**N, "tag": "t18_lr5e4", "lr": 5e-4, "epochs": 30},
    {**N, "tag": "t18_lr3e4", "lr": 3e-4, "epochs": 30},
    {**N, "tag": "t18_ema", "ema": 0.995},
    {**N, "tag": "t18_proto05", "proto_w": 0.5},
    {**N, "tag": "t18_bs1024", "bs": 1024, "epoch_size": 60000},
    {**N, "tag": "t18_muall", "mu_all": True},
]

"""Batch t2 (GPU 2): encoders and gender-track variants, all on the t1_v50 source mix."""
SEEDS = 3
S = {"challenge": 0.3, "mavv1": 0.1, "mavv3": 0.1, "vox2dev": 0.5}
B = dict(face=["fnet", "vgg"], voice=["wes", "ecapa"], hidden=1024, dropout=0.6, in_drop=0.5, temp=0.2, epochs=15,
         src=S, epoch_size=200000)
CONFIGS = [
    {**B, "tag": "t2_senet", "face": ["fnet", "senet"]},
    {**B, "tag": "t2_senet_vgg", "face": ["fnet", "senet", "vgg"]},
    {**B, "tag": "t2_r100", "face": ["fnet", "r100"]},
    {**B, "tag": "t2_voice4", "voice": ["wes", "w34", "ecapa", "eorg"]},
    {**B, "tag": "t2_adv03", "gender_adv": 0.3},
    {**B, "tag": "t2_gb05", "gender_batches": 0.5},
    {**B, "tag": "t2_gb05_adv", "gender_batches": 0.5, "gender_adv": 0.3},
    {**B, "tag": "t2_t01", "temp": 0.1},
    {**B, "tag": "t2_t03", "temp": 0.3},
]

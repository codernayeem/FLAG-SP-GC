"""Batch 2 head sweep: Full Multilingual (MAV1 Urdu + MAV2 Hindi + MAV3 German + Vox2)."""
SEEDS = 3
B = dict(face=["fnet", "vgg"], voice=["wes", "ecapa"], ext=["mav1", "mav2", "mav3"],
         temp=0.2, in_drop=0.5, hidden=1024, dropout=0.6, epochs=15)

CONFIGS = [
    {**B, "tag": "b2_base"},
    {**B, "tag": "b2_all_ext", "ext": ["mav1", "mav2", "mav3", "vox2t_b"]},
    {**B, "tag": "b2_wavlm", "voice": ["wes", "ecapa", "wavlm"]},
    {**B, "tag": "b2_h2048", "hidden": 2048},
    {**B, "tag": "b2_d128", "dim": 128},
    {**B, "tag": "b2_d512", "dim": 512},
    {**B, "tag": "b2_ep30_lr5e4", "epochs": 30, "lr": 5e-4},
    {**B, "tag": "b2_wd1e2", "wd": 1e-2},
    {**B, "tag": "b2_t015", "temp": 0.15},
    {**B, "tag": "b2_t03", "temp": 0.3},
    {**B, "tag": "b2_id07", "in_drop": 0.7},
    {**B, "tag": "b2_adv03", "gender_adv": 0.3},
]

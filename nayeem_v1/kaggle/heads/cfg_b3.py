"""Batch b3 (CPU): b1 family (master features) + within-gender supcon term, for the gender track."""
SEEDS = 5
B = dict(face=["fnet", "vgg"], voice=["wes", "ecapa"], ext=["mav1", "mav3"], temp=0.2, in_drop=0.5, hidden=1024,
         dropout=0.6, epochs=15, wg=1.0)
CONFIGS = [
    {**B, "tag": "b3_wg05", "wg": 0.5},
    {**B, "tag": "b3_wg1"},
    {**B, "tag": "b3_wg2", "wg": 2.0},
    {**B, "tag": "b3_wg1_h2048", "hidden": 2048},
    {**B, "tag": "b3_wg1_d128", "dim": 128},
    {**B, "tag": "b3_wg1_x3", "ext": ["mav1", "mav3", "vox2t_b"]},
    {**B, "tag": "b3_wg1_id07", "in_drop": 0.7},
    {**B, "tag": "b3_wg1_ep30", "epochs": 30, "lr": 5e-4},
    {**B, "tag": "b3_wg1_adv03", "gender_adv": 0.3},
]

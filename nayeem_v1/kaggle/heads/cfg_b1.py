SEEDS = 5
B = dict(face=["fnet", "vgg"], voice=["wes", "ecapa"], ext=["mav1", "mav3"], temp=0.2, in_drop=0.5, hidden=1024, dropout=0.6, epochs=15)
CONFIGS = []
for name, upd in [
    ("b1_base", {}),
    ("b1_h2048", dict(hidden=2048)),
    ("b1_d128", dict(dim=128)),
    ("b1_d512", dict(dim=512)),
    ("b1_ep30_lr5e4", dict(epochs=30, lr=5e-4)),
    ("b1_wd1e2", dict(wd=1e-2)),
    ("b1_t015", dict(temp=0.15)),
    ("b1_t03", dict(temp=0.3)),
    ("b1_id07", dict(in_drop=0.7)),
    ("b1_x3", dict(ext=["mav1", "mav3", "vox2t_b"])),
    ("b1_fnvgagw", dict(face=["fnet", "vgg", "age768"], ext=[])),
    ("b1_bs256", dict(bs=256)),
    ("b1_adv03", dict(gender_adv=0.3)),
    ("b1_gb", dict(extra={"gender_batches": 1})),
]:
    CONFIGS.append({**B, **upd, "tag": name})

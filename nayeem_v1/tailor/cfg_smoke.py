"""Smoke: tiny run of every code path (CPU)."""
SEEDS = 1
CONFIGS = [
    dict(tag="smoke_a", face=["fnet", "vgg"], voice=["wes", "ecapa"], epochs=1, epoch_size=4096,
         src={"challenge": 0.5, "mavv3": 0.2, "vox2dev": 0.3}, gender_adv=0.3, gender_batches=0.5),
    dict(tag="smoke_b", face=["fnet", "senet"], voice=["wes", "w34", "ecapa", "eorg"], epochs=1, epoch_size=4096,
         natural=True, src={"challenge": 1, "mavv1": 1}),
]

import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, harvest_sel as H
e = R.ev(); g = (e.track == "gender").to_numpy()
for r, s, t in [("p2r1_sg_al618_mav2_snap_sh35_full", 0, 1000), ("p2r1_sg_al618_mav2_snap_sh35_full", 0, 4000),
                ("p2r1_sg_al618_mav2_snap_p2b256_full", 0, 1000), ("p2r1_sg_al618_mav2_snap_hb256d96_full", 6, 4000)]:
    x = np.load(H.HEADS / r / f"seed{s}_step{t}.npy"); print(r[24:], t, "gender-list sim std %.3f" % x[g].std())

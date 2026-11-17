import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import read as R, harvest_sel as H
from tv1 import data as D, split as SP, attrs as A
from tv2 import evallists as EL
e = R.ev(); ng = (e.track == "no_gender").to_numpy()
p = EL.pairs("eval"); n = len(p); src = np.array(["lists_eval"] * n)
pf, pv = D.p_male("face", src, p.face_sha1.to_numpy()), D.p_male("voice", src, p.voice_sha1.to_numpy())
same = pf * pv + (1 - pf) * (1 - pv)
agr = A.age_agreement(src, p.face_sha1.to_numpy(), src, p.voice_sha1.to_numpy(), A.age_calibration(SP.holdout_ids(0, None)))
ld = lambda r, s, t: np.load(H.HEADS / r / f"seed{s}_step{t}.npy").astype(np.float64)
pk = pd.read_csv(HERE / "sel17_pick.csv"); d8 = pk[pk["rank"] <= 8]
bag = lambda tr: np.mean([ld(r.run, r.seed, r.step) for r in d8[d8.track == tr].itertuples()], 0)
base = np.where(ng, bag("no_gender"), bag("gender"))
def zsim(name):
    z = zipfile.ZipFile(R.REPO / "subs/eval/v15" / f"{name}.zip"); out = {}
    for f in z.namelist():
        if not f.endswith(".txt"): continue
        tr = f.split("/")[0]; lang = "English" if "English" in f else "Bangla"
        for ln in z.read(f).decode().split("\n"):
            if ln.strip():
                pid, s = ln.split(); out[(tr, lang, pid)] = -float(s)
    return np.array([out[(t, l, q)] for t, l, q in zip(e.track, e.lang, e.pair_id)])
a, c = zsim("cand_c17a_all8"), zsim("cand_c17e_all8_cue")
print("c17a zip vs cache bag: max", np.abs(a - base).max())
d = c - a
print("c17e - c17a on ng rows: predicted (.045-.09)*same + (.02-.06)*agr; max err",
      np.abs(d[ng] - ((0.045 - 0.09) * same + (0.02 - 0.06) * agr)[ng]).max(), "| on g rows max |d|", np.abs(d[~ng]).max())
print("reading c17e zip:", R.reading(c, c)["est"], " cache prediction:", R.reading(base + np.where(ng, (0.045-0.09)*same + (0.02-0.06)*agr, 0), c)["est"])
from tv2.system import snapshot
with snapshot({"voxblink2": {"voice": 32326, "face": 32569}}):
    cal2 = A.age_calibration(SP.holdout_ids(0, None))
print("calib no snapshot", A.age_calibration(SP.holdout_ids(0, None)), "with snapshot", cal2)
agr2 = A.age_agreement(src, p.face_sha1.to_numpy(), src, p.voice_sha1.to_numpy(), cal2)
print("with snapshot calib: max err", np.abs(d[ng] - ((0.045 - 0.09) * same + (0.02 - 0.06) * agr2)[ng]).max())

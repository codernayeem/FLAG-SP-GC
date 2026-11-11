"""Write the eval pseudo labels: PRIMARY rule t60_65 (face distance threshold 0.60, voice 0.65, gender weight 1, no
absorb; chosen on the real dev back-test + 8-12 identity eval-shape mirrors) and two sensitivity rules."""
import hashlib, json
import est as E
RULES = {"t60_65": (("thr", 0.60), ("thr", 0.65), {}), "t65_70": (("thr", 0.65), ("thr", 0.70), {}),
         "t60_65_a5": (("thr", 0.60), ("thr", 0.65), {"absorb_f": 5, "absorb_v": 5})}
p = E.prep(E.eval_set(), "eval")
meta = {}
for name, (fs, vs, kw) in RULES.items():
    b, info = E.labels(p, fs, vs, **kw)
    lab = p.ls[["pair_id", "track", "lang"]].assign(label=(b >= 0.5).astype(int), link=b)
    f = E.OUT / "estimator" / ("labels.csv" if name == "t60_65" else f"labels_{name}.csv")
    lab.to_csv(f, index=False)
    meta[name] = {"file": f.name, **info, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                  "positives": {f"{t}/{l}": round(float(g.label.mean()), 3) for (t, l), g in lab.groupby(["track", "lang"])}}
    print(name, meta[name], flush=True)
(E.OUT / "estimator" / "meta.json").write_text(json.dumps({"rules": {k: [str(a), str(b), c] for k, (a, b, c) in RULES.items()}, **meta}, indent=1))

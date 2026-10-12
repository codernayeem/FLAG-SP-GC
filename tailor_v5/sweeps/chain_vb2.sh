#!/usr/bin/env bash
# Unattended (2026-10-12): confirm the VoxBlink2-encoder "add" variants on seeds 10-14 (c_vb2enc2), pick the one with
# the lowest summed (dCV + dEST) over both seed sets (refs loo_mavv3 / c_loo_mavv3) among those whose mean dEST <= +0.15,
# then run its full family (f_vb2.sh). No pick -> stop. Log tailor_v5/runs/chain_vb2.out.
cd "$(dirname "$0")/../.."
bash tailor_v5/queue.sh c_vb2enc2
PICK=$(.venv/bin/python - <<'P'
import pandas as pd
d = pd.read_csv("tailor_v5/probe_summary.csv").drop_duplicates("name", keep="last").set_index("name")
cv, est = d["fam:cv_overall"], d["fam:overall"]
enc = {"vb_add100": "vb2_samr100", "vb_add100ft": "vb2_samr100ft", "vb_addboth": "vb2_samr100,vb2_samr100ft"}
best = None
for k, e in enc.items():
    if f"c_{k}" not in d.index:
        continue
    dcv = [cv[k] - cv["loo_mavv3"], cv[f"c_{k}"] - cv["c_loo_mavv3"]]
    dest = [est[k] - est["loo_mavv3"], est[f"c_{k}"] - est["c_loo_mavv3"]]
    s = sum(dcv) + sum(dest)
    print(f"# {k}: dCV {dcv[0]:+.2f} {dcv[1]:+.2f}  dEST {dest[0]:+.2f} {dest[1]:+.2f}  sum {s:+.2f}", flush=True)
    if sum(dest) / 2 <= 0.15 and sum(dcv) < 0 and (best is None or s < best[0]):
        best = (s, k[3:], e)
print(f"{best[1]} {best[2]}" if best else "none")
P
)
echo "$(date '+%F %T') pick:"; echo "$PICK"
set -- $(echo "$PICK" | tail -1)
[ "$1" = "none" ] && { echo "no variant passed; stop"; exit 0; }
bash tailor_v5/sweeps/f_vb2.sh "$1" "$2"

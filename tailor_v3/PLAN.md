# tailor_v3: target-region training data (started 2026-10-09, CLOSED 2026-10-09: summary README.md, next tailor_v4/)

Starting point: system p017 (`tailor_v2/SYSTEMS.md`), estimator 22.24. Its gain came from South Asian (sa) training
identities as their own batch share (region test: 608 South Asian VoxBlink2 speakers beat 608 random ones by 1.2 CV).
Goal of this phase: get the most out of that lever (user goal: estimator < 20), then fold in the South Asian VoxBlink2
speakers the fetch is now collecting.

Code: the tailor_v2 library (`tv2.run`, `tv2.family`, `tv2.system`, ...) with `TV_ROOT=tailor_v3`, so runs and
`results.csv` live here. `probe.py` = sweep driver: each variant trains the two probe heads (`configs/head_a.yaml` =
fn + r100 + CLIP-L, `head_b.yaml` = + fc7; both p017 data: VoxBlink2 snapshot 12,714 face / 12,686 voice rows, sa share
0.2) and their 2-head family; summary in `probe_summary.csv`.

Rules (unchanged): CV and estimator side by side, a variant must win on both; no Tier A/B; no Bengali speech in
training; the VoxBlink2 snapshot stays fixed until a stage says otherwise (new rows only change the data on purpose).

## Stages
1. Night 1 (`sweeps/n1_share.yaml`): share size (0.15 / 0.2 / 0.25), where the share comes from, FLAG share (0.1 /
   0.3), per-clip sampling (`within: rows`), longer training, two-phase schedules (`train.late`: region-heavy mix at
   the end of training).
2. Finalists: 5 seeds; then all 4 family heads (holdout -> CV, all identities -> EST); p018 if it beats p017 on both.
3. New South Asian VoxBlink2 speakers (fetch with `--first-langs`, cap 6 clips): new snapshot, same recipe.
   Snapshot s1 (2026-10-09 09:45, user go): voice 15,971 / face 16,014 rows, 1,697 South Asian VoxBlink2 speakers
   (`idsets/vb2_southasia_s1.txt`; + 455 VoxCeleb2 = `southasia_all_s1.txt`). Sweep `sweeps/s1_snapshot.yaml`:
   old sa list vs merged group vs split groups (sa = VoxCeleb2, savb = VoxBlink2) at the p018 mix and 50/50.

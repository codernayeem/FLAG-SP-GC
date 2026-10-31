"""ground-v0 (branch `ground-v0`, USER 2026-10-31): local experimental dev-set clustering and face-voice mapping.

ISOLATED from the main path: nothing in flag/tv1/tv2/tailor imports this package (tests/test_ground_v0.py), outputs go to
tailor_data/work/ground_v0/ and subs_ground/, never to tailor_data/systems, ledger.csv or the p0xx docs. No CodaBench
probe zips, no real-identity lookups, never the celebrity-name columns of ground_truth_v0/old. See ground_v0/NOTES.md; the stored estimator is ground_truth_v0/new/.
"""

You are helping me (Galib) run the official baseline for the FLAG 2027 Codabench challenge and submit it via the Codabench API. Work in a NEW folder (not my codabench-tracker project). Keep it simple, test each step, and ask me when you need something only I can do (downloads needing a browser, credentials, GPU access). Do not push to git, and do not add any AI/Claude attribution to commits.

## Competition facts (already verified)
- Competition: https://www.codabench.org/competitions/18062/  (id 18062)
- Current phase: "Progress", phase id 30374, task id 36068. Limits: 15 submissions/day, 150 total — submit ONCE unless I say otherwise.
- Metric: EER (%), lower is better. Overall = mean of 4 cells.
- Baseline reference score on this phase: overall 36.92 (no_gender Eng 32.54, no_gender Bangla 38.12, gender Eng 32.99, gender Bangla 44.01). Your baseline run should land near that — use it as a sanity check.
- Organizer repo: https://github.com/SwapnilKhandoker101/FLAG_2027 (dataset layout, baseline description). Evaluation plan: https://arxiv.org/abs/2609.17913
- Baseline method: FOP — "Fusion and Orthogonal Projection" two-branch network over pre-extracted embeddings (VGGFace 4096-d faces, ECAPA-TDNN 192-d voices). Code: https://github.com/msaadsaeed/FOP
- Data (Google Drive, may need me to download): https://drive.google.com/drive/folders/1YFVLHIWu0yBQYOIgjTvfK7d_M_fsfzn8
  - train_set/features/faces/train_English_faces.csv (6485 x 4096 + label), voices/train_English_voices.csv (6485 x 192 + label)
  - dev_set/{no_gender,gender}/{English_test,Bangla_test}.txt pair lists: "<key> <voice_path> <face_path>"
  - dev_set/{no_gender,gender}/features/{English,Bangla}_test_{faces,voices}.csv (row order = pair list order)

## Submission format (from the competition page)
ZIP with exactly this layout (create with `zip -r submission.zip no_gender gender` from inside the folder):
  no_gender/sub_score_v4_English_heard.txt
  no_gender/sub_score_v4_Bangla_unheard.txt
  gender/sub_score_v4_English_heard.txt
  gender/sub_score_v4_Bangla_unheard.txt
Each file: one line per trial "<key> <score>", space separated, no header. Score is a DISTANCE: lower = more likely same person. Every key from the matching dev pair list must appear. Before submitting, validate: 4 files exist, line counts equal the pair list counts, all keys match, all scores are finite numbers.

## Steps
1. Get the data (ask me to download from Drive if you can't; tell me exactly which folder to put it in).
2. Train the FOP baseline on the English training features (clone the FOP repo or reimplement minimally in PyTorch). Score each dev pair as the distance between the face and voice embeddings in the learned space.
3. Build and validate submission.zip as above. If you can, compute a local sanity check (e.g., score distribution) — ground truth labels are not public, so the real EER comes from Codabench.
4. Show me the zip layout + line counts and WAIT for my OK before submitting.
5. Submit via the Codabench REST API (base https://www.codabench.org/api/). Credentials come from env vars CODABENCH_USER and CODABENCH_PASS — never print them. Flow (verified from Codabench source, codalab/codabench develop branch: src/static/js/ours/client.js create_dataset + src/static/riot/competitions/detail/submission_upload.tag):
   a. POST /api/api-token-auth/ form data {username, password} -> {"token": "..."}; then use header "Authorization: Token <token>" on all API calls.
   b. Optional check: GET /api/can_make_submission/30374/
   c. POST /api/datasets/ JSON {"type": "submission", "competition": 18062, "request_sassy_file_name": "submission.zip", "file_name": "submission.zip", "file_size": <bytes>} -> response has "key" and "sassy_url".
   d. PUT the raw zip bytes to sassy_url with header "Content-Type: application/zip" (no auth header; it's a presigned storage URL).
   e. PUT /api/datasets/completed/<key>/
   f. POST /api/submissions/ JSON {"data": "<key>", "phase": 30374, "tasks": [36068], "fact_sheet_answers": null, "organization": null, "queue": null} -> returns the submission (with "id").
   g. Poll GET /api/submissions/<id>/ every ~30s until status is "Finished" or "Failed". If Failed, GET /api/submissions/<id>/get_details/ and show me the logs.
   h. Confirm it shows on https://www.codabench.org/api/phases/30374/get_leaderboard/ . If it finished but is not on the leaderboard, POST /api/submissions/<id>/submission_leaderboard_connection/ .
   Write this as one small Python script (requests) — submit.py <zip_path> — so I can reuse it for future submissions.
6. Report: the scores per cell vs the baseline numbers above.

If anything in the API flow returns an unexpected error (e.g., 400/403), stop and show me the response body instead of guessing around it.
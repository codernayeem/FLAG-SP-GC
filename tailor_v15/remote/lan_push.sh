#!/usr/bin/env bash
# 11-17: fast path over the office LAN (both PCs on 10.34.3.0/24; each WSL is behind its own NAT). Streams the feature
# files (same whitelist as sync_up.sh) as tar through ML27's Windows OpenSSH (user@10.34.3.59, key id_kminds1) into
# ML27's WSL via wsl.exe + ~/.cache/.k27/rx.sh. ~63 MB/s measured. Then sync_up.sh re-runs over Tailscale with
# --checksum semantics of rsync (only file checksums cross the slow link) to verify / fix every file.
set -e
cd "$(dirname "$0")/../.."
E="facenet arcface_r100 farl_b16 clip_vith14 pe_core_l14 metaclip2_g14 wespeaker_r293 ecapa_sb wespeaker_r34 aud24_l12 vb2_samr100ft aud24_l6 aud24_l18 audemo_l6 mivolo_v2 audeering_age_gender insightface_genderage"
T=$(mktemp)
cd tailor_data/features
for s in */; do s=${s%/}
  ls $s/*.parquet $s/*.json 2>/dev/null >> $T || true
  for e in $E; do [ -d $s/$e ] && find -L $s/$e -type f ! -name "windows.*" >> $T; done
done
echo "$(date '+%F %T') lan_push: $(wc -l < $T) files, $(cat $T | xargs du -cbL | tail -1 | cut -f1) bytes"
tar chf - -T $T | ssh -o BatchMode=yes -i ~/.ssh/id_kminds1 -o IdentitiesOnly=yes -o LogLevel=ERROR user@10.34.3.59 \
  wsl.exe -d Ubuntu -u vscode -- bash /home/vscode/.cache/.k27/rx.sh /home/vscode/.cache/.k27/tailor_data/features
echo "$(date '+%F %T') lan_push: stream done"
cd ../..
sed "s/rsync -a -L --partial/rsync -a -L -c --partial/" tailor_v15/remote/sync_up.sh > tailor_v15/remote/.verify_sync.sh
bash tailor_v15/remote/.verify_sync.sh
echo "$(date '+%F %T') lan_push: verified"

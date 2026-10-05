#!/usr/bin/env bash
# Encoder grid, all data, base recipe.
cd "$(dirname "$0")/.."
for f in senet50_vggface2 facenet adaface_ir101 arcface_r50 adaface_ir50; do
  .venv/bin/python -m tv1.run tailor_v1/configs/base.yaml --name "g1_${f}__w293" --set "face=[$f]" 2>&1 | grep -E "^\[.*\] (CV|EST)|Error"
done
for v in wespeaker_r34 ecapa_sb ecapa_org wavlm_sv; do
  .venv/bin/python -m tv1.run tailor_v1/configs/base.yaml --name "g1_senet__${v}" --set "face=[senet50_vggface2]" "voice=[$v]" 2>&1 | grep -E "^\[.*\] (CV|EST)|Error"
done

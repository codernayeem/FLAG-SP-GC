set -e
cd /home/vscode/FLAG-SP-GC
P=.venv/bin/python
$P model_selection/joint.py full_joint --face pe_core_g14,metaclip2_g14,arcface_r50,pe_core_l14,senet50_vggface2,farl_b16 --voice vb2_samr100,redimnet2_b6,aud24_l12,wespeaker_r293,ecapa2,redimnet_m,aud24_l15,wavlm_sv --over '{"train.batch": 1024, "model.dim": 512, "model.tau": 0.03, "train.lr": 0.0003, "model.p_in": 0.6}'
$P model_selection/joint.py face_hp    --face pe_core_g14,metaclip2_g14,arcface_r50,pe_core_l14,senet50_vggface2,farl_b16 --over '{"train.batch": 1024, "model.dim": 512, "model.tau": 0.03, "train.lr": 0.0003, "model.p_in": 0.6}'
$P model_selection/joint.py face_voice --face pe_core_g14,metaclip2_g14,arcface_r50,pe_core_l14,senet50_vggface2,farl_b16 --voice vb2_samr100,redimnet2_b6,aud24_l12,wespeaker_r293,ecapa2,redimnet_m,aud24_l15,wavlm_sv
$P model_selection/joint.py face_only  --face pe_core_g14,metaclip2_g14,arcface_r50,pe_core_l14,senet50_vggface2,farl_b16
echo STAGE_J_DONE

"""Impact table: controlled pairs (same recipe, one change) from out/results.csv. Delta < 0 = better (lower EER)."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
r = pd.read_csv(HERE / "out" / "results.csv").drop_duplicates("tag", keep="last").set_index("tag")
C = ["NG-En", "NG-Bn", "G-En", "G-Bn", "overall"]
P = [
    ("dataset", "MAV-Celeb v1 (Urdu/English)", "linear, FaceNet / ECAPA", "fn_ec", "fn_ec_x1"),
    ("dataset", "MAV-Celeb v3 (German/English), added to v1", "linear, FaceNet / ECAPA", "fn_ec_x1", "fn_ec_x2"),
    ("dataset", "MAV-Celeb v1 + v3", "linear, FaceNet / WeSpeaker", "fn_wes", "fn_wes_ext"),
    ("dataset", "VoxCeleb2 test, added to MAV v1+v3", "linear, FaceNet / ECAPA", "fn_ec_x2", "fn_ec_x3"),
    ("dataset", "VoxCeleb2 test, added to MAV v1+v3", "b1 MLP, master features", "b1_base", "b1_x3"),
    ("dataset", "MAV-Celeb v2 (Hindi/English), added to v1+v3", "b1 MLP, master features", "b1_base", "b2_base"),
    ("dataset", "VoxCeleb2 test, added to MAV v1-v3", "b1 MLP, master features", "b2_base", "b2_all_ext"),
    ("dataset", "MAV v1+v3 removed (FLAG 0.5 / VoxCeleb2-dev 0.5)", "tailor MLP, 200k/epoch", "t1_v50", "t1_cv50"),
    ("dataset", "FLAG train removed (VoxCeleb2-dev only)", "tailor MLP, fnet+r100", "t2_r100", "t3_c0"),
    ("dataset", "FLAG share 0.3 -> 0.1 (VoxCeleb2-dev 0.9, no MAV)", "tailor MLP, fnet+r100", "t2_r100", "t3_c10"),
    ("dataset", "VoxCeleb2 test + VoxBlink2 (0.1 each)", "tailor, fnet+r100, 50k/epoch", "t3_e50k", "t3_mix"),
    ("dataset", "VoxCeleb2 test + VoxBlink2 (0.1 each)", "tailor + attributes", "t5_attr", "t5_attr_mix"),
    ("dataset", "VoxCeleb2 test + VoxBlink2 (0.1 each)", "G family (within-gender + hard)", "t11_wg03", "t11_mix"),
    ("dataset", "VoxBlink2 share 0.1 -> 0.2", "NG family (hard + windows)", "t9_hb03_win03", "t12_vb"),
    ("dataset", "FLAG train faces augmented (flip/blur/bright)", "linear, FaceNet / WeSpeaker", "fn_wes", "fn_wes_faug"),
    ("dataset", "FLAG train faces + voices augmented", "MLP m2", "m2", "m2_aug"),
    ("face", "+ VGGFace fc7 (to FaceNet)", "linear, MAV v1+v3", "fwe_x2", "fvwe_x2"),
    ("face", "+ VGGFace fc7 (to FaceNet + r100)", "tailor, with VoxCeleb2-dev", "t3_e50k", "t3_vgg_e50k"),
    ("face", "+ VGGFace fc7", "tailor + attributes", "t5_attr", "t5_attr_vgg"),
    ("face", "+ ArcFace r100 (184 train identities)", "linear, MAV v1+v3", "fwe_x2", "fr_we_x2"),
    ("face", "ArcFace r100 replaces VGGFace fc7 (6k identities)", "tailor MLP, 200k/epoch", "t1_v50", "t2_r100"),
    ("face", "FaceNet removed (r100 only)", "tailor MLP, 200k/epoch", "t2_r100", "t3_r100only"),
    ("face", "+ SENet50-VGGFace2 (to FaceNet)", "tailor MLP, 200k/epoch", "t1_v50_fn", "t2_senet"),
    ("face", "+ SENet50-VGGFace2 (to FaceNet + r100)", "tailor MLP, 200k/epoch", "t2_r100", "t3_senet"),
    ("face", "+ SENet50-VGGFace2", "G family", "t6_wg1_attr", "t7_senet"),
    ("face", "+ AdaFace IR101", "NG family", "t12_e30k", "t13_ada"),
    ("face", "AdaFace IR101 replaces r100", "NG family", "t12_e30k", "t13_ada_nor100"),
    ("face", "+ AdaFace IR101", "G family", "t11_wg03", "t14_ada"),
    ("face", "+ ArcFace r50", "NG family", "t12_e30k", "t13_r50"),
    ("face", "+ ArcFace r50", "G family", "t11_wg03", "t14_r50"),
    ("face", "+ ViT age embedding", "linear, WeSpeaker + ECAPA", "fn_wes_ec", "fn_ag_wes_ec"),
    ("face", "+ handcrafted image/audio statistics", "linear", "fn_wes", "fn_hc_wes_hc"),
    ("attr", "+ age/gender attributes (MiVOLO face, audeering voice)", "tailor, 50k/epoch", "t3_e50k", "t5_attr"),
    ("voice", "WeSpeaker r293 replaces ECAPA", "linear, FaceNet", "fn_ec", "fn_wes"),
    ("voice", "+ ECAPA (to WeSpeaker r293)", "linear, FaceNet", "fn_wes", "fn_wes_ec"),
    ("voice", "+ WavLM-SV", "MLP m1", "m1", "m3"),
    ("voice", "+ WavLM-SV", "b2 MLP", "b2_base", "b2_wavlm"),
    ("voice", "+ WeSpeaker r34", "tailor MLP, 200k/epoch", "t2_r100", "t3_w34"),
    ("voice", "+ WeSpeaker r34", "NG family", "t9_hb03_win03", "t12_w34"),
    ("voice", "+ WeSpeaker r34", "G family", "t6_wg1_attr", "t7_w34"),
    ("voice", "+ ECAPA organiser recipe", "tailor + attributes, mixed sources", "t5_attr_mix", "t8_eorg"),
    ("voice", "+ language-ID embedding", "NG family", "t12_e30k", "t13_lid"),
    ("voice", "+ language-ID probabilities", "NG family", "t12_e30k", "t13_lidp"),
    ("voice", "+ language-ID embedding", "G family", "t11_wg03", "t14_lid"),
    ("voice", "+ language-ID probabilities", "G family", "t11_wg03", "t14_lidp"),
]
rows = []
for kind, f, ctx, b, v in P:
    d = r.loc[v, C].astype(float) - r.loc[b, C].astype(float)
    rows.append([kind, f, ctx, b, v, float(r.loc[b, "overall"]), float(r.loc[v, "overall"])] + d.round(2).tolist())
df = pd.DataFrame(rows, columns=["kind", "factor", "context", "base", "variant", "base_overall", "variant_overall",
                                 "dNG-En", "dNG-Bn", "dG-En", "dG-Bn", "d_overall"])
df.to_csv(HERE / "out" / "impact.csv", index=False)
pd.set_option("display.width", 250)
print(df.drop(columns=["base", "variant", "context"]).to_string(index=False))

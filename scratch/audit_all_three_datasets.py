import pandas as pd
from pathlib import Path

p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

m1 = pd.read_parquet(p1 / 'ext_vox2test_metadata.parquet')
m2 = pd.read_parquet(p2 / 'ext_mavv1_metadata.parquet')
m3 = pd.read_parquet(p3 / 'ext_mavv3_metadata.parquet')

print('=' * 80)
print(' AUDIT OF ALL 3 EXTERNAL DATASETS EXTRACTED ON KAGGLE GPU')
print('=' * 80)
print(f'Dataset 1 (VoxCeleb2 Test) : {len(m1):5d} pairs across {m1["identity"].nunique():3d} unique identities')
print(f'Dataset 2 (Celebrity Set 2): {len(m2):5d} pairs across {m2["identity"].nunique():3d} unique identities')
print(f'Dataset 3 (Celebrity Set 3): {len(m3):5d} pairs across {m3["identity"].nunique():3d} unique identities')
print('-' * 80)

total_pairs = len(m1) + len(m2) + len(m3)
all_ids = set(m1['identity']).union(set(m2['identity'])).union(set(m3['identity']))
print(f'TOTAL EXTERNAL CLEAN PAIRS      : {total_pairs}')
print(f'TOTAL UNIQUE EXTERNAL IDENTITIES: {len(all_ids)}')
print('-' * 80)

print(f'Overlap D1 & D2: {len(set(m1["identity"]).intersection(set(m2["identity"])))}')
print(f'Overlap D1 & D3: {len(set(m1["identity"]).intersection(set(m3["identity"])))}')
print(f'Overlap D2 & D3: {len(set(m2["identity"]).intersection(set(m3["identity"])))}')

print('=' * 80)
print(' FEATURE MATRIX SHAPES VERIFICATION')
print('=' * 80)
for feat_name, p_list in [
    ('FaceNet (512-D)', [p1 / 'ext_vox2test_facenet_512d.parquet', p2 / 'ext_mavv1_facenet_512d.parquet', p3 / 'ext_mavv3_facenet_512d.parquet']),
    ('ArcFace R100 (512-D)', [p1 / 'ext_vox2test_arcface_r100_512d.parquet', p2 / 'ext_mavv1_arcface_r100_512d.parquet', p3 / 'ext_mavv3_arcface_r100_512d.parquet']),
    ('ECAPA-TDNN (192-D)', [p1 / 'ext_vox2test_ecapa_192d.parquet', p2 / 'ext_mavv1_ecapa_192d.parquet', p3 / 'ext_mavv3_ecapa_192d.parquet']),
    ('WavLM Base+ (512-D)', [p1 / 'ext_vox2test_wavlm_512d.parquet', p2 / 'ext_mavv1_wavlm_512d.parquet', p3 / 'ext_mavv3_wavlm_512d.parquet']),
]:
    shapes = [pd.read_parquet(p).shape for p in p_list]
    print(f'{feat_name:<22}: D1={shapes[0]} | D2={shapes[1]} | D3={shapes[2]}')

df_train = pd.read_csv('nym_data/pairs/train_positives.csv')
print('-' * 80)
print(f'Original FLAG 2027 Challenge Train Set: {len(df_train)} pairs across {df_train["spk_id"].nunique()} identities')
print(f'GRAND TOTAL WITH EXTERNAL DATASETS    : {total_pairs + len(df_train)} pairs across {len(all_ids) + df_train["spk_id"].nunique()} identities!')
print('=' * 80)

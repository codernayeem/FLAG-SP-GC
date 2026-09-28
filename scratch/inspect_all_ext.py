import pandas as pd
from pathlib import Path

p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

m1 = pd.read_parquet(p1 / 'ext_vox2test_metadata.parquet')
m3 = pd.read_parquet(p3 / 'ext_mavv3_metadata.parquet')

print(f'Dataset 1: {len(m1)} pairs, {m1["identity"].nunique()} unique identities')
print(f'Dataset 3: {len(m3)} pairs, {m3["identity"].nunique()} unique identities')
print('Overlap between 1 and 3 identities:', len(set(m1['identity']).intersection(set(m3['identity']))))

fn1 = pd.read_parquet(p1 / 'ext_vox2test_facenet_512d.parquet')
arc1 = pd.read_parquet(p1 / 'ext_vox2test_arcface_r100_512d.parquet')
ec1 = pd.read_parquet(p1 / 'ext_vox2test_ecapa_192d.parquet')
wav1 = pd.read_parquet(p1 / 'ext_vox2test_wavlm_512d.parquet')

fn3 = pd.read_parquet(p3 / 'ext_mavv3_facenet_512d.parquet')
arc3 = pd.read_parquet(p3 / 'ext_mavv3_arcface_r100_512d.parquet')
ec3 = pd.read_parquet(p3 / 'ext_mavv3_ecapa_192d.parquet')
wav3 = pd.read_parquet(p3 / 'ext_mavv3_wavlm_512d.parquet')

print(f'Shapes D1: FaceNet {fn1.shape}, ArcFace {arc1.shape}, ECAPA {ec1.shape}, WavLM {wav1.shape}')
print(f'Shapes D3: FaceNet {fn3.shape}, ArcFace {arc3.shape}, ECAPA {ec3.shape}, WavLM {wav3.shape}')

"""tailor: local (RTX 4070) embedding extraction for every encoder and every split.

Layout under TAILOR_DATA (default <repo>/tailor_data, gitignored):
    raw/                      downloaded archives and their extracted media
    features/<source>/<enc>/  flag.features.cache layout (index.parquet, emb.npy, meta.json)
    logs/, reports/
"""

"""tailor: local (RTX 4070) embedding extraction for every encoder and every split.

Layout under TAILOR_DATA (default <repo>/tailor_data, gitignored):
    raw/                      downloaded archives and their extracted media
    features/<source>/<enc>/  flag.features.cache layout (index.parquet, emb.npy, meta.json)
    logs/, reports/
"""

import os as _os
import shutil as _shutil

# ffmpeg (codec degradation in flag.features.voice) is a user-level static build in ~/.local/bin,
# which background shells may not have on PATH.
if _shutil.which("ffmpeg") is None:
    _os.environ["PATH"] = _os.path.expanduser("~/.local/bin") + _os.pathsep + _os.environ.get("PATH", "")

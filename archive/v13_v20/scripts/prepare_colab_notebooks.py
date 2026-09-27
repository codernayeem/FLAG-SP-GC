"""
Prepare standalone, plug-and-play Colab notebooks with direct browser download cells.
"""

import json
from pathlib import Path

colab_dir = Path("master-embedding/codes/colab")
colab_dir.mkdir(parents=True, exist_ok=True)

# 1. Face notebook for Colab
with open("master-embedding/codes/kaggle/gpu1_faces/extract_faces_master.ipynb", "r", encoding="utf-8") as fp:
    nb_faces = json.load(fp)

colab_dl_faces = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Download master_face_embeddings.zip directly from Colab to your machine\n",
        "from google.colab import files\n",
        "files.download('master_face_embeddings.zip')\n"
    ]
}
nb_faces["cells"].append(colab_dl_faces)

out_faces_path = colab_dir / "extract_faces_colab.ipynb"
with open(out_faces_path, "w", encoding="utf-8") as fp:
    json.dump(nb_faces, fp, indent=2)

# 2. Voice notebook for Colab
with open("master-embedding/codes/kaggle/gpu2_voices/extract_voices_master.ipynb", "r", encoding="utf-8") as fp:
    nb_voices = json.load(fp)

colab_dl_voices = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Download master_voice_embeddings.zip directly from Colab to your machine\n",
        "from google.colab import files\n",
        "files.download('master_voice_embeddings.zip')\n"
    ]
}
nb_voices["cells"].append(colab_dl_voices)

out_voices_path = colab_dir / "extract_voices_colab.ipynb"
with open(out_voices_path, "w", encoding="utf-8") as fp:
    json.dump(nb_voices, fp, indent=2)

print("[+] Successfully prepared Colab notebooks:")
print(f"  1. Face Extractor:  {out_faces_path.resolve()}")
print(f"  2. Voice Extractor: {out_voices_path.resolve()}")

import os
import zipfile
import shutil
from pathlib import Path
import json

def package_all_faces():
    upload_dir = Path("nayeem_v6_refined/face_dataset_upload")
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Clean old zips
    for old_zip in upload_dir.glob("*.zip"):
        old_zip.unlink()
        print(f"Removed old zip: {old_zip.name}")

    zip_dest = upload_dir / "flag_all_faces.zip"
    print(f"[*] Packaging all face images into {zip_dest}...")

    # We will write files with clear prefixes:
    # 1. train: dataset/train_set/train_set/faces -> arcname: train/faces/...
    # 2. gender English: dataset/dev_set/gender/English_test/faces -> arcname: gender/English_test/faces/...
    # 3. gender Bangla: dataset/dev_set/gender/Bangla_test/faces -> arcname: gender/Bangla_test/faces/...
    # 4. no_gender English: dataset/dev_set/no_gender/English_test/faces -> arcname: no_gender/English_test/faces/...
    # 5. no_gender Bangla: dataset/dev_set/no_gender/Bangla_test/faces -> arcname: no_gender/Bangla_test/faces/...

    file_groups = [
        ("train", Path("dataset/train_set/train_set/faces"), "train/faces"),
        ("gender_en", Path("dataset/dev_set/gender/English_test/faces"), "gender/English_test/faces"),
        ("gender_bn", Path("dataset/dev_set/gender/Bangla_test/faces"), "gender/Bangla_test/faces"),
        ("no_gender_en", Path("dataset/dev_set/no_gender/English_test/faces"), "no_gender/English_test/faces"),
        ("no_gender_bn", Path("dataset/dev_set/no_gender/Bangla_test/faces"), "no_gender/Bangla_test/faces"),
    ]

    count = 0
    with zipfile.ZipFile(zip_dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, src_dir, arc_prefix in file_groups:
            print(f"  Adding {name} from {src_dir}...")
            group_count = 0
            for f in src_dir.rglob("*.jpg"):
                rel = f.relative_to(src_dir)
                arcname = f"{arc_prefix}/{rel}".replace("\\", "/")
                zf.write(f, arcname=arcname)
                group_count += 1
            print(f"    Added {group_count} images for {name}.")
            count += group_count

    print(f"[+] Total {count} images packaged into {zip_dest} ({zip_dest.stat().st_size / (1024*1024):.2f} MB)")

    # Copy manifest text files
    manifests = [
        ("dataset/train_set/train_set/train_English.txt", "train_English.txt"),
        ("dataset/dev_set/gender/English_test.txt", "gender_English_test.txt"),
        ("dataset/dev_set/gender/Bangla_test.txt", "gender_Bangla_test.txt"),
        ("dataset/dev_set/no_gender/English_test.txt", "no_gender_English_test.txt"),
        ("dataset/dev_set/no_gender/Bangla_test.txt", "no_gender_Bangla_test.txt"),
    ]

    for src_txt, dst_txt in manifests:
        shutil.copy2(src_txt, upload_dir / dst_txt)
        print(f"[+] Copied {dst_txt}")

    # Dataset metadata
    meta = {
        "title": "FLAG Face Raw Images",
        "id": "nayeem898/flag-face-raw-images",
        "licenses": [{"name": "CC0-1.0"}]
    }
    with open(upload_dir / "dataset-metadata.json", "w") as fp:
        json.dump(meta, fp, indent=2)
    print("[+] dataset-metadata.json updated.")

if __name__ == "__main__":
    package_all_faces()

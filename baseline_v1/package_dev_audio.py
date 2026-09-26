import os
import zipfile
from pathlib import Path
import pandas as pd


def package_dev_audio():
    base_dev = Path("f:/FLAG-SP-GC/dataset/dev_set")
    out_dir = Path("f:/FLAG-SP-GC/kaggle_dev_splits")
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks = [
        ("english", [("gender", "English_test"), ("no_gender", "English_test")]),
        ("bangla", [("gender", "Bangla_test"), ("no_gender", "Bangla_test")]),
    ]

    for split_name, track_list in tracks:
        zip_path = out_dir / f"flag_dev_voices_{split_name}.zip"
        manifest_rows = []
        print(f"\nPackaging {split_name} Dev audio...")

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for track_type, lang_folder in track_list:
                voices_dir = base_dev / track_type / lang_folder / "voices"
                wav_files = sorted(list(voices_dir.glob("*.wav")))
                print(f"  + {track_type}/{lang_folder}: {len(wav_files)} files")

                for wav in wav_files:
                    arcname = f"{track_type}/{lang_folder}/voices/{wav.name}"
                    zf.write(wav, arcname=arcname)
                    manifest_rows.append({
                        "track_type": track_type,
                        "lang_folder": lang_folder,
                        "filename": wav.name,
                        "archive_path": arcname,
                    })

            df_man = pd.DataFrame(manifest_rows)
            man_csv = out_dir / f"manifest_dev_{split_name}.csv"
            df_man.to_csv(man_csv, index=False)
            zf.write(man_csv, arcname=f"manifest_dev_{split_name}.csv")

        print(f"  --> Created {zip_path.name} ({zip_path.stat().st_size / (1024*1024):.2f} MB, {len(manifest_rows)} clips)")

    print("\nDev audio packaging complete!")


if __name__ == "__main__":
    package_dev_audio()

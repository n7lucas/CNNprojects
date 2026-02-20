from pathlib import Path
import shutil

def organize_by_prefix(
    src_dir: str | Path,
    dst_dir: str | Path,
    move: bool = False,
    ext: str = ".wav",
):
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob(f"*{ext}"))
    if not files:
        raise FileNotFoundError(f"No {ext} files found in {src_dir}")

    for f in files:
        # label = substring before first underscore
        # e.g., "murmur_56465665.wav" -> "murmur"
        name = f.stem
        if "_" not in name:
            # skip or put in "unknown"
            label = "unknown"
        else:
            label = name.split("_", 1)[0].lower().strip()

        out_dir = dst_dir / label
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path = out_dir / f.name
        if move:
            shutil.move(str(f), str(out_path))
        else:
            shutil.copy2(str(f), str(out_path))

    print(f"Done. Organized {len(files)} files into {dst_dir}")

organize_by_prefix("C:/Users/LUCAS/Desktop/Coisas/CNN/HearBeatClassification/data/set_a",
                   "C:/Users/LUCAS/Desktop/Coisas/CNN/HearBeatClassification/data/organized_set_a",
    move=False
    )
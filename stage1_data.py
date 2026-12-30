"""Stage 1: build metadata from filenames and create smaller image copies.

Dataset: https://zenodo.org/records/15388073 (histoImagesWithZoomingLabels.zip)
Extract it to RAW_DIR's parent folder before running this script.
"""
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

RAW_DIR = Path("/content/VIM_Polyp_Histology/histoImagesWithZoomingLabels")
SMALL_DIR = Path("/content/images_1024")
METADATA_CSV = Path("/content/drive/MyDrive/CRC_ML_Project/1_data/vim_polyp_metadata.csv")
MAX_SIDE = 1024


def build_metadata():
    records = []
    for path in RAW_DIR.glob("*/*.tif*"):
        parts = path.stem.split("-")
        patient = re.search(r"patient(\d+)", path.name)
        polyp = re.search(r"(polyp\d+)", path.name)
        category = parts[-3] if len(parts) >= 3 else ""
        records.append({
            "filename": path.name,
            "patient_id": patient.group(1) if patient else None,
            "polyp_id": polyp.group(1) if polyp else "normal",
            "location": parts[3] if len(parts) > 3 else None,
            "category": category,
            "subtype": parts[-2] if len(parts) >= 3 else "",
            "magnification": path.parent.name,
            "label_missing": category == "",
        })
    metadata = pd.DataFrame(records)
    return metadata.sort_values(["magnification", "filename"]).reset_index(drop=True)


def shrink(row):
    src = RAW_DIR / row.magnification / row.filename
    dst = SMALL_DIR / row.magnification / (src.stem + ".png")
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        tmp = dst.with_suffix(".tmp")
        img.save(tmp, format="PNG")
        os.replace(tmp, dst)


if __name__ == "__main__":
    metadata = build_metadata()
    METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(METADATA_CSV, index=False)
    print(f"Images: {len(metadata)} | Patients: {metadata['patient_id'].nunique()} "
          f"| Missing labels: {metadata['label_missing'].sum()}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(shrink, metadata.itertuples(index=False)))
    print("Images ready:", len(list(SMALL_DIR.rglob("*.png"))))

"""Stage 3: balanced patient-level split (fold 0 = test, fold 1 = val, 2-4 = train)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASS_NAMES, DATA_DIR, SPLITS_DIR

FOLDS_CSV = SPLITS_DIR / "folds.csv"


def make_folds(data, seed):
    folds = np.zeros(len(data), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(splitter.split(data, data["category"], groups=data["patient_id"])):
        folds[idx] = k
    return folds


def worst_imbalance(data, folds):
    """How far any class strays from an even 20% per fold (images + patients)."""
    grouped = data.assign(fold=folds).groupby(["fold", "category"])["patient_id"]
    images = grouped.size().unstack(fill_value=0)
    patients = grouped.nunique().unstack(fill_value=0)
    return sum((t / t.sum() - 0.2).abs().to_numpy().max() for t in (images, patients))


if __name__ == "__main__":
    if FOLDS_CSV.exists():
        print("Loading the existing split")
        data = pd.read_csv(FOLDS_CSV, dtype={"patient_id": str})
    else:
        metadata = pd.read_csv(DATA_DIR / "vim_polyp_metadata.csv", dtype={"patient_id": str})
        data = metadata[metadata["category"].isin(CLASS_NAMES)].reset_index(drop=True)
        data["image_file"] = [
            f"{m}/{Path(f).stem}.png" for m, f in zip(data["magnification"], data["filename"])
        ]
        # The seed is chosen from class counts only, never from model scores
        best_seed = min(range(200), key=lambda s: worst_imbalance(data, make_folds(data, s)))
        print("Most balanced seed:", best_seed)
        data["fold"] = make_folds(data, best_seed)
        data["split"] = data["fold"].map({0: "test", 1: "val"}).fillna("train")
        data.to_csv(FOLDS_CSV, index=False)

    assert data.groupby("patient_id")["fold"].nunique().max() == 1, "Patient leakage!"
    print("Patient overlap: NONE")
    grouped = data.groupby(["category", "split"])["patient_id"]
    order = ["train", "val", "test"]
    print("\nImages:\n", grouped.size().unstack(fill_value=0)[order])
    print("\nPatients:\n", grouped.nunique().unstack(fill_value=0)[order])

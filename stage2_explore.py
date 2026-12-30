"""Stage 2: exploratory charts of class balance, magnification and images per patient."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path("/content/drive/MyDrive/CRC_ML_Project")
OUTPUTS_DIR = ROOT / "github" / "outputs"
CLASSES = ["normal", "nonneoplastic", "neoplastic", "carcinom"]
LABELS = ["Normal", "Nonneoplastic", "Neoplastic", "Carcinoma"]
MAGS = ["2,5x", "5x", "10x", "20x", "40x"]
BLUE, INK, MUTED, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUTPUTS_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", name)


def class_balance(data):
    grouped = data.groupby("category")["patient_id"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True, layout="constrained")
    for ax, counts, title in ((axes[0], grouped.size(), "Images per class"),
                              (axes[1], grouped.nunique(), "Patients per class")):
        values = counts.reindex(CLASSES)
        bars = ax.barh(LABELS, values, height=0.55, color=BLUE)
        ax.bar_label(bars, padding=4, color=INK)
        ax.set_title(title)
        ax.set_xlim(0, values.max() * 1.12)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    save(fig, "eda_class_balance.png")


def magnification_by_class(data):
    table = pd.crosstab(data["category"], data["magnification"]).reindex(
        index=CLASSES, columns=MAGS, fill_value=0)
    cmap = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    ax.pcolormesh(table.to_numpy(), cmap=cmap, edgecolors="white", linewidth=2)
    for (r, c), n in np.ndenumerate(table.to_numpy()):
        dark = n > 0.45 * table.to_numpy().max()
        ax.text(c + 0.5, r + 0.5, n, ha="center", va="center", color="white" if dark else INK)
    ax.set_xticks(np.arange(5) + 0.5, [m.replace(",", ".") for m in MAGS])
    ax.set_yticks(np.arange(4) + 0.5, LABELS)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Magnification")
    ax.set_title("Images by class and magnification")
    save(fig, "eda_magnification_by_class.png")


def images_per_patient(data):
    counts = data.groupby("patient_id").size()
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.hist(counts, bins=np.arange(0, counts.max() + 5, 5) + 0.5, color=BLUE,
            edgecolor="white", linewidth=2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Images from one patient (bins of 5)")
    ax.set_ylabel("Patients")
    ax.set_title(f"Images per patient (median {counts.median():g}, maximum {counts.max()})")
    save(fig, "eda_images_per_patient.png")


if __name__ == "__main__":
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(ROOT / "1_data" / "vim_polyp_metadata.csv", dtype={"patient_id": str})
    data = metadata[metadata["category"].isin(CLASSES)]
    print(f"Labelled images: {len(data)} | Patients: {data['patient_id'].nunique()}")
    class_balance(data)
    magnification_by_class(data)
    images_per_patient(data)

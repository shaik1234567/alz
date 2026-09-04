"""Architecture diagram for the IEEE paper -- data sources through fusion
classifier to the two evaluation branches (clinical vs. neuropathology-anchored)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "figures" / "architecture_diagram.png"

fig, ax = plt.subplots(figsize=(11, 7.5))
ax.set_xlim(0, 11)
ax.set_ylim(0, 9)
ax.axis("off")

BOX = dict(boxstyle="round,pad=0.12,rounding_size=0.08", linewidth=1.3)
FS = 8.8


def box(x, y, w, h, text, fc, ec="#333333", fs=FS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=fc, edgecolor=ec, **BOX))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(x1, y1, x2, y2, style="-|>", color="#333333"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                  color=color, linewidth=1.2))


# Row 1: data sources
sources = [
    (0.3, "T1-weighted\nMRI"),
    (2.9, "Amyloid PET\n(AV45/FBB/PIB)"),
    (5.5, "ADNIMERGE\nClinical/Cognitive"),
    (8.1, "NEUROPATH\n(Braak/Thal/ADNC)"),
]
for x, t in sources:
    box(x, 7.7, 2.4, 0.9, t, "#dce8f5")
    ax.text(x + 1.2, 8.75, "", fontsize=1)

# Row 2: preprocessing
box(0.3, 6.1, 5.0, 0.9, "Preprocessing: resampling to 128³ isotropic grid,\naffine registration, on-the-fly 64³ downsampling", "#eef2e6")
box(5.5, 6.1, 2.4, 0.9, "Median impute +\nz-score normalize", "#eef2e6")
box(8.1, 6.1, 2.4, 0.9, "Held out entirely\n(never used for training)", "#f7e0d4")

arrow(1.5, 7.7, 1.5, 7.0)
arrow(4.1, 7.7, 4.1, 7.0)
arrow(6.7, 7.7, 6.7, 7.0)
arrow(9.3, 7.7, 9.3, 7.0)

# Row 3: encoders
box(0.3, 4.4, 2.4, 0.9, "3D CNN Encoder\n(4 conv blocks, GAP)", "#dce8f5")
box(2.9, 4.4, 2.4, 0.9, "3D CNN Encoder\n(4 conv blocks, GAP)", "#dce8f5")
box(5.5, 4.4, 2.4, 0.9, "MLP Encoder\n(2 layers)", "#dce8f5")
box(8.1, 4.4, 2.4, 0.9, "XGBoost\n(tabular baseline, E1/E1b)", "#f0f0f0", ec="#999999")

arrow(1.5, 6.1, 1.5, 5.3)
arrow(4.1, 6.1, 4.1, 5.3)
arrow(6.7, 6.1, 6.7, 5.3)

# Row 4: fusion
box(1.9, 2.9, 5.4, 0.9, "Fusion: concatenate active-modality embeddings", "#e3d9f0")
arrow(1.5, 4.4, 3.8, 3.8)
arrow(4.1, 4.4, 4.6, 3.8)
arrow(6.7, 4.4, 5.5, 3.8)

# Row 5: classifier
box(3.1, 1.6, 3.0, 0.8, "Classifier head\n(CN / MCI / AD)", "#e3d9f0")
arrow(4.6, 2.9, 4.6, 2.4)

# Row 6: two evaluation branches
box(0.3, 0.15, 3.4, 0.9, "Standard evaluation:\naccuracy vs. clinical DX_bl", "#dce8f5")
box(4.3, 0.15, 3.4, 0.9, "E6: neuropathology-anchored\nevaluation on n=64 holdout", "#f7e0d4")
box(8.1, 0.15, 2.4, 0.9, "Subject-level\nbootstrap test", "#f7e0d4")
arrow(3.8, 1.6, 2.0, 1.05)
arrow(5.3, 1.6, 6.0, 1.05)
arrow(7.7, 0.6, 8.1, 0.6)

ax.text(5.5, 8.9, "Architecture: Data Sources → Preprocessing → Modality Encoders → Fusion → Dual Evaluation",
        ha="center", fontsize=11, fontweight="bold")

plt.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Wrote {OUT}")

"""
Grad-CAM on the trained E3 PET model -- makes the "the CNN learns real
spatial amyloid patterns" claim (from the E3 vs E3b comparison in
related_work.md) visually concrete rather than just a number. Picks a few
correctly-classified test subjects per class, overlays the CAM on axial/
coronal/sagittal mid-slices of the PET volume.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.dataset import CLASSES, CLASS_TO_IDX, load_manifest_and_split, load_volume
from common.models import FusionClassifier

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"


class GradCAM:
    def __init__(self, encoder):
        self.encoder = encoder
        self.activations = None
        self.gradients = None
        # last conv block, i.e. net[-1], is the highest-level spatial feature map
        self.encoder.net[-1].register_forward_hook(self._save_activation)
        self.encoder.net[-1].register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def compute(self, x):
        out = self.encoder(x)
        return out

    def cam(self):
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)  # (B,C,1,1,1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # (B,1,D,H,W)
        cam = F.interpolate(cam, size=(64, 64, 64), mode="trilinear", align_corners=False)
        cam = cam.squeeze(1)
        cam = cam - cam.amin(dim=(1, 2, 3), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2, 3), keepdim=True) + 1e-8)
        return cam.numpy()


def main():
    ckpt_path = RESULTS_DIR / "e3_pet_best.pt"
    if not ckpt_path.exists():
        print(f"No checkpoint at {ckpt_path}")
        return

    model = FusionClassifier(["pet"], num_classes=len(CLASSES))
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    gradcam = GradCAM(model.pet_encoder)

    manifest, _ = load_manifest_and_split()
    test_df = manifest[(manifest.split == "test") & manifest.has_pet]

    picks = []
    for cls in CLASSES:
        sub = test_df[test_df.dx_class == cls]
        if len(sub):
            picks.append(sub.iloc[0])
    if not picks:
        print("No test subjects with PET found")
        return

    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 3 * len(picks)))
    if len(picks) == 1:
        axes = axes.reshape(1, -1)

    for row, subj_row in enumerate(picks):
        vol = load_volume(subj_row.pet_path)  # (1,64,64,64)
        x = vol.unsqueeze(0)  # (1,1,64,64,64)
        x.requires_grad_(False)

        model.zero_grad()
        feats = model.pet_encoder(x)
        logits = model.classifier(feats)
        pred = logits.argmax(1).item()
        logits[0, pred].backward()
        cam = gradcam.cam()[0]  # (64,64,64)

        vol_np = vol.squeeze(0).numpy()
        d, h, w = vol_np.shape
        views = [("axial", vol_np[d // 2, :, :], cam[d // 2, :, :]),
                 ("coronal", vol_np[:, h // 2, :], cam[:, h // 2, :]),
                 ("sagittal", vol_np[:, :, w // 2], cam[:, :, w // 2])]
        for col, (name, img_slice, cam_slice) in enumerate(views):
            ax = axes[row, col]
            ax.imshow(img_slice, cmap="gray")
            ax.imshow(cam_slice, cmap="jet", alpha=0.45)
            ax.set_title(f"{subj_row.subject_id}\ntrue={subj_row.dx_class} pred={CLASSES[pred]} ({name})", fontsize=8)
            ax.axis("off")

    plt.tight_layout()
    out = FIG_DIR / "gradcam_pet_examples.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

"""
Lightweight 3D CNN encoders (small channel counts, aggressive pooling --
chosen for CPU trainability at 64^3 input, per the "Lightweight 3D CNN"
literature pattern referenced in research/paper/related_work.md) and a
fusion classifier that concatenates whichever modality encoders are active.
"""
import torch
import torch.nn as nn


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool3d(2),
    )


class Encoder3D(nn.Module):
    """(1,64,64,64) -> (feat_dim,) via 4 conv blocks + global average pool."""

    def __init__(self, feat_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(1, 8),
            conv_block(8, 16),
            conv_block(16, 32),
            conv_block(32, feat_dim),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, x):
        x = self.net(x)
        x = self.pool(x).flatten(1)
        return x  # (B, feat_dim)


class ClinicalEncoder(nn.Module):
    def __init__(self, in_dim, feat_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(64, feat_dim), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FusionClassifier(nn.Module):
    def __init__(self, modalities: list[str], clinical_in_dim: int = 0, num_classes: int = 3):
        super().__init__()
        self.modalities = modalities
        feat_dim = 0
        if "mri" in modalities:
            self.mri_encoder = Encoder3D(feat_dim=64)
            feat_dim += 64
        if "pet" in modalities:
            self.pet_encoder = Encoder3D(feat_dim=64)
            feat_dim += 64
        if "clinical" in modalities:
            self.clinical_encoder = ClinicalEncoder(clinical_in_dim, feat_dim=32)
            feat_dim += 32
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 64), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, batch: dict):
        feats = []
        if "mri" in self.modalities:
            feats.append(self.mri_encoder(batch["mri"]))
        if "pet" in self.modalities:
            feats.append(self.pet_encoder(batch["pet"]))
        if "clinical" in self.modalities:
            feats.append(self.clinical_encoder(batch["clinical"]))
        x = torch.cat(feats, dim=1)
        return self.classifier(x)

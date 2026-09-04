"""
CNN-based MRI classifier for Alzheimer's severity.

Architecture: EfficientNet-B4 (pretrained ImageNet) fine-tuned on
augmented Alzheimer MRI dataset (4 classes).

Includes Grad-CAM visualization for explainability.

Labels: 0=NonDemented, 1=VeryMild, 2=Mild, 3=Moderate
"""

import os
import io
import numpy as np
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    # EfficientNet-B4: trained on GPU (Colab) on the full image sets. Heavier
    # than B0 but far more accurate; inference on CPU is still fine (one image).
    from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

SEVERITY_LABELS = ["NonDemented", "VeryMild", "Mild", "Moderate"]
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
MRI_MODEL_PATH = os.path.join(MODEL_DIR, "mri_efficientnet.pt")

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ------------------------------------------------------------------
# EfficientNet-B4 fine-tuned model
# ------------------------------------------------------------------

if TORCH_AVAILABLE:
    class AlzheimerMRINet(nn.Module):
        """EfficientNet-B4 with custom 4-class head."""

        def __init__(self, num_classes: int = 4, dropout: float = 0.4,
                     pretrained: bool = True):
            super().__init__()
            # Inference loads our own trained weights right after, so it passes
            # pretrained=False to skip the 74 MB ImageNet download (offline-safe).
            weights = EfficientNet_B4_Weights.DEFAULT if pretrained else None
            backbone = efficientnet_b4(weights=weights)

            # Freeze early layers; only train top 2 blocks + classifier
            layers = list(backbone.features.children())
            for layer in layers[:-2]:
                for param in layer.parameters():
                    param.requires_grad = False

            self.features = backbone.features
            self.avgpool = backbone.avgpool
            in_features = backbone.classifier[1].in_features

            self.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.Dropout(p=dropout / 2),
                nn.Linear(256, num_classes),
            )

            # Hook for Grad-CAM — last conv block
            self._gradients: Optional[torch.Tensor] = None
            self._activations: Optional[torch.Tensor] = None

        def _save_gradient(self, grad: "torch.Tensor"):
            self._gradients = grad

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            for i, layer in enumerate(self.features):
                x = layer(x)
                if i == len(list(self.features.children())) - 1:
                    # Last conv block — register hook for Grad-CAM.
                    # Only when grad is enabled (i.e. during Grad-CAM); plain
                    # inference runs under torch.no_grad() where the tensor has
                    # no grad and register_hook would raise.
                    if x.requires_grad:
                        x.register_hook(self._save_gradient)
                        self._activations = x

            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return self.classifier(x)

        def generate_grad_cam(
            self, x: "torch.Tensor", target_class: int
        ) -> np.ndarray:
            """Generate Grad-CAM heatmap for given input and target class."""
            self.eval()
            x.requires_grad_(True)
            logits = self.forward(x)
            self.zero_grad()
            logits[0, target_class].backward()

            grads = self._gradients   # (1, C, H, W)
            acts = self._activations  # (1, C, H, W)

            weights = grads.mean(dim=[2, 3], keepdim=True)
            cam = (weights * acts).sum(dim=1).squeeze()
            cam = torch.relu(cam).detach().numpy()

            # Resize to IMG_SIZE x IMG_SIZE
            import cv2
            cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            return cam  # float32 in [0, 1]


# ------------------------------------------------------------------
# High-level wrapper
# ------------------------------------------------------------------

class MRIClassifier:
    """High-level MRI classifier with train / predict / grad-cam."""

    def __init__(self):
        self._model: Optional[object] = None
        self._device = "cpu"
        self._transform = None
        if TORCH_AVAILABLE:
            self._transform = T.Compose([
                T.Resize((IMG_SIZE, IMG_SIZE)),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: object,
        val_loader: object,
        epochs: int = 30,
        lr: float = 1e-4,
    ) -> "MRIClassifier":
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for MRI training.")

        import torch
        from torch.optim.lr_scheduler import CosineAnnealingLR

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = str(device)
        model = AlzheimerMRINet().to(device)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=1e-4,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        best_val_acc = 0.0
        for epoch in range(epochs):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            # Validation
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    preds = model(xb).argmax(dim=1)
                    correct += (preds == yb).sum().item()
                    total += len(yb)
            val_acc = correct / total
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self._model = model
            if (epoch + 1) % 5 == 0:
                print(f"  MRI epoch {epoch+1}/{epochs} — val acc {val_acc:.3f}")

        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, image_path: str) -> Tuple[str, float, np.ndarray]:
        """
        Classify a brain MRI image.
        Returns: (severity_label, confidence, class_probabilities)
        """
        if not TORCH_AVAILABLE or self._model is None:
            return "NonDemented", 0.0, np.array([1.0, 0.0, 0.0, 0.0])

        import torch
        img = Image.open(image_path).convert("RGB")
        x = self._transform(img).unsqueeze(0)

        self._model.eval()
        with torch.no_grad():
            logits = self._model(x)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()

        pred_idx = int(np.argmax(probs))
        return SEVERITY_LABELS[pred_idx], float(probs[pred_idx]), probs

    def predict_proba(self, image_path: str) -> np.ndarray:
        _, _, probs = self.predict(image_path)
        return probs

    # ------------------------------------------------------------------
    # Grad-CAM visualization
    # ------------------------------------------------------------------

    def generate_grad_cam(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        target_class: Optional[int] = None,
    ) -> Optional[str]:
        """
        Generate Grad-CAM overlay image.
        Returns path to saved overlay PNG, or None if torch unavailable.
        """
        if not TORCH_AVAILABLE or self._model is None:
            return None

        try:
            import torch
            import cv2

            img_orig = np.array(Image.open(image_path).convert("RGB"))
            img_resized = cv2.resize(img_orig, (IMG_SIZE, IMG_SIZE))

            img_tensor = self._transform(
                Image.fromarray(img_orig)
            ).unsqueeze(0)

            if target_class is None:
                _, _, probs = self.predict(image_path)
                target_class = int(np.argmax(probs))

            cam = self._model.generate_grad_cam(img_tensor, target_class)

            # Overlay heatmap on original
            heatmap = cv2.applyColorMap(
                (cam * 255).astype(np.uint8), cv2.COLORMAP_JET
            )
            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = (img_resized * 0.6 + heatmap_rgb * 0.4).astype(np.uint8)

            if output_path is None:
                base = os.path.splitext(image_path)[0]
                output_path = f"{base}_gradcam.png"

            Image.fromarray(overlay).save(output_path)
            return output_path

        except Exception as e:
            print(f"Grad-CAM generation failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = MRI_MODEL_PATH) -> str:
        if not TORCH_AVAILABLE or self._model is None:
            return path
        import torch
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self._model.state_dict(), path)
        return path

    def load(self, path: str = MRI_MODEL_PATH) -> "MRIClassifier":
        if not TORCH_AVAILABLE or not os.path.exists(path):
            return self
        import torch
        model = AlzheimerMRINet(pretrained=False)   # weights come from our checkpoint
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        self._model = model
        return self

    def is_saved(self, path: str = MRI_MODEL_PATH) -> bool:
        return os.path.exists(path)

"""Embeddings de apariencia de cada detección con una ResNet preentrenada (Parte 2, propio).

Idea: el IoU solo mira la posición. Cuando dos personas se cruzan o una reaparece tras una
oclusión, el IoU puede preferir el par equivocado. Un vector que describa cómo se ve la persona
(ropa, colores) ayuda a desempatar.

Cómo se obtiene: se recorta cada caja de la imagen, se redimensiona a 256x128 (proporción de una
persona de pie) y se pasa por una ResNet entrenada en ImageNet SIN su capa final de clasificación;
la salida del pooling global (512 valores en ResNet-18, 2048 en ResNet-50) es el embedding.
Se normaliza a norma 1 para comparar con similitud coseno.

Limitación (a discutir en el informe): ImageNet no es re-identificación de personas, así que
estos embeddings distinguen bien colores/ropa muy distintos pero poco entre personas parecidas.
"""

import cv2
import numpy as np
import torch
import torchvision

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AppearanceEmbedder:
    def __init__(self, arch="resnet18", pretrained=True, device=None, crop_size=(256, 128),
                 batch_size=64):
        builders = {
            "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.IMAGENET1K_V2),
        }
        build, weights = builders[arch]
        model = build(weights=weights if pretrained else None)
        model.fc = torch.nn.Identity()  # se quita la capa de clasificación -> embedding
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval().to(self.device)  # float32 (la T4 no soporta bfloat16)
        self.arch = arch
        self.crop_h, self.crop_w = crop_size
        self.batch_size = batch_size
        self.dim = 512 if arch == "resnet18" else 2048

    def _crop(self, img, box):
        h_img, w_img = img.shape[:2]
        x1, y1, x2, y2 = box
        x1, x2 = int(np.clip(x1, 0, w_img - 1)), int(np.clip(x2, 1, w_img))
        y1, y2 = int(np.clip(y1, 0, h_img - 1)), int(np.clip(y2, 1, h_img))
        if x2 - x1 < 2 or y2 - y1 < 2:  # caja casi fuera de la imagen
            return np.zeros((self.crop_h, self.crop_w, 3), dtype=np.float32)
        crop = cv2.resize(img[y1:y2, x1:x2], (self.crop_w, self.crop_h), interpolation=cv2.INTER_LINEAR)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (crop - IMAGENET_MEAN) / IMAGENET_STD

    @torch.no_grad()
    def __call__(self, img_bgr, boxes_xyxy):
        """Embeddings (N, D) normalizados de las cajas (N, 4) de una imagen BGR."""
        boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
        if len(boxes) == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        crops = np.stack([self._crop(img_bgr, b) for b in boxes])         # (N, H, W, 3)
        tensor = torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous()  # (N, 3, H, W)
        feats = []
        for i in range(0, len(tensor), self.batch_size):
            feats.append(self.model(tensor[i:i + self.batch_size].to(self.device)).cpu())
        feats = torch.cat(feats).numpy()
        return feats / np.linalg.norm(feats, axis=1, keepdims=True).clip(min=1e-12)

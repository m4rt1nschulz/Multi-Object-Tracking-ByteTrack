"""Detector para videos propios: YOLO de Ultralytics preentrenado en COCO (código de terceros).

Se usa solo para OBTENER detecciones en videos arbitrarios (tránsito, demo en vivo); el tracking
es la implementación propia de src/tracker. No sirve el YOLOX de ByteTrack porque sus pesos de
MOT17 solo detectan personas.

El umbral de confianza del detector se deja bajo (0.05 por defecto) para conservar las
detecciones de score bajo que BYTE aprovecha en su segunda asociación.
"""

import numpy as np

# Nombres de clases COCO más útiles para tránsito
COCO_CLASSES = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
VEHICLES = ["car", "motorcycle", "bus", "truck"]


class YoloDetector:
    def __init__(self, model="yolo11n.pt", classes=("person",), conf=0.05, imgsz=960, device=None):
        from ultralytics import YOLO  # import diferido: solo se necesita para videos propios
        self.model = YOLO(model)
        self.class_ids = [COCO_CLASSES[c] for c in classes]
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def __call__(self, img_bgr):
        """Detecciones (N, 5) [x1, y1, x2, y2, score] de las clases elegidas."""
        result = self.model.predict(img_bgr, conf=self.conf, classes=self.class_ids, imgsz=self.imgsz,
                                    device=self.device, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return np.empty((0, 5))
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        return np.column_stack([boxes, scores])

"""Tests chicos de la métrica por distancia entre centros (src/detection_eval.py).

Corren sin pytest: python tests/test_detection_eval.py (con pytest también: python -m pytest tests).
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detection_eval import (average_precision, center_distance, center_distance_ap, coco_ap, match_by_criterion,
                            xywh_to_xyxy)
from eda_utils import box_iou


def make_gt(boxes_by_image):
    """Ground truth COCO mínimo: {image_id: [[x, y, w, h], ...]}."""
    images = [{"id": i, "width": 1000, "height": 1000, "file_name": f"{i}.jpg"} for i in boxes_by_image]
    annotations = [{"id": n, "image_id": i, "bbox": b, "area": b[2] * b[3], "iscrowd": 0, "category_id": 1}
                   for n, (i, b) in enumerate(((i, b) for i, bs in boxes_by_image.items() for b in bs), start=1)]
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "defecto"}]}


def iou_ap(gt, predictions):
    return average_precision(match_by_criterion(gt, predictions, "iou", 0.5))


def close(a, b):
    # Como pycocotools, la precisión es tp / (tp + fp + ε): con una sola predicción el AP es 1 − 2e-16.
    return abs(a - b) < 1e-9


def test_predicciones_perfectas_dan_ap_1():
    gt = make_gt({1: [[10, 10, 20, 20], [200, 300, 8, 40]], 2: [[50, 60, 100, 30]]})
    predictions = [{"image_id": a["image_id"], "bbox": a["bbox"], "score": 0.9 - 0.1 * k}
                   for k, a in enumerate(gt["annotations"])]
    for k in (0.25, 0.5, 1.0):
        assert close(center_distance_ap(gt, predictions, k), 1.0)
    assert close(iou_ap(gt, predictions), 1.0)
    assert close(coco_ap(gt, predictions)["mAP@0.5"], 1.0)


def test_caja_corrida_con_iou_bajo_pero_centro_cerca_es_acierto():
    # Defecto de 20 × 20 px (l = 20) y predicción del mismo tamaño corrida 8 px: IoU = 240 / 560 ≈ 0,43.
    gt = make_gt({1: [[100, 100, 20, 20]]})
    predictions = [{"image_id": 1, "bbox": [108, 100, 20, 20], "score": 0.8}]
    assert box_iou(xywh_to_xyxy(predictions[0]["bbox"]), xywh_to_xyxy([100, 100, 20, 20])) < 0.5
    assert close(center_distance(predictions[0]["bbox"], [100, 100, 20, 20]), 0.4)
    assert close(center_distance_ap(gt, predictions, k=0.5), 1.0)  # 8 px ≤ 0,5 · 20 px
    assert close(center_distance_ap(gt, predictions, k=0.25), 0.0)  # 8 px > 0,25 · 20 px
    assert close(iou_ap(gt, predictions), 0.0)
    assert close(coco_ap(gt, predictions)["mAP@0.5"], 0.0)


def test_cada_defecto_se_usa_una_vez():
    # Dos predicciones sobre el defecto A (la segunda es un duplicado) y una sobre B.
    # Precisión/recall en orden de confianza: (1, 0,5), (0,5, 0,5), (0,667, 1). Con la envolvente, la precisión
    # vale 1 en los 51 puntos de recall 0–0,5 y 2/3 en los 50 de 0,51–1.
    gt = make_gt({1: [[100, 100, 20, 20], [500, 500, 20, 20]]})
    predictions = [{"image_id": 1, "bbox": [101, 100, 20, 20], "score": 0.9},
                   {"image_id": 1, "bbox": [99, 100, 20, 20], "score": 0.8},
                   {"image_id": 1, "bbox": [500, 502, 20, 20], "score": 0.7}]
    matched = match_by_criterion(gt, predictions, "centro", 0.5)
    assert matched[1]["aciertos"] == [True, False, True]
    expected = (51 + 50 * 2 / 3) / 101
    assert close(center_distance_ap(gt, predictions, 0.5), expected)
    assert close(coco_ap(gt, predictions)["mAP@0.5"], expected)


def test_ap_por_iou_coincide_con_pycocotools():
    # Datos sintéticos con aciertos, cajas corridas, duplicados, falsas alarmas y una foto con 150 predicciones
    # (el tope de COCO es 100 por foto).
    rng = random.Random(0)
    boxes = {i: [[rng.uniform(0, 800), rng.uniform(0, 800), rng.uniform(4, 120), rng.uniform(4, 120)]
                 for _ in range(rng.randint(0, 6))] for i in range(1, 16)}
    gt = make_gt(boxes)
    predictions = []
    for i, bs in boxes.items():
        for b in bs:
            for _ in range(rng.randint(0, 3)):
                jitter = [b[0] + rng.gauss(0, b[2] / 4), b[1] + rng.gauss(0, b[3] / 4),
                          b[2] * rng.uniform(0.6, 1.5), b[3] * rng.uniform(0.6, 1.5)]
                predictions.append({"image_id": i, "bbox": jitter, "score": round(rng.random(), 2)})
        for _ in range(150 if i == 1 else rng.randint(0, 8)):
            predictions.append({"image_id": i, "score": round(rng.random(), 2),
                                "bbox": [rng.uniform(0, 900), rng.uniform(0, 900), rng.uniform(4, 80), rng.uniform(4, 80)]})
    assert abs(iou_ap(gt, predictions) - coco_ap(gt, predictions)["mAP@0.5"]) < 1e-12


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"{len(tests)} tests ok")

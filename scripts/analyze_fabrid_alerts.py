"""Análisis exploratorio de alertas localizadas en FabriD, sólo validación.

Usa los mapas congelados de 04, sin entrenar ni abrir test. Cada componente
conexa de la predicción se compara con cada defecto anotado mediante IoU.
"""

import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import label

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabrid_comparison import binary_mask, load_items


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/fabrid/results_fabrid04_valid_v3.zip"
PREFIX = "results/fabrid/comparacion04/"
MANIFEST = ROOT / "reports/fabrid/fab4_split_agrupado.csv"
OUTPUT = ROOT / "reports/fabrid/alertas_localizadas_valid.csv"
IOU_LEVELS = (0.25, 0.10)
FPR_BUDGETS = (0, 0.05, 0.10, 0.20)


def matches(score, gt, threshold):
    """Mayor IoU entre regiones conexas predichas y regiones anotadas."""
    pred_labels, npred = label(score >= threshold)
    gt_labels, ngt = label(gt)
    if not npred or not ngt:
        return 0.0
    pred_area = np.bincount(pred_labels.ravel(), minlength=npred + 1)
    gt_area = np.bincount(gt_labels.ravel(), minlength=ngt + 1)
    inside = (pred_labels > 0) & (gt_labels > 0)
    if not inside.any():
        return 0.0
    pairs = np.stack((pred_labels[inside], gt_labels[inside]), axis=1)
    unique, intersection = np.unique(pairs, axis=0, return_counts=True)
    iou = intersection / (pred_area[unique[:, 0]] + gt_area[unique[:, 1]] - intersection)
    return float(iou.max())


def thresholds_from_normals(maxima, dice_threshold):
    """Cortes que permiten como máximo la fracción indicada de sanas alertadas."""
    ordered = sorted(maxima, reverse=True)
    result = [("Dice previo", dice_threshold)]
    for budget in FPR_BUDGETS:
        allowed = int(np.floor(len(ordered) * budget))
        # Mapas float32: subir al siguiente valor representable en esa precisión.
        result.append((f"hasta {budget:.0%} sanas", float(np.nextafter(
            np.float32(ordered[allowed]), np.float32(np.inf)))))
    return result


def main():
    items = [i for i in load_items(ROOT / "data", MANIFEST) if i["split"] == "valid"]
    by_id = {i["id"]: i for i in items}
    if len(items) != 375 or sum(i["label"] == 0 for i in items) != 93:
        raise ValueError("El split no coincide con la validación congelada de 04")
    rows = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        previous = json.loads(archive.read(PREFIX + "metricas_valid.json"))
        for method in ("YOLO11n_seg", "PatchCore"):
            order = json.loads(archive.read(PREFIX + method + "/orden_imagenes.json"))
            if len(order) != 375 or set(order) != set(by_id):
                raise ValueError(f"Orden de validación incompatible: {method}")
            npz_bytes = archive.read(PREFIX + method + "/mapas_valid.npz")
            with np.load(io.BytesIO(npz_bytes)) as maps:
                maximum_normal = [float(maps[f"map_{k:04d}"].max())
                                  for k, name in enumerate(order) if by_id[name]["label"] == 0]
                saved = previous["YOLO11n-seg" if method == "YOLO11n_seg" else method]["umbral_valid"]
                candidates = thresholds_from_normals(maximum_normal, saved)
                counts = [dict(alerted_normal=0, marked_defective=0,
                               localized={v: 0 for v in IOU_LEVELS}) for _ in candidates]
                for k, name in enumerate(order):
                    item = by_id[name]
                    score = maps[f"map_{k:04d}"]
                    with Image.open(item["path"]) as image:
                        expected = (image.height, image.width)
                    if score.shape != expected or not np.isfinite(score).all():
                        raise ValueError(f"Mapa inválido: {name}")
                    gt = binary_mask(item) if item["label"] else None
                    for j, (_, threshold) in enumerate(candidates):
                        if float(score.max()) < threshold:
                            continue
                        count = counts[j]
                        if gt is None:
                            count["alerted_normal"] += 1
                        else:
                            count["marked_defective"] += 1
                            best_iou = matches(score, gt, threshold)
                            for level in IOU_LEVELS:
                                count["localized"][level] += best_iou >= level
            for (name, threshold), count in zip(candidates, counts):
                rows.append({"metodo": method, "corte": name, "umbral": threshold,
                             "normales": 93, "sanas_alertadas": count["alerted_normal"],
                             "defectuosas": 282, "defectuosas_con_alguna_marca": count["marked_defective"],
                             "localizadas_iou_025": count["localized"][0.25],
                             "localizadas_iou_010": count["localized"][0.10]})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(OUTPUT)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

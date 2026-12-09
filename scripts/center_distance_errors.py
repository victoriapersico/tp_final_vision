"""Errores de localización de una corrida vistos con la distancia entre centros. Sólo valid.

Para una carpeta de corrida (predicciones.json + metricas.json, como las de reports/cisutac/predicciones_bloque_a/)
y con las funciones de src/detection_eval.py:

- AP por distancia entre centros con k = 0,25, 0,5 y 1 (`center_distance_ap`: acierto si el centro predicho está
  a ≤ k·l del centro del defecto, l = sqrt(ancho·alto) de la caja real), AP con el criterio secundario
  "centro + tamaño" (k = 0,5 y lado de la predicción entre 0,5 y 2 veces el del defecto, `SIZE_RATIO_RANGE`) y,
  al lado, el mAP@0.5 por IoU calculado
  de tres formas que tienen que coincidir: con el mismo código que el AP por distancia (`match_by_criterion` +
  `average_precision`), con pycocotools (`coco_ap`) y el guardado en metricas.json. Sin umbral de confianza y
  con las 100 predicciones más confiables por foto, como el mAP.
- Con el umbral de confianza de la corrida (el elegido en valid), qué pasa con cada error de localización del
  diagnóstico (IoU entre 0,1 y 0,5 con su defecto más cercano, `prediction_categories`) si el acierto se decide
  por distancia entre centros. Cada uno pasa a ser acierto, queda como duplicado (su centro está a ≤ k·l de un
  defecto, pero ese defecto ya lo tomó una predicción más confiable), sigue lejos de todos los defectos o, con
  "centro + tamaño", tiene el centro cerca pero un tamaño fuera de rango.

Las corridas de test se saltean sin leer sus predicciones (`load_run`). Sólo imprime; no escribe archivos.

Ejemplo (la A3 de Holes del diagnóstico de reports/cisutac/errores/):
  python scripts/center_distance_errors.py \
      --corrida reports/cisutac/predicciones_bloque_a/holes/holes_A3_tiles640_neg1__valid_tiles640_o20
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_detection_errors import load_run
from detection_eval import (SIZE_RATIO_RANGE, average_precision, center_distance, coco_ap, match_by_criterion,
                            match_detections, prediction_categories, size_ratio)

# (nombre, criterio de match_by_criterion, k). Fijados antes de mirar test; el principal es k = 0,5 sólo por
# distancia y "centro + tamaño" es secundario.
CRITERIA = (("k0.25", "centro", 0.25), ("k0.5", "centro", 0.5), ("k1", "centro", 1.0),
            ("k0.5+tamaño", "centro_tamano", 0.5))
MAIN = "k0.5"


def ap_table(gt, predictions, stored):
    """AP con cada criterio por distancia y mAP@0.5 por IoU con el mismo código, con pycocotools y el guardado."""
    row = {f"AP_centro_{name}": average_precision(match_by_criterion(gt, predictions, criterion, k))
           for name, criterion, k in CRITERIA}
    row["mAP@0.5_mismo_codigo"] = average_precision(match_by_criterion(gt, predictions, "iou", 0.5))
    row["mAP@0.5_pycocotools"] = coco_ap(gt, predictions)["mAP@0.5"]
    row["mAP@0.5_metricas_json"] = stored
    return row


def status(hit, box, truth_boxes, criterion, k):
    """Qué es, con un criterio por distancia, una predicción: acierto, duplicado, lejos o tamaño fuera de rango."""
    if hit:
        return "acierto"
    near = [b for b in truth_boxes if center_distance(box, b) <= k]
    if not near:
        return "lejos"
    low, high = SIZE_RATIO_RANGE
    if criterion == "centro_tamano" and not any(low <= size_ratio(box, b) <= high for b in near):
        return "tamaño"
    return "duplicado"  # cumple con algún defecto, pero ya lo tomó una predicción más confiable


def localization_errors(gt, predictions, threshold):
    """Errores de localización con el umbral (como el diagnóstico) y su estado con la distancia entre centros."""
    boxes = {}
    for a in gt["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a["bbox"])
    strict = match_detections(gt, predictions, 0.5, threshold)
    categories = prediction_categories(strict)
    by_center = {name: match_by_criterion(gt, predictions, criterion, k, score_threshold=threshold, max_dets=None)
                 for name, criterion, k in CRITERIA}
    hit = {name: {i: h for image in m.values() for i, h in zip(image["indices"], image["aciertos"])}
           for name, m in by_center.items()}
    rows = []
    for image_id, image in strict.items():
        for d in image["detalle"]:
            if categories[d["indice"]] != "localizacion":
                continue
            p = predictions[d["indice"]]
            near = boxes[image_id][d["caja_cercana"]]
            row = {"indice": d["indice"], "image_id": image_id, "confianza": p["score"], "iou": d["iou_max"],
                   "lado_defecto_px": (near[2] * near[3]) ** 0.5, "distancia_su_defecto": center_distance(p["bbox"], near),
                   "lado_relativo": size_ratio(p["bbox"], near),
                   "defecto_ya_acertado_iou": image["cajas"][d["caja_cercana"]][1]}
            for name, criterion, k in CRITERIA:
                row[name] = status(hit[name][d["indice"]], p["bbox"], boxes[image_id], criterion, k)
            rows.append(row)
    # Balance completo con el umbral: aciertos por IoU y por distancia, y cuántos aciertos por IoU dejan de serlo.
    iou_hits = {d["indice"] for image in strict.values() for d in image["detalle"] if d["emparejada"]}
    balance = {}
    for name, _, _ in CRITERIA:
        center_hits = {i for i, h in hit[name].items() if h}
        balance[name] = {"aciertos_iou": len(iou_hits), "aciertos_centro": len(center_hits),
                         "aciertos_iou_que_dejan_de_serlo": len(iou_hits - center_hits),
                         "predicciones": len(hit[name]),
                         "defectos_encontrados": sum(sum(image["encontrados"]) for image in by_center[name].values()),
                         "defectos": len(gt["annotations"])}
    return rows, balance


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corrida", type=Path, required=True, help="carpeta con predicciones.json y metricas.json")
    args = parser.parse_args()
    run = load_run(args.corrida)
    if run is None:
        sys.exit(f"{args.corrida.name} no es de valid: no se abre")
    gt, predictions, metrics = run["gt"], run["predictions"], run["metrics"]
    threshold = metrics["umbral_confianza"]
    print(f"Corrida: {run['corrida']}  ({len(gt['images'])} fotos, {len(gt['annotations'])} defectos, "
          f"{len(predictions)} predicciones; umbral de valid {threshold})\n")

    print("AP sin umbral, 100 predicciones por foto:")
    for name, value in ap_table(gt, predictions, metrics["mAP@0.5"]).items():
        print(f"  {name:<28} {value:.4f}")

    rows, balance = localization_errors(gt, predictions, threshold)
    print(f"\nErrores de localización con umbral {threshold}: {len(rows)}")
    for name, _, _ in CRITERIA:
        counts = Counter(r[name] for r in rows)
        size = f", {counts['tamaño']:>2} con tamaño fuera de rango" if counts["tamaño"] else ""
        mark = "  (principal)" if name == MAIN else ""
        print(f"  {name:<12}: {counts['acierto']:>2} pasan a acierto, {counts['duplicado']:>2} quedan como duplicado,"
              f" {counts['lejos']:>2} siguen lejos{size}{mark}")

    print(f"\nBalance con umbral {threshold} (todas las predicciones sobre el umbral):")
    for name, b in balance.items():
        print(f"  {name:<12}: aciertos {b['aciertos_iou']} por IoU → {b['aciertos_centro']} por distancia "
              f"(de {b['predicciones']} predicciones); aciertos por IoU que dejan de serlo: "
              f"{b['aciertos_iou_que_dejan_de_serlo']}; defectos encontrados {b['defectos_encontrados']}/{b['defectos']}")

    print(f"\nDetalle de los errores de localización (distancias en lados l del defecto), por confianza:")
    header = ["image_id", "confianza", "iou", "lado_defecto_px", "distancia_su_defecto", "lado_relativo",
              "defecto_ya_acertado_iou", *(name for name, _, _ in CRITERIA)]
    print("  " + "  ".join(f"{h:>12}" for h in header))
    for r in sorted(rows, key=lambda r: -r["confianza"]):
        cells = [r["image_id"], f"{r['confianza']:.3f}", f"{r['iou']:.3f}", f"{r['lado_defecto_px']:.1f}",
                 f"{r['distancia_su_defecto']:.3f}", f"{r['lado_relativo']:.2f}",
                 "sí" if r["defecto_ya_acertado_iou"] else "no", *(r[name] for name, _, _ in CRITERIA)]
        print("  " + "  ".join(f"{c:>12}" for c in cells))


if __name__ == "__main__":
    main()

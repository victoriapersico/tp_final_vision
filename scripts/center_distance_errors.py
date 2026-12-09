"""Errores de localización de una corrida vistos con la distancia entre centros. Sólo valid.

Para una carpeta de corrida (predicciones.json + metricas.json, como las de reports/cisutac/predicciones_bloque_a/)
y con las funciones de src/detection_eval.py:

- AP por distancia entre centros con k = 0,25, 0,5 y 1 (`center_distance_ap`: acierto si el centro predicho está
  a ≤ k·l del centro del defecto, l = sqrt(ancho·alto) de la caja real) y, al lado, el mAP@0.5 por IoU calculado
  de tres formas que tienen que coincidir: con el mismo código que el AP por distancia (`match_by_criterion` +
  `average_precision`), con pycocotools (`coco_ap`) y el guardado en metricas.json. Sin umbral de confianza y
  con las 100 predicciones más confiables por foto, como el mAP.
- Con el umbral de confianza de la corrida (el elegido en valid), qué pasa con cada error de localización del
  diagnóstico (IoU entre 0,1 y 0,5 con su defecto más cercano, `prediction_categories`) si el acierto se decide
  por distancia entre centros. Cada uno pasa a ser acierto, queda como duplicado (su centro está a ≤ k·l de un
  defecto, pero ese defecto ya lo tomó una predicción más confiable) o sigue lejos de todos los defectos.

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
from detection_eval import (average_precision, center_distance, center_distance_ap, coco_ap, match_by_criterion,
                            match_detections, prediction_categories)

KS = (0.25, 0.5, 1.0)  # 0,5 es el criterio principal, fijado antes de mirar resultados
MAIN_K = 0.5


def ap_table(gt, predictions, stored):
    """AP por distancia con cada k y mAP@0.5 por IoU con el mismo código, con pycocotools y el guardado."""
    row = {f"AP_centro_k{k:g}": center_distance_ap(gt, predictions, k) for k in KS}
    row["mAP@0.5_mismo_codigo"] = average_precision(match_by_criterion(gt, predictions, "iou", 0.5))
    row["mAP@0.5_pycocotools"] = coco_ap(gt, predictions)["mAP@0.5"]
    row["mAP@0.5_metricas_json"] = stored
    return row


def localization_errors(gt, predictions, threshold):
    """Errores de localización con el umbral (como el diagnóstico) y su estado con la distancia entre centros."""
    boxes = {}
    for a in gt["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a["bbox"])
    strict = match_detections(gt, predictions, 0.5, threshold)
    categories = prediction_categories(strict)
    by_center = {k: match_by_criterion(gt, predictions, "centro", k, score_threshold=threshold, max_dets=None)
                 for k in KS}
    hit = {k: {i: h for image in m.values() for i, h in zip(image["indices"], image["aciertos"])}
           for k, m in by_center.items()}
    rows = []
    for image_id, image in strict.items():
        for d in image["detalle"]:
            if categories[d["indice"]] != "localizacion":
                continue
            p = predictions[d["indice"]]
            near = boxes[image_id][d["caja_cercana"]]
            closest = min(center_distance(p["bbox"], b) for b in boxes[image_id])
            row = {"indice": d["indice"], "image_id": image_id, "confianza": p["score"], "iou": d["iou_max"],
                   "lado_defecto_px": (near[2] * near[3]) ** 0.5, "distancia_su_defecto": center_distance(p["bbox"], near),
                   "distancia_mas_cercano": closest, "defecto_ya_acertado_iou": image["cajas"][d["caja_cercana"]][1]}
            for k in KS:
                row[f"k{k:g}"] = ("acierto" if hit[k][d["indice"]] else "duplicado" if closest <= k else "lejos")
            rows.append(row)
    # Balance completo con el umbral: aciertos por IoU y por distancia, y cuántos aciertos por IoU dejan de serlo.
    iou_hits = {d["indice"] for image in strict.values() for d in image["detalle"] if d["emparejada"]}
    balance = {}
    for k in KS:
        center_hits = {i for i, h in hit[k].items() if h}
        balance[k] = {"aciertos_iou": len(iou_hits), "aciertos_centro": len(center_hits),
                      "aciertos_iou_que_dejan_de_serlo": len(iou_hits - center_hits),
                      "predicciones": len(hit[k]),
                      "defectos_encontrados": sum(sum(image["encontrados"]) for image in by_center[k].values()),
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
        print(f"  {name:<24} {value:.4f}")

    rows, balance = localization_errors(gt, predictions, threshold)
    print(f"\nErrores de localización con umbral {threshold}: {len(rows)}")
    for k in KS:
        counts = Counter(r[f"k{k:g}"] for r in rows)
        mark = "  (principal)" if k == MAIN_K else ""
        print(f"  k = {k:<4g}: {counts['acierto']:>2} pasan a acierto, {counts['duplicado']:>2} quedan como duplicado,"
              f" {counts['lejos']:>2} siguen lejos{mark}")

    print(f"\nBalance con umbral {threshold} (todas las predicciones sobre el umbral):")
    for k, b in balance.items():
        print(f"  k = {k:<4g}: aciertos {b['aciertos_iou']} por IoU → {b['aciertos_centro']} por distancia "
              f"(de {b['predicciones']} predicciones); aciertos por IoU que dejan de serlo: "
              f"{b['aciertos_iou_que_dejan_de_serlo']}; defectos encontrados {b['defectos_encontrados']}/{b['defectos']}")

    print(f"\nDetalle de los errores de localización (distancias en lados l del defecto), por confianza:")
    header = ["image_id", "confianza", "iou", "lado_defecto_px", "distancia_su_defecto", "defecto_ya_acertado_iou",
              *(f"k{k:g}" for k in KS)]
    print("  " + "  ".join(f"{h:>12}" for h in header))
    for r in sorted(rows, key=lambda r: -r["confianza"]):
        cells = [r["image_id"], f"{r['confianza']:.3f}", f"{r['iou']:.3f}", f"{r['lado_defecto_px']:.1f}",
                 f"{r['distancia_su_defecto']:.3f}", "sí" if r["defecto_ya_acertado_iou"] else "no",
                 *(r[f"k{k:g}"] for k in KS)]
        print("  " + "  ".join(f"{c:>12}" for c in cells))


if __name__ == "__main__":
    main()

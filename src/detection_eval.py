"""Evaluación de detecciones de CISUTAC en coordenadas de la imagen original (propuesta de CIS-6).

Cajas reales: el JSON COCO de scripts/prepare_cisutac_yolo.py. Predicciones: formato de resultados
de COCO, [{"image_id": int, "bbox": [x, y, ancho, alto], "score": float}, ...], en px de la original.

mAP@0.5, mAP@0.5:0.95 y AP_small se calculan con pycocotools (implementación de referencia, `coco_ap`).
El resto agrega lo que pycocotools no reporta: precisión/recall/F1 con un umbral de confianza fijo,
recall por rango de tamaño, intervalos por bootstrap de imágenes y la descomposición de errores
(`error_breakdown`, `error_deltas`).

Como alternativa al IoU, `center_distance_ap` da el AP con un criterio de acierto por distancia entre
centros (el centro predicho a ≤ k·l del centro del defecto, con l = sqrt(ancho·alto) de la caja real), con
el mismo emparejamiento y la misma interpolación que pycocotools (`match_by_criterion`, `average_precision`).
Como criterio secundario, "centro + tamaño" exige además que el lado de la predicción esté entre 0,5 y 2 veces
el del defecto. `paired_bootstrap_ap` compara dos variantes con el bootstrap pareado por foto de
`verificador.paired_bootstrap_map`.
"""

from __future__ import annotations

import contextlib
import io
import math
import random
from collections import Counter, defaultdict

import numpy as np

from eda_utils import SIZE_EDGES, box_iou

SIZE_LABELS = ("< 8 px", "8–16 px", "16–32 px", "32–64 px", "≥ 64 px")
# Grupos de lado equivalente fijados en el protocolo (reports/protocolo_experimental.md, sección 4).
PROTOCOL_EDGES = (16, 32)
PROTOCOL_LABELS = ("< 16 px", "16–32 px", "≥ 32 px")


def xywh_to_xyxy(box):
    return box[0], box[1], box[0] + box[2], box[1] + box[3]


def coco_ap(gt, predictions, max_dets=100):
    """mAP@0.5:0.95, mAP@0.5 y AP por tamaño con pycocotools, en las coordenadas de `gt` (la original).

    Rangos de COCO sobre el `area` de la caja real: small < 32², medium 32²–96², large ≥ 96² px.
    Devuelve None en un rango sin cajas reales. `max_dets` es el máximo de predicciones por imagen.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    keys = ("mAP@0.5:0.95", "mAP@0.5", "mAP@0.75", "AP_small", "AP_medium", "AP_large")
    if not predictions:
        return dict.fromkeys(keys, 0.0)
    truth = COCO()
    truth.dataset = {"info": {}, **gt}
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools imprime índices y su resumen completo
        truth.createIndex()
        detections = truth.loadRes([dict(p, category_id=1) for p in predictions])
        evaluator = COCOeval(truth, detections, "bbox")
        evaluator.params.maxDets = [1, 10, max_dets]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {k: (None if v < 0 else float(v)) for k, v in zip(keys, evaluator.stats[:6])}


def match_detections(gt, predictions, iou_threshold=0.5, score_threshold=0.0):
    """Empareja, imagen por imagen, predicciones y cajas reales como COCO.

    Las predicciones se recorren de mayor a menor confianza y cada una toma la caja real libre con
    mayor IoU (si supera `iou_threshold`). Devuelve por imagen: verdaderos positivos, cantidad de
    predicciones y, para cada caja real, si fue encontrada. En `detalle` queda una fila por predicción,
    en el orden en que se emparejaron: su índice en `predictions`, su mejor IoU con cualquier caja real
    (aunque ya esté tomada), el índice de esa caja en la imagen y si quedó emparejada (`error_breakdown`).
    """
    truths, preds = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        truths[a["image_id"]].append(a)
    for index, p in enumerate(predictions):
        if p["score"] >= score_threshold:
            preds[p["image_id"]].append((index, p))
    matched = {}
    for image in gt["images"]:
        image_id = image["id"]
        found = [False] * len(truths[image_id])
        detail = []
        for index, p in sorted(preds[image_id], key=lambda item: -item[1]["score"]):
            ious = [box_iou(xywh_to_xyxy(p["bbox"]), xywh_to_xyxy(a["bbox"])) for a in truths[image_id]]
            best, best_iou = None, iou_threshold
            for k, iou in enumerate(ious):
                if not found[k] and iou >= best_iou:
                    best, best_iou = k, iou
            if best is not None:
                found[best] = True
            nearest = max(range(len(ious)), key=ious.__getitem__, default=None)
            detail.append({"indice": index, "iou_max": ious[nearest] if ious else 0.0, "caja_cercana": nearest,
                           "emparejada": best is not None})
        matched[image_id] = {"predicciones": len(preds[image_id]),
                             "verdaderos_positivos": sum(found),
                             "cajas": [(a["area"] ** 0.5, hit) for a, hit in zip(truths[image_id], found)],
                             "detalle": detail}
    return matched


def summarize(matched, image_ids=None):
    """Precisión, recall, F1 y recall por rango de tamaño sobre una lista de imágenes (admite repetidas)."""
    image_ids = list(matched) if image_ids is None else image_ids
    tp = sum(matched[i]["verdaderos_positivos"] for i in image_ids)
    n_pred = sum(matched[i]["predicciones"] for i in image_ids)
    boxes = [box for i in image_ids for box in matched[i]["cajas"]]
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / len(boxes) if boxes else 0.0
    result = {"precision": precision, "recall": recall,
              "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    for k, label in enumerate(SIZE_LABELS):
        in_bin = [hit for side, hit in boxes if sum(side >= edge for edge in SIZE_EDGES) == k]
        result[f"recall {label}"] = sum(in_bin) / len(in_bin) if in_bin else None
    return result


def best_f1_threshold(gt, predictions, iou_threshold=0.5, steps=100):
    """Umbral de confianza que maximiza F1. Se elige en valid y después se fija para test."""
    thresholds = [k / steps for k in range(steps)]
    return max(thresholds, key=lambda t: summarize(match_detections(gt, predictions, iou_threshold, t))["f1"])


def bootstrap_interval(matched, metric, n=1000, seed=0, level=0.95):
    """Intervalo percentil de `metric` remuestreando imágenes con reposición."""
    rng = random.Random(seed)
    ids = list(matched)
    values = sorted(v for v in (summarize(matched, rng.choices(ids, k=len(ids)))[metric] for _ in range(n))
                    if v is not None)
    lower = values[int((1 - level) / 2 * len(values))]
    upper = values[min(int((1 + level) / 2 * len(values)), len(values) - 1)]
    return lower, upper


def _recall_by_size(matched, edges, labels):
    boxes = [box for image in matched.values() for box in image["cajas"]]
    result = {}
    for k, label in enumerate(labels):
        in_bin = [hit for side, hit in boxes if sum(side >= edge for edge in edges) == k]
        result[label] = sum(in_bin) / len(in_bin) if in_bin else None
    return result


def prediction_categories(matched, iou_threshold=0.5, background_iou=0.1):
    """Categoría de cada predicción (por su índice) según un emparejamiento de `match_detections`.

    acierto: emparejada a `iou_threshold`; duplicado: IoU ≥ `iou_threshold` con una caja que ya tomó una
    predicción de mayor confianza; localización: mejor IoU entre `background_iou` y `iou_threshold`;
    alucinación: mejor IoU menor a `background_iou` con todas las cajas reales.
    """
    categories = {}
    for image in matched.values():
        for d in image["detalle"]:
            categories[d["indice"]] = ("aciertos" if d["emparejada"] else
                                       "duplicados" if d["iou_max"] >= iou_threshold else
                                       "localizacion" if d["iou_max"] >= background_iou else "alucinaciones")
    return categories


def box_states(strict, loose):
    """Estado de cada caja real (por imagen, en el orden de `gt`), con emparejamientos estricto y laxo.

    detectados: emparejada a IoU estricto (0,5); caja_mala: sólo al laxo (0,1); no_detectados: a ninguno.
    """
    return {image_id: ["detectados" if hit else "caja_mala" if loose_hit else "no_detectados"
                       for (_, hit), (_, loose_hit) in zip(image["cajas"], loose[image_id]["cajas"])]
            for image_id, image in strict.items()}


def error_breakdown(gt, predictions, score_threshold, ious=(0.1, 0.3, 0.5), iou_threshold=0.5,
                    background_iou=0.1, edges=PROTOCOL_EDGES, labels=PROTOCOL_LABELS):
    """Descompone los errores con un umbral de confianza fijo, como TIDE (Bolya et al., ECCV 2020).

    Cada predicción sobre el umbral cae en una sola categoría (`prediction_categories`) y cada caja real,
    por rango de tamaño, en un estado (`box_states`). Además, el recall con emparejamiento uno a uno a cada
    IoU de `ious`: total, por tamaño y con intervalo del 95 %. `alucinaciones_iou0` cuenta las alucinaciones
    que no tocan ninguna caja real.
    """
    runs = {iou: match_detections(gt, predictions, iou, score_threshold)
            for iou in sorted({*ious, iou_threshold, background_iou})}
    strict, loose = runs[iou_threshold], runs[background_iou]
    categories = prediction_categories(strict, iou_threshold, background_iou)
    kinds = Counter(aciertos=0, duplicados=0, localizacion=0, alucinaciones=0)
    kinds.update(categories.values())
    kinds["alucinaciones_iou0"] = sum(categories[d["indice"]] == "alucinaciones" and d["iou_max"] == 0
                                      for image in strict.values() for d in image["detalle"])
    states = {label: Counter(detectados=0, caja_mala=0, no_detectados=0) for label in labels}
    for image_id, image_states in box_states(strict, loose).items():
        for (side, _), state in zip(strict[image_id]["cajas"], image_states):
            states[labels[sum(side >= edge for edge in edges)]][state] += 1
    recall = {iou: {"recall": summarize(runs[iou])["recall"], "ic95": bootstrap_interval(runs[iou], "recall"),
                    "por_tamano": _recall_by_size(runs[iou], edges, labels)} for iou in ious}
    return {"predicciones": dict(kinds), "cajas": {label: dict(c) for label, c in states.items()}, "recall": recall}


def error_deltas(gt, predictions, iou_threshold=0.5, background_iou=0.1, max_dets=100):
    """Cuánto subiría mAP@`iou_threshold` si se corrigiera cada tipo de error (oráculos de TIDE).

    Como el mAP, usa todas las predicciones (sin umbral de confianza), limitadas a las `max_dets` de mayor
    confianza por imagen como hace COCO. Cada corrección se aplica por separado sobre el original:
    - localización: la caja pasa a ser la de su defecto más cercano si nadie lo detectó; si ya estaba
      detectado (o lo corrigió otra predicción de mayor confianza), se elimina porque sería un duplicado;
    - duplicados y alucinaciones: se eliminan;
    - no detectados: se quitan de las cajas reales, porque no hay ninguna predicción que corregir.
    Las mejoras no suman lo que le falta al mAP para llegar a 1: los errores se superponen.
    """
    by_image = defaultdict(list)
    for p in predictions:
        by_image[p["image_id"]].append(p)
    top = [p for preds in by_image.values() for p in sorted(preds, key=lambda p: -p["score"])[:max_dets]]
    truths = defaultdict(list)
    for a in gt["annotations"]:
        truths[a["image_id"]].append(a)
    strict = match_detections(gt, top, iou_threshold)
    loose = match_detections(gt, top, background_iou)
    categories = prediction_categories(strict, iou_threshold, background_iou)
    drop = {"duplicados": set(), "alucinaciones": set(), "localizacion": set()}
    moved = {}
    for image_id, image in strict.items():
        taken = {k for k, (_, hit) in enumerate(image["cajas"]) if hit}
        for d in image["detalle"]:  # de mayor a menor confianza
            kind = categories[d["indice"]]
            if kind in ("duplicados", "alucinaciones"):
                drop[kind].add(d["indice"])
            elif kind == "localizacion" and d["caja_cercana"] in taken:
                drop["localizacion"].add(d["indice"])
            elif kind == "localizacion":
                taken.add(d["caja_cercana"])
                moved[d["indice"]] = truths[image_id][d["caja_cercana"]]["bbox"]
    missed = {id(a) for image_id, image_states in box_states(strict, loose).items()
              for a, state in zip(truths[image_id], image_states) if state == "no_detectados"}
    base = coco_ap(gt, top, max_dets)[f"mAP@{iou_threshold:g}"]
    variants = {
        "localizacion": ([dict(p, bbox=moved.get(k, p["bbox"])) for k, p in enumerate(top)
                          if k not in drop["localizacion"]], gt),
        "duplicados": ([p for k, p in enumerate(top) if k not in drop["duplicados"]], gt),
        "alucinaciones": ([p for k, p in enumerate(top) if k not in drop["alucinaciones"]], gt),
        "no_detectados": (top, dict(gt, annotations=[a for a in gt["annotations"] if id(a) not in missed])),
    }
    result = {f"mAP@{iou_threshold:g}": base}
    for kind, (preds, truth) in variants.items():
        fixed = coco_ap(truth, preds, max_dets)[f"mAP@{iou_threshold:g}"]
        # Sin cajas reales (p. ej. si no se detectó ninguna) el mAP no está definido.
        result[f"delta_{kind}"] = None if fixed is None or base is None else fixed - base
    return result


# --------------------------------------------------------------------------------------------------
# Distancia entre centros: alternativa al IoU como criterio de acierto
# --------------------------------------------------------------------------------------------------

# Los 101 puntos de recall (0, 0,01, ..., 1) en los que pycocotools promedia la precisión.
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def center_distance(pred_box, true_box):
    """Distancia entre los centros de dos cajas [x, y, ancho, alto], medida en lados de la caja real.

    El lado de la caja real es l = sqrt(ancho * alto). Un 0,5 quiere decir que el centro predicho está a medio
    lado del centro del defecto, sin importar cuánto mida la caja predicha.
    """
    dx = (pred_box[0] + pred_box[2] / 2) - (true_box[0] + true_box[2] / 2)
    dy = (pred_box[1] + pred_box[3] / 2) - (true_box[1] + true_box[3] / 2)
    return math.hypot(dx, dy) / math.sqrt(true_box[2] * true_box[3])


# Criterio secundario "centro + tamaño" (fijado antes de mirar test): además de la distancia entre centros, el
# lado equivalente de la predicción tiene que estar entre la mitad y el doble del lado del defecto.
SIZE_RATIO_RANGE = (0.5, 2.0)


def size_ratio(pred_box, true_box):
    """Lado equivalente de la predicción dividido por el del defecto real (sqrt(ancho·alto) de cada caja).

    Una predicción degenerada (ancho o alto ≤ 0; YOLO26n da unas pocas, con confianza muy baja) tiene lado 0, así
    que nunca cumple el criterio "centro + tamaño" (si su área es negativa, además se ignora; `match_by_criterion`).
    """
    return math.sqrt(max(pred_box[2], 0) * max(pred_box[3], 0)) / math.sqrt(true_box[2] * true_box[3])


def match_by_criterion(gt, predictions, criterion="centro", threshold=0.5, score_threshold=0.0, max_dets=100):
    """Empareja como COCO, con IoU o con distancia entre centros, y guarda la confianza de cada predicción.

    En cada foto se toman las `max_dets` predicciones de mayor confianza (como COCO; None = todas) y se
    recorren de mayor a menor confianza. Cada una se queda con el defecto real todavía libre que mejor cumpla
    el criterio, y cada defecto se usa una sola vez:
    - "iou": IoU ≥ `threshold`; entre los que cumplen, el de mayor IoU (el emparejamiento de pycocotools);
    - "centro": `center_distance` ≤ `threshold` (el k); entre los que cumplen, el de centro más cercano;
    - "centro_tamano": como "centro", y además `size_ratio` dentro de `SIZE_RATIO_RANGE` (extremos incluidos).
    Como en pycocotools, una predicción que no acierta y tiene área ancho·alto negativa (caja degenerada) queda
    fuera del rango de áreas y se ignora: no cuenta como falso positivo.
    Devuelve por foto, en ese orden, la confianza, el índice en `predictions`, si fue acierto y si se ignora cada
    predicción, la cantidad de defectos reales y si cada uno (en el orden de `gt`) quedó encontrado.
    """
    if criterion not in ("iou", "centro", "centro_tamano"):
        raise ValueError(f"criterio desconocido: {criterion}")
    low, high = SIZE_RATIO_RANGE
    truths, preds = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        truths[a["image_id"]].append(a["bbox"])
    for index, p in enumerate(predictions):
        if p["score"] >= score_threshold:
            preds[p["image_id"]].append((index, p))
    matched = {}
    for image in gt["images"]:
        image_id = image["id"]
        boxes = truths[image_id]
        found = [False] * len(boxes)
        ranked = sorted(preds[image_id], key=lambda item: -item[1]["score"])[:max_dets]  # estable, como COCO
        hits = []
        for _, p in ranked:
            # Similitud: mayor es mejor. Para el centro se usa la distancia con signo menos; con "centro_tamano",
            # un defecto de tamaño fuera de rango queda en -inf para que nunca cumpla.
            if criterion == "iou":
                similarity = [box_iou(xywh_to_xyxy(p["bbox"]), xywh_to_xyxy(b)) for b in boxes]
                limit = threshold
            else:
                similarity = [-center_distance(p["bbox"], b)
                              if criterion == "centro" or low <= size_ratio(p["bbox"], b) <= high else -math.inf
                              for b in boxes]
                limit = -threshold
            free = [j for j in range(len(boxes)) if not found[j] and similarity[j] >= limit]
            best = max(free, key=similarity.__getitem__, default=None)
            if best is not None:
                found[best] = True
            hits.append(best is not None)
        ignored = [not hit and p["bbox"][2] * p["bbox"][3] < 0 for hit, (_, p) in zip(hits, ranked)]
        matched[image_id] = {"puntajes": [p["score"] for _, p in ranked], "indices": [i for i, _ in ranked],
                             "aciertos": hits, "ignoradas": ignored, "defectos": len(boxes), "encontrados": found}
    return matched


def average_precision(matched, image_ids=None):
    """AP con la interpolación de 101 puntos de recall de pycocotools (`COCOeval.accumulate`).

    `matched` sale de `match_by_criterion`. Las predicciones de todas las fotos se ordenan por confianza, la
    precisión se reemplaza por la mejor precisión a igual o mayor recall y se promedia en los 101 puntos
    (0 donde el recall no llega). `image_ids` admite fotos repetidas, para un bootstrap por foto. Devuelve None
    si no hay defectos reales, como pycocotools.
    """
    image_ids = sorted(matched) if image_ids is None else image_ids  # pycocotools recorre los ids ordenados
    n_true = sum(matched[i]["defectos"] for i in image_ids)
    if not n_true:
        return None
    kept = [(s, h) for i in image_ids
            for s, h, ignored in zip(matched[i]["puntajes"], matched[i]["aciertos"], matched[i]["ignoradas"])
            if not ignored]
    scores = np.array([s for s, _ in kept], dtype=float)
    hits = np.array([h for _, h in kept], dtype=bool)
    if not len(scores):
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = np.cumsum(hits[order], dtype=float)
    fp = np.cumsum(~hits[order], dtype=float)
    recall = tp / n_true
    precision = np.maximum.accumulate((tp / (tp + fp + np.spacing(1)))[::-1])[::-1]
    positions = np.searchsorted(recall, RECALL_POINTS, side="left")
    reached = positions < len(precision)
    return float(np.where(reached, precision[np.minimum(positions, len(precision) - 1)], 0.0).mean())


def center_distance_ap(gt, predictions, k=0.5, max_dets=100, check_size=False):
    """AP por distancia entre centros: una predicción acierta si su centro está a ≤ k·l del de un defecto libre.

    Mismo emparejamiento voraz, mismo tope de predicciones por foto y misma interpolación que el mAP@0.5 de
    `coco_ap`; sólo cambia el criterio de acierto. El mAP@0.5 con este mismo código es
    `average_precision(match_by_criterion(gt, predictions, "iou", 0.5))`. Con `check_size`, el criterio
    secundario "centro + tamaño" (`SIZE_RATIO_RANGE`).
    """
    criterion = "centro_tamano" if check_size else "centro"
    return average_precision(match_by_criterion(gt, predictions, criterion, k, max_dets=max_dets))


def paired_bootstrap_ap(matched_a, matched_b, n=1000, seed=0):
    """Diferencia AP(b) − AP(a) con intervalo del 95 %, remuestreando fotos (las mismas para las dos variantes).

    Replica el procedimiento de `verificador.paired_bootstrap_map` (mismo generador, mismas fotos sorteadas,
    remuestreos sin defectos descartados, intervalo percentil), pero sobre emparejamientos de
    `match_by_criterion` (de las dos variantes, con el mismo `gt` y el mismo criterio), así sirve para el AP por
    distancia entre centros. Una foto repetida cuenta dos veces, como en un test más grande.
    """
    rng = random.Random(seed)
    ids = list(matched_a)  # el orden de gt["images"], como paired_bootstrap_map
    point = average_precision(matched_b) - average_precision(matched_a)
    diffs = []
    for _ in range(n):
        sample = rng.choices(ids, k=len(ids))
        if not sum(matched_a[i]["defectos"] for i in sample):
            continue
        diffs.append(average_precision(matched_b, sample) - average_precision(matched_a, sample))
    diffs.sort()
    return {"diferencia": point,
            "ic95": (diffs[int(0.025 * len(diffs))], diffs[min(int(0.975 * len(diffs)), len(diffs) - 1)]),
            "remuestreos": len(diffs), "fraccion_mayor_a_0": sum(d > 0 for d in diffs) / len(diffs)}

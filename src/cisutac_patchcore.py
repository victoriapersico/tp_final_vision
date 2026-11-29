"""E5 · PatchCore contra YOLO en CISUTAC, con las mismas fotos de test y los mismos tiles.

Lo usa `notebooks/06_patchcore_cisutac.ipynb`. No modifica `anomaly_baseline.py` ni `cisutac_baseline.py`:
PatchCore es `ab.PatchCore` tal cual, y YOLO no se vuelve a correr. Se leen las predicciones que guardó el
bloque A en reports/cisutac/predicciones_bloque_a/.

- **Tela y fondo.** Las fotos tienen el fondo difuminado: sin textura y con colores parecidos a los de la
  prenda. Un píxel es tela si su desvío local de gris en una ventana de 9×9 (la estadística del B0) supera
  3 niveles. Un tile con menos de 25 % de tela se descarta, en el banco y en la evaluación de los dos modelos.
- **Tiles sanos.** Ninguna caja a menos de 64 px del tile. «Sin anotación» no es «sano»: el margen deja
  afuera los bordes de los defectos y las manchas vecinas.
- **Banco.** 1.000 tiles sanos de fotos de train, repartidos entre fotos (semilla 2026). Los recortes se
  escriben en PNG (sin pérdida) en data/derived/cisutac_<dataset>_patchcore/, para usar `PatchCore.fit`.
- **Escala.** ×1: tile de 256 a resolución nativa. ×0,5: tile de 512 reducido a 256. Ambos entran a 256.
- **Mapa por foto.** PatchCore sobre los tiles con tela. Los mapas se cosen promediando los solapamientos,
  a la mitad de la resolución original (`MAP_STEP`).
- **Por tile.** Grilla fija de 256 px con 20 % de solapamiento, igual para las dos escalas y los dos
  modelos. Un tile tiene defecto si contiene al menos la mitad de una caja; es sano si no hay ninguna caja
  a menos de 64 px; el resto (dudoso) no se evalúa. El puntaje de PatchCore es el máximo del mapa en el
  tile. El de YOLO es la confianza máxima de sus cajas con centro en el tile, o 0 si no hay ninguna.
- **Por defecto.** El mapa ≥ τ se separa en componentes conexas. Cada una es una caja, con el máximo del
  mapa como puntaje. Se evalúa con detection_eval en coordenadas de la original, igual que el E1.
- **Espacio latente.** Figura ilustrativa, sólo de valid y con la variante congelada: las características
  de PatchCore de cuatro grupos de parches, proyectadas a 2D, y su distancia real al banco. No elige nada.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

import anomaly_baseline as ab
import cisutac_baseline as cb
import detection_eval as de

ROOT = cb.ROOT
RESULTS = ROOT / "results" / "cisutac" / "patchcore"
REPORTS = ROOT / "reports" / "cisutac" / "patchcore_vs_yolo"
YOLO_DIR = ROOT / "reports" / "cisutac" / "predicciones_bloque_a"

SEED = 2026
EVAL_TILE, OVERLAP = 256, 0.2       # grilla común de evaluación
MARGIN = 64                         # px alrededor del tile sin ninguna caja para llamarlo sano
MIN_FABRIC = 0.25                   # fracción mínima de tela de un tile
STD_WINDOW, STD_THRESHOLD = 9, 3.0  # tela: desvío local de gris (0–255) mayor a 3 en 9×9
INPUT_SIZE = 256                    # entrada de PatchCore
VARIANTS = {"x1": 256, "x0.5": 512}  # lado del tile en la original; los dos se llevan a INPUT_SIZE
MAP_STEP = 2                        # el mapa cosido se guarda a 1/MAP_STEP de la resolución original
TAU_PERCENTILES = (90, 95, 98, 99, 99.5, 99.9)
BACKBONE, CORESET = "resnet18", 0.01


# --------------------------------------------------------------------------------------------------
# Fotos, tela y tiles
# --------------------------------------------------------------------------------------------------

def ground_truth(dataset, split, limit=None):
    """Cajas reales COCO del split v1; con `limit`, sólo las primeras fotos (modo prueba)."""
    gt = cb.load_ground_truth(dataset, split)
    if limit:
        gt["images"] = gt["images"][:limit]
        kept = {im["id"] for im in gt["images"]}
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in kept]
    return gt


def boxes_by_image(gt):
    boxes = {im["id"]: [] for im in gt["images"]}
    for a in gt["annotations"]:
        boxes[a["image_id"]].append(de.xywh_to_xyxy(a["bbox"]))
    return boxes


def open_photo(dataset, image):
    from PIL import Image

    with Image.open(cb.original_dir(dataset) / image["file_name"]) as im:
        return im.convert("RGB")


def fabric_mask(photo):
    """Tela (True) contra fondo difuminado, con el desvío local de gris del B0."""
    _, std = ab.LocalStatistics(window=STD_WINDOW)._features(np.asarray(photo)[None])
    return std[0] > STD_THRESHOLD / 255


def tile_state(boxes, x0, y0, tile):
    """defecto: contiene al menos la mitad de una caja; sano: ninguna caja a menos de MARGIN; si no, dudoso."""
    if cb.boxes_in_tile(boxes, x0, y0, tile, 0.5)[0]:
        return "defecto"
    near = cb.boxes_in_tile(boxes, x0 - MARGIN, y0 - MARGIN, tile + 2 * MARGIN, 0.0)[0]
    return "dudoso" if near else "sano"


def index_tiles(dataset, split, gt, tag=""):
    """Una fila por tile de cada grilla (EVAL_TILE y las de VARIANTS), con su fracción de tela y su estado.

    Abre cada foto una vez. Se guarda en results/cisutac/patchcore/<dataset>/tiles/ y se reutiliza.
    """
    import pandas as pd

    path = RESULTS / dataset / "tiles" / f"{split}{tag}.csv"
    if path.exists():
        df = pd.read_csv(path)
        if set(df.image_id) == {im["id"] for im in gt["images"]}:
            return df
    boxes = boxes_by_image(gt)
    rows = []
    for image in gt["images"]:
        fabric = fabric_mask(open_photo(dataset, image))
        for tile in sorted({EVAL_TILE, *VARIANTS.values()}):
            for x0, y0 in cb.tile_grid(image["width"], image["height"], tile, OVERLAP):
                rows.append({"image_id": image["id"], "tile": tile, "x0": x0, "y0": y0,
                             "tela": round(float(fabric[y0:y0 + tile, x0:x0 + tile].mean()), 4),
                             "estado": tile_state(boxes[image["id"]], x0, y0, tile)})
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def tile_summary(tiles, tile=EVAL_TILE):
    """Cantidad de tiles por estado, con y sin suficiente tela."""
    import pandas as pd

    t = tiles[tiles.tile == tile]
    fabric = np.where(t.tela >= MIN_FABRIC, "con tela", "casi todo fondo")
    return pd.crosstab(fabric, t.estado, rownames=["tela"], colnames=["estado"], margins=True, margins_name="total")


# --------------------------------------------------------------------------------------------------
# Banco de PatchCore (sólo train)
# --------------------------------------------------------------------------------------------------

def sample_bank(tiles, tile, n, seed=SEED):
    """`n` tiles sanos con tela, repartidos entre fotos: uno de cada foto, después otro de cada una, y así."""
    rng = random.Random(seed)
    candidates = tiles[(tiles.tile == tile) & (tiles.estado == "sano") & (tiles.tela >= MIN_FABRIC)]
    ranked = []
    for _, group in candidates.groupby("image_id", sort=True):
        rows = [tuple(int(v) for v in row) for row in group[["image_id", "x0", "y0"]].itertuples(index=False)]
        rng.shuffle(rows)
        ranked += [(k, rng.random(), row) for k, row in enumerate(rows)]
    ranked.sort()
    return [row for _, _, row in ranked[:n]]


def crop(photo, x0, y0, tile):
    """Recorte de `tile` px de la original llevado a la entrada de PatchCore. Es el mismo en el banco y al inferir."""
    from PIL import Image

    region = photo.crop((x0, y0, x0 + tile, y0 + tile))
    return region if tile == INPUT_SIZE else region.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)


def bank_items(dataset, gt, rows, tile):
    """Escribe (una sola vez) los recortes del banco en data/derived/ y los devuelve como items de `ab`."""
    folder = cb.DATA / "derived" / f"cisutac_{dataset}_patchcore" / f"t{tile}_entrada{INPUT_SIZE}"
    folder.mkdir(parents=True, exist_ok=True)
    images = {im["id"]: im for im in gt["images"]}
    items, pending = [], {}
    for image_id, x0, y0 in rows:
        path = folder / f"{images[image_id]['captura']}__x{x0}_y{y0}.png"
        items.append({"name": path.name, "path": path, "image_id": image_id})
        if not path.exists():
            pending.setdefault(image_id, []).append((x0, y0, path))
    for image_id, crops in pending.items():  # cada foto se abre una sola vez
        photo = open_photo(dataset, images[image_id])
        for x0, y0, path in crops:
            crop(photo, x0, y0, tile).save(path)
    return items


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(dataset, variant, gt_train, tiles_train, n=1000, tag=""):
    """Ajusta (o lee) PatchCore con `n` tiles sanos de train. Devuelve el modelo y la info del banco."""
    tile = VARIANTS[variant]
    out = RESULTS / dataset / f"{variant}{tag}"
    items = bank_items(dataset, gt_train, sample_bank(tiles_train, tile, n), tile)
    signature = {"variante": variant, "tile": tile, "entrada": INPUT_SIZE, "backbone": BACKBONE,
                 "coreset": CORESET, "semilla": SEED, "tiles": [i["name"] for i in items]}
    pc = ab.PatchCore(backbone=BACKBONE, coreset=CORESET, size=INPUT_SIZE, seed=SEED)
    bank, meta = out / "banco.npz", out / "banco.json"
    if bank.exists() and meta.exists() and json.loads(meta.read_text())["firma"] == signature:
        with np.load(bank) as saved:
            pc.state = {k: saved[k] for k in saved.files}
        info = json.loads(meta.read_text())
    else:
        out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        pc.fit(items)
        np.savez(bank, **pc.state)
        info = {"firma": signature, "segundos_ajuste": round(time.perf_counter() - start, 1),
                "tamano_memoria": int(pc.state["memory"].shape[0]), "banco_completo": int(pc.state["bank_size"])}
        meta.write_text(json.dumps(info, ensure_ascii=False, indent=2))
    info["sha256_banco"] = sha256(bank)
    info["fotos_en_el_banco"] = len({i["image_id"] for i in items})
    return pc, items, info


# --------------------------------------------------------------------------------------------------
# Mapas por foto
# --------------------------------------------------------------------------------------------------

def processing_tiles(tiles_photo, variant):
    """Tiles de la grilla de la variante que tocan algún tile de evaluación con tela."""
    tile = VARIANTS[variant]
    evaluated = tiles_photo[(tiles_photo.tile == EVAL_TILE) & (tiles_photo.tela >= MIN_FABRIC)]
    ex, ey = evaluated.x0.to_numpy(), evaluated.y0.to_numpy()
    grid = tiles_photo[tiles_photo.tile == tile]
    return [(int(x0), int(y0)) for x0, y0 in zip(grid.x0, grid.y0)
            if ((ex < x0 + tile) & (ex + EVAL_TILE > x0) & (ey < y0 + tile) & (ey + EVAL_TILE > y0)).any()]


def photo_map(pc, photo, tiles, tile, batch_size=32):
    """Mapa de anomalía de la foto a 1/MAP_STEP: promedio de los mapas de los tiles donde se solapan, 0 fuera."""
    import cv2

    width, height = photo.size
    shape = (-(-height // MAP_STEP), -(-width // MAP_STEP))
    total, count = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    side = tile // MAP_STEP
    for start in range(0, len(tiles), batch_size):
        chunk = tiles[start:start + batch_size]
        maps = pc.predict_batch(np.stack([np.asarray(crop(photo, x0, y0, tile)) for x0, y0 in chunk]))
        for (x0, y0), m in zip(chunk, maps):
            if m.shape[0] != side:
                m = cv2.resize(m, (side, side), interpolation=cv2.INTER_AREA)
            ys, xs = y0 // MAP_STEP, x0 // MAP_STEP
            total[ys:ys + side, xs:xs + side] += m
            count[ys:ys + side, xs:xs + side] += 1
    return np.where(count > 0, total / np.maximum(count, 1), 0).astype(np.float32)


def compute_maps(pc, dataset, gt, tiles, variant, folder):
    """Guarda un .npy por foto en `folder` (si ya existe, no lo recalcula) y devuelve el costo medido."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    timing_path = folder / "tiempos.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for image in gt["images"]:
        path = folder / f"{image['id']}.npy"
        if path.exists():
            continue
        start = time.perf_counter()
        photo = open_photo(dataset, image)
        todo = processing_tiles(tiles[tiles.image_id == image["id"]], variant)
        np.save(path, photo_map(pc, photo, todo, VARIANTS[variant]))
        timing[str(image["id"])] = {"segundos": round(time.perf_counter() - start, 2), "tiles": len(todo)}
        timing_path.write_text(json.dumps(timing))
    done = [timing[str(im["id"])] for im in gt["images"] if str(im["id"]) in timing]
    return {"segundos_por_foto": float(np.mean([t["segundos"] for t in done])) if done else None,
            "tiles_por_foto": float(np.mean([t["tiles"] for t in done])) if done else None}


def load_map(folder, image_id):
    return np.load(Path(folder) / f"{image_id}.npy")


# --------------------------------------------------------------------------------------------------
# Comparación 1: por tile
# --------------------------------------------------------------------------------------------------

def yolo_predictions(dataset, evaluation, split):
    """predicciones.json y metricas.json de una evaluación del bloque A. `evaluation` lleva {split}, por
    ejemplo "spots_A3_tiles640_neg0__{split}_tiles640_o20"."""
    folder = YOLO_DIR / dataset / evaluation.format(split=split)
    return (json.loads((folder / "predicciones.json").read_text()),
            json.loads((folder / "metricas.json").read_text()))


def eval_tiles(tiles):
    """Tiles de la grilla común que se evalúan: con tela y con estado defecto o sano."""
    ev = tiles[(tiles.tile == EVAL_TILE) & (tiles.tela >= MIN_FABRIC) & tiles.estado.isin(["defecto", "sano"])]
    ev = ev.reset_index(drop=True)
    return ev.assign(defecto=(ev.estado == "defecto").astype(int))


def tile_scores(tiles, maps, yolo):
    """Puntaje de cada tile evaluado. `maps`: {nombre: carpeta de mapas}; `yolo`: {nombre: predicciones}."""
    ev = eval_tiles(tiles)
    columns = {name: np.zeros(len(ev)) for name in [*maps, *yolo]}
    by_image = {name: {} for name in yolo}
    for name, predictions in yolo.items():
        for p in predictions:
            x, y, w, h = p["bbox"]
            by_image[name].setdefault(p["image_id"], []).append((x + w / 2, y + h / 2, p["score"]))
    for image_id, idx in ev.groupby("image_id").indices.items():
        x0, y0 = ev.x0.to_numpy()[idx], ev.y0.to_numpy()[idx]
        for name, folder in maps.items():
            m, s = load_map(folder, image_id), MAP_STEP
            columns[name][idx] = [m[y // s:(y + EVAL_TILE) // s, x // s:(x + EVAL_TILE) // s].max()
                                  for x, y in zip(x0, y0)]
        for name in yolo:
            p = np.array(by_image[name].get(image_id, [(-1.0, -1.0, 0.0)]))
            inside = ((p[None, :, 0] >= x0[:, None]) & (p[None, :, 0] < x0[:, None] + EVAL_TILE) &
                      (p[None, :, 1] >= y0[:, None]) & (p[None, :, 1] < y0[:, None] + EVAL_TILE))
            columns[name][idx] = np.where(inside, p[None, :, 2], 0.0).max(1)
    return ev.assign(**columns)


def _groups(scores):
    members = scores.groupby("image_id").indices
    return list(members.values())


def within_photo(scores, column, n=1000):
    """AUROC dentro de cada foto (las que tienen tiles de las dos clases), promediado, con IC por bootstrap."""
    values = [ab.patch_auroc(g.defecto, g[column]) for _, g in scores.groupby("image_id")
              if 0 < g.defecto.sum() < len(g)]
    rng = np.random.default_rng(SEED)
    means = [np.mean(rng.choice(values, len(values))) for _ in range(n)]
    return float(np.mean(values)), (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))), len(values)


def paired_difference(scores, a, b, n=1000):
    """AUROC(a) − AUROC(b) sobre los mismos tiles, con IC remuestreando fotos (las mismas para los dos)."""
    labels, sa, sb = scores.defecto.to_numpy(), scores[a].to_numpy(), scores[b].to_numpy()
    groups = _groups(scores)
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(n):
        index = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
        if 0 < labels[index].sum() < len(index):
            values.append(ab.patch_auroc(labels[index], sa[index]) - ab.patch_auroc(labels[index], sb[index]))
    return (ab.patch_auroc(labels, sa) - ab.patch_auroc(labels, sb),
            (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))))


def auroc_results(scores, columns, reference):
    """Por modelo: AUROC por tile (IC por fotos), AUROC dentro de cada foto y diferencia pareada con `reference`."""
    labels, groups = scores.defecto.to_numpy(), scores.image_id.to_numpy()
    results = {}
    for column in columns:
        within, within_ci, photos = within_photo(scores, column)
        results[column] = {
            "AUROC_tile": ab.patch_auroc(labels, scores[column]),
            "ic95_AUROC_tile": ab.grouped_bootstrap_auroc(labels, scores[column].to_numpy(), groups, seed=SEED),
            "AUROC_dentro_de_foto": within, "ic95_dentro_de_foto": within_ci, "fotos_con_ambas_clases": photos}
        if column != reference:
            diff, ci = paired_difference(scores, reference, column)
            results[column][f"diferencia_{reference}_menos_este"] = diff
            results[column]["ic95_diferencia"] = ci
    return results


def auroc_table(results, reference):
    import pandas as pd

    def fmt(v, ci, sign=False):
        return f"{v:+.3f} ({ci[0]:+.3f} a {ci[1]:+.3f})" if sign else f"{v:.3f} ({ci[0]:.3f}–{ci[1]:.3f})"

    rows = {}
    for name, r in results.items():
        diff = r.get(f"diferencia_{reference}_menos_este")
        rows[name] = {"AUROC por tile (IC 95 %)": fmt(r["AUROC_tile"], r["ic95_AUROC_tile"]),
                      "AUROC dentro de cada foto (IC 95 %)": fmt(r["AUROC_dentro_de_foto"], r["ic95_dentro_de_foto"]),
                      "fotos": r["fotos_con_ambas_clases"],
                      f"{reference} − este (IC 95 %)": "—" if diff is None else fmt(diff, r["ic95_diferencia"], True)}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------------------
# Comparación 2: por defecto
# --------------------------------------------------------------------------------------------------

def map_boxes(m, tau):
    """Componentes conexas de mapa ≥ τ como cajas xywh en px de la original, con el máximo como puntaje."""
    from scipy import ndimage

    labels, count = ndimage.label(m >= tau)
    if not count:
        return []
    peaks = ndimage.maximum(m, labels, np.arange(1, count + 1))
    s = MAP_STEP
    return [([sl[1].start * s, sl[0].start * s, (sl[1].stop - sl[1].start) * s, (sl[0].stop - sl[0].start) * s],
             float(peak)) for sl, peak in zip(ndimage.find_objects(labels), peaks)]


def patchcore_predictions(gt, folder, tau, scale=None):
    """Cajas de PatchCore en formato de resultados COCO. Con `scale` (fijado en valid), el puntaje se lleva a
    (máximo − τ) / (scale − τ), que vale entre 0 y 1 en valid; sin `scale` queda el máximo del mapa."""
    predictions = []
    for image in gt["images"]:
        for box, peak in map_boxes(load_map(folder, image["id"]), tau):
            score = peak if scale is None else (peak - tau) / (scale - tau)
            predictions.append({"image_id": image["id"], "bbox": box, "score": round(score, 6)})
    return predictions


def map_values(gt, folder, step=7):
    """Valores del mapa en la zona procesada (submuestreados), para fijar los candidatos de τ."""
    return np.concatenate([m[m > 0][::step] for m in (load_map(folder, im["id"]) for im in gt["images"])])


def choose_tau(gt, folder):
    """τ entre percentiles del mapa en valid: el de mayor mAP@0.5; si empatan a 3 decimales, el más alto."""
    values = map_values(gt, folder)
    candidates = [float(np.percentile(values, q)) for q in TAU_PERCENTILES]
    table = []
    for q, tau in zip(TAU_PERCENTILES, candidates):
        predictions = patchcore_predictions(gt, folder, tau)
        table.append({"percentil": q, "tau": tau, "cajas": len(predictions),
                      "mAP@0.5": de.coco_ap(gt, predictions)["mAP@0.5"]})
    best = max(table, key=lambda r: (round(r["mAP@0.5"], 3), r["tau"]))
    return best["tau"], float(values.max()), table


def fabric_filter(predictions, tiles):
    """Sólo las cajas cuyo centro cae en algún tile de evaluación con tela (control para YOLO)."""
    kept_tiles = tiles[(tiles.tile == EVAL_TILE) & (tiles.tela >= MIN_FABRIC)]
    corners = {k: (g.x0.to_numpy(), g.y0.to_numpy()) for k, g in kept_tiles.groupby("image_id")}
    kept = []
    for p in predictions:
        x0, y0 = corners.get(p["image_id"], (np.array([]), np.array([])))
        cx, cy = p["bbox"][0] + p["bbox"][2] / 2, p["bbox"][1] + p["bbox"][3] / 2
        if ((x0 <= cx) & (cx < x0 + EVAL_TILE) & (y0 <= cy) & (cy < y0 + EVAL_TILE)).any():
            kept.append(p)
    return kept


def detection_metrics(gt, predictions, threshold):
    """Métricas del E1 (detection_eval) más el recall por tamaño a IoU 0,1, 0,3 y 0,5."""
    matched = de.match_detections(gt, predictions, score_threshold=threshold)
    breakdown = de.error_breakdown(gt, predictions, threshold)
    return {"predicciones": len(predictions), **de.coco_ap(gt, predictions), "umbral": threshold,
            **de.summarize(matched), "ic95_recall": de.bootstrap_interval(matched, "recall"),
            "recall_por_iou": {str(iou): r for iou, r in breakdown["recall"].items()}}


def detection_tables(metrics):
    """(tabla principal, tabla de recall por tamaño a cada IoU) para {modelo: detection_metrics}."""
    import pandas as pd

    main = pd.DataFrame({name: {"mAP@0.5": m["mAP@0.5"], "AP_small": m["AP_small"], "umbral": m["umbral"],
                                "precision": m["precision"], "recall (IC 95 %)":
                                    f"{m['recall']:.3f} ({m['ic95_recall'][0]:.3f}–{m['ic95_recall'][1]:.3f})",
                                "f1": m["f1"], "predicciones": m["predicciones"]}
                         for name, m in metrics.items()}).T
    rows = {}
    for name, m in metrics.items():
        for iou, r in m["recall_por_iou"].items():
            rows[(name, f"IoU {iou}")] = {"recall total": r["recall"], **r["por_tamano"]}
    return main, pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------------------
# Controles: ¿un AUROC bajo es un bug o un resultado?
# --------------------------------------------------------------------------------------------------

def auroc_by_fabric(scores, columns, edges=(MIN_FABRIC, 0.6, 0.9, 1.0001)):
    """AUROC por tile separando los tiles según su fracción de tela (¿pesan los bordes de la prenda?)."""
    import pandas as pd

    rows = {}
    bins = pd.cut(scores.tela, list(edges), right=False)
    for interval, g in scores.groupby(bins, observed=True):
        if 0 < g.defecto.sum() < len(g):
            label = f"tela {interval.left:.2f}–{min(interval.right, 1):.2f}"
            rows[label] = {"tiles con defecto": int(g.defecto.sum()), "tiles sanos": int((g.defecto == 0).sum()),
                           **{c: ab.patch_auroc(g.defecto, g[c]) for c in columns}}
    return pd.DataFrame(rows).T


def central_max(maps, tile):
    """Máximo de cada mapa de PatchCore en la zona que corresponde a los EVAL_TILE px centrales del tile,
    para comparar con el puntaje por tile de la grilla de evaluación."""
    size = maps.shape[-1]
    half = round(size * EVAL_TILE / tile) // 2
    return maps[:, size // 2 - half:size // 2 + half, size // 2 - half:size // 2 + half].reshape(len(maps), -1).max(1)


def synthetic_defect_control(pc, dataset, gt, scores, variant, n=60, radius=10, color=(90, 60, 40), seed=SEED):
    """Pega un disco oscuro (radio en px de la original) en el centro de `n` tiles sanos de la grilla de
    evaluación y compara el máximo del mapa con y sin disco, con el tile de la variante centrado en él.
    Si el pipeline funciona, el AUROC de «con disco» contra «sin disco» es alto."""
    from PIL import ImageDraw

    tile = VARIANTS[variant]
    images = {im["id"]: im for im in gt["images"]}
    rows = scores[scores.defecto == 0].sample(n, random_state=seed)
    original, altered = [], []
    for r in rows.itertuples():
        photo = open_photo(dataset, images[r.image_id])
        x0, y0 = int(r.x0) + EVAL_TILE // 2 - tile // 2, int(r.y0) + EVAL_TILE // 2 - tile // 2
        x0, y0 = min(max(x0, 0), photo.width - tile), min(max(y0, 0), photo.height - tile)
        cx, cy = int(r.x0) + EVAL_TILE // 2, int(r.y0) + EVAL_TILE // 2
        original.append(np.asarray(crop(photo, x0, y0, tile)))
        ImageDraw.Draw(photo).ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color)
        altered.append(np.asarray(crop(photo, x0, y0, tile)))
    before = central_max(pc.predict_batch(np.stack(original)), tile)
    after = central_max(pc.predict_batch(np.stack(altered)), tile)
    return {"tiles": n, "diametro_px": 2 * radius, "maximo_sin_disco": float(np.median(before)),
            "maximo_con_disco": float(np.median(after)),
            "AUROC_con_vs_sin": ab.patch_auroc(np.r_[np.zeros(n), np.ones(n)], np.r_[before, after])}


def box_percentiles(dataset, gt, folder):
    """Para cada caja real: en qué percentil de la tela de su foto queda el máximo del mapa dentro de la caja.
    50 = como la tela típica de esa prenda; cerca de 100 = de lo más anómalo de la foto."""
    import pandas as pd

    rows = []
    for image in gt["images"]:
        m = load_map(folder, image["id"])
        fabric = fabric_mask(open_photo(dataset, image))[::MAP_STEP, ::MAP_STEP][:m.shape[0], :m.shape[1]]
        reference = np.sort(m[fabric & (m > 0)])
        for a in gt["annotations"]:
            if a["image_id"] != image["id"]:
                continue
            x, y, w, h = a["bbox"]
            region = m[int(y) // MAP_STEP:int(y + h) // MAP_STEP + 1, int(x) // MAP_STEP:int(x + w) // MAP_STEP + 1]
            if region.size and region.max() > 0:
                rows.append({"lado": (w * h) ** 0.5,
                             "percentil": 100 * np.searchsorted(reference, region.max()) / len(reference)})
    df = pd.DataFrame(rows)
    df["tamaño"] = pd.cut(df.lado, [0, 16, 32, 64, np.inf], right=False,
                          labels=["< 16 px", "16–32 px", "32–64 px", "≥ 64 px"])
    return df.groupby("tamaño", observed=True).percentil.describe()[["count", "25%", "50%", "75%"]]


def bank_control(pc, dataset, gt_train, tiles_train, items, scores, column, n=60, seed=SEED):
    """Mediana del máximo del mapa (zona central de EVAL_TILE px) en tiles del banco, en tiles sanos de train
    que no están en el banco y en los tiles de valid. El banco tiene que dar lo más bajo; la distancia entre
    los demás muestra cuánto cambia «lo normal» de una prenda a otra."""
    from PIL import Image

    tile = VARIANTS[next(v for v in VARIANTS if column.endswith(v))]
    names = {i["name"] for i in items}
    images = {im["id"]: im for im in gt_train["images"]}
    candidates = tiles_train[(tiles_train.tile == tile) & (tiles_train.tela >= MIN_FABRIC) &
                             (tiles_train.estado == "sano")].sample(frac=1, random_state=seed)
    outside = [r for r in candidates.itertuples()
               if f"{images[r.image_id]['captura']}__x{r.x0}_y{r.y0}.png" not in names][:n]
    bank = np.stack([np.asarray(Image.open(i["path"]).convert("RGB")) for i in random.Random(seed).sample(items, n)])
    others = np.stack([np.asarray(crop(open_photo(dataset, images[r.image_id]), r.x0, r.y0, tile)) for r in outside])
    return {"banco (train)": float(np.median(central_max(pc.predict_batch(bank), tile))),
            "sanos de train fuera del banco": float(np.median(central_max(pc.predict_batch(others), tile))),
            "sanos de valid": float(scores[scores.defecto == 0][column].median()),
            "con defecto de valid": float(scores[scores.defecto == 1][column].median())}


# --------------------------------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------------------------------

TILE_COLORS = {"fondo": "#9e9e9e", "sano": "#2e7d32", "dudoso": "#ef6c00", "defecto": "#c62828"}


def plot_tile_control(dataset, gt, tiles, image_ids, scale=8):
    """Por foto: la máscara de tela (izquierda) y el estado de cada tile de 256, como un punto en su centro."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    images = {im["id"]: im for im in gt["images"]}
    boxes = boxes_by_image(gt)
    fig, axes = plt.subplots(1, 2 * len(image_ids), figsize=(3.2 * len(image_ids), 4.6))
    for k, image_id in enumerate(image_ids):
        photo = open_photo(dataset, images[image_id])
        small = photo.resize((photo.width // scale, photo.height // scale))
        mask = fabric_mask(photo)[::scale, ::scale]
        left, right = axes[2 * k], axes[2 * k + 1]
        left.imshow(small)
        left.imshow(np.ma.masked_where(mask, np.zeros(mask.shape)), cmap="gray", alpha=0.8, vmin=-1, vmax=1)
        left.set_title("fondo descartado (gris)", fontsize=8)
        right.imshow(small)
        t = tiles[(tiles.image_id == image_id) & (tiles.tile == EVAL_TILE)]
        state = np.where(t.tela < MIN_FABRIC, "fondo", t.estado)
        for name, color in TILE_COLORS.items():
            sel = state == name
            right.scatter((t.x0[sel] + EVAL_TILE / 2) / scale, (t.y0[sel] + EVAL_TILE / 2) / scale, s=7, c=color)
        for x1, y1, x2, y2 in boxes[image_id]:
            right.add_patch(Rectangle((x1 / scale, y1 / scale), (x2 - x1) / scale, (y2 - y1) / scale,
                                      fill=False, ec="red", lw=0.8))
        right.set_title("estado de cada tile", fontsize=8)
    for ax in axes:
        ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in TILE_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_tiles(paths_or_images, n_cols=8, title=""):
    """Grilla de tiles (rutas de PNG o imágenes PIL)."""
    import matplotlib.pyplot as plt
    from PIL import Image

    n_rows = -(-len(paths_or_images) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.6 * n_cols, 1.6 * n_rows + 0.4), squeeze=False)
    for ax, item in zip(axes.flat, paths_or_images):
        ax.imshow(Image.open(item) if isinstance(item, (str, Path)) else item)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    plt.tight_layout()
    return fig


def defect_tiles(dataset, gt, tiles, n, tile=EVAL_TILE, seed=SEED):
    """Recortes de tiles con defecto, para comparar a ojo con los del banco."""
    images = {im["id"]: im for im in gt["images"]}
    rows = tiles[(tiles.tile == tile) & (tiles.estado == "defecto") & (tiles.tela >= MIN_FABRIC)]
    rows = rows.sample(min(n, len(rows)), random_state=seed)
    return [crop(open_photo(dataset, images[r.image_id]), r.x0, r.y0, tile) for r in rows.itertuples()]


def plot_roc(scores, columns, title):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    for column in columns:
        fpr, tpr, _ = roc_curve(scores.defecto, scores[column])
        ax.plot(fpr, tpr, label=f"{column} ({ab.patch_auroc(scores.defecto, scores[column]):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", c="gray")
    ax.set_xlabel("tasa de falsos positivos (tiles sanos)")
    ax.set_ylabel("tasa de verdaderos positivos (tiles con defecto)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
    plt.tight_layout()
    return fig


def plot_examples(dataset, gt, folder, tau, yolo_predictions, yolo_threshold, n=4, crop_side=512, seed=SEED):
    """Recortes alrededor de defectos reales: foto con cajas reales (verde) y de YOLO sobre su umbral (azul),
    y el mapa de PatchCore con el contorno de τ."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    images = {im["id"]: im for im in gt["images"]}
    chosen = random.Random(seed).sample(gt["annotations"], min(n, len(gt["annotations"])))
    fig, axes = plt.subplots(2, len(chosen), figsize=(3.1 * len(chosen), 6.4), squeeze=False)
    for col, a in enumerate(chosen):
        image = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        x0 = int(min(max(x + w / 2 - crop_side / 2, 0), image["width"] - crop_side))
        y0 = int(min(max(y + h / 2 - crop_side / 2, 0), image["height"] - crop_side))
        photo = open_photo(dataset, image).crop((x0, y0, x0 + crop_side, y0 + crop_side))
        m = load_map(folder, image["id"])[y0 // MAP_STEP:(y0 + crop_side) // MAP_STEP,
                                           x0 // MAP_STEP:(x0 + crop_side) // MAP_STEP]
        top, bottom = axes[0][col], axes[1][col]
        top.imshow(photo)
        bottom.imshow(photo)
        bottom.imshow(m, cmap="inferno", alpha=0.6, extent=(0, crop_side, crop_side, 0))
        bottom.contour(np.linspace(0, crop_side, m.shape[1]), np.linspace(0, crop_side, m.shape[0]), m,
                       levels=[tau], colors="cyan", linewidths=1)
        for other in gt["annotations"]:
            if other["image_id"] == image["id"]:
                bx, by, bw, bh = other["bbox"]
                for ax in (top, bottom):
                    ax.add_patch(Rectangle((bx - x0, by - y0), bw, bh, fill=False, ec="lime", lw=1.2))
        for p in yolo_predictions:
            if p["image_id"] == image["id"] and p["score"] >= yolo_threshold:
                bx, by, bw, bh = p["bbox"]
                top.add_patch(Rectangle((bx - x0, by - y0), bw, bh, fill=False, ec="deepskyblue", lw=1, ls="--"))
        top.set_title(f"lado {(w * h) ** 0.5:.0f} px", fontsize=8)
        for ax in (top, bottom):
            ax.set_xlim(0, crop_side)
            ax.set_ylim(crop_side, 0)
            ax.axis("off")
    fig.suptitle("Arriba: cajas reales (verde) y YOLO sobre su umbral (azul). Abajo: mapa de PatchCore y "
                 "contorno de τ (celeste)", fontsize=9)
    plt.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------------
# Espacio latente (figura ilustrativa: sólo valid, variante congelada; no cambia ningún resultado)
# --------------------------------------------------------------------------------------------------

LATENT_SIZES = {"banco": 1000, "sanos": 1500, "sanos_top": 500}  # puntos por grupo; de las cajas van todas
LATENT_TOP = 0.01                                                # el 1 % de parches sanos más lejos del banco
LATENT_STYLE = {  # nombre, color, marcador, tamaño. Los tres colores pasan el validador de daltonismo
    "banco": ("banco (coreset)", "#9e9e9e", "o", 3),
    "sanos": ("sanos de valid, al azar", "#257de0", "o", 5),
    "sanos_top": ("sanos de valid, 1 % más lejos del banco", "#00b894", "^", 10),
    "cajas": ("dentro de una caja real (el más lejos de cada caja)", "#ec4647", "D", 20),
}


def _nearest_distance(pc, e, chunk=4096):
    """Distancia de cada vector al más cercano del banco, como en `ab.PatchCore.predict_batch`, pero por
    posición del mapa de características: sin interpolar ni suavizar."""
    import torch

    memory = torch.from_numpy(pc.state["memory"])
    return torch.cat([torch.cdist(e[s:s + chunk], memory).min(1).values for s in range(0, len(e), chunk)]).numpy()


def _patch_location(image_id, x0, y0, tile, i, j, gh, gw):
    """Parche (fila i, columna j del mapa de características del tile en x0, y0) en px de la original."""
    return {"image_id": int(image_id), "x": x0 + j * tile / gw, "y": y0 + i * tile / gh, "lado": tile / gw,
            "fila": int(i), "columna": int(j), "tile": [int(x0), int(y0), int(tile)]}


def latent_space(pc, dataset, gt, tiles, variant, sizes=LATENT_SIZES, top=LATENT_TOP, batch_size=32, seed=SEED):
    """Características de PatchCore (`ab.PatchCore._embed`, las que se comparan con el banco) y su distancia
    al vecino más cercano del banco, para cuatro grupos de parches:

    - banco: vectores del coreset, al azar;
    - sanos: parches al azar de todos los tiles sanos con tela de valid, en la grilla de la variante;
    - sanos_top: parches al azar entre el `top` (1 %) de esos parches con mayor distancia;
    - cajas: por cada caja real de valid, el parche de mayor distancia dentro de la caja, con el tile de la
      variante centrado en ella. Al ser un máximo, tiene ventaja sobre un parche sano al azar.

    Un parche es una posición del mapa de layer2: 8 px de la entrada, que son 8 px de la original en ×1 y
    16 px en ×0,5. Devuelve ({grupo: {"vectores", "distancia"}}, resumen). Los grupos sanos_top y cajas traen
    además "ubicacion": foto, esquina y lado del parche en la original, y su fila y columna en el tile.
    """
    import torch

    rng = np.random.default_rng(seed)
    tile = VARIANTS[variant]
    images = {im["id"]: im for im in gt["images"]}
    healthy = tiles[(tiles.tile == tile) & (tiles.estado == "sano") & (tiles.tela >= MIN_FABRIC)]
    rows = sorted((int(r.image_id), int(r.y0), int(r.x0)) for r in healthy.itertuples())
    _, (_, gh, gw) = pc._embed(np.zeros((1, INPUT_SIZE, INPUT_SIZE, 3), np.uint8))
    total = len(rows) * gh * gw
    pick = np.sort(rng.choice(total, min(sizes["sanos"], total), replace=False))
    k_top = max(1, round(top * total))
    distances, sampled = np.empty(total, np.float32), []
    top_d, top_e, top_i = torch.empty(0), None, torch.empty(0, dtype=torch.long)
    photo, current = None, None
    for start in range(0, len(rows), batch_size):  # sanos: una pasada, guardando sólo el 1 % más lejos
        arrays = []
        for image_id, y0, x0 in rows[start:start + batch_size]:
            if image_id != current:
                photo, current = open_photo(dataset, images[image_id]), image_id
            arrays.append(np.asarray(crop(photo, x0, y0, tile)))
        e, _ = pc._embed(np.stack(arrays))
        d = _nearest_distance(pc, e)
        lo = start * gh * gw
        distances[lo:lo + len(d)] = d
        sampled.append(e[torch.from_numpy(pick[(pick >= lo) & (pick < lo + len(d))] - lo)].numpy())
        d, index = torch.from_numpy(d), torch.arange(lo, lo + len(d))
        if len(top_d) == k_top:
            keep = d > top_d.min()
            d, e, index = d[keep], e[keep], index[keep]
        candidates_d = torch.cat([top_d, d])
        candidates_e = e if top_e is None else torch.cat([top_e, e])
        candidates_i = torch.cat([top_i, index])
        order = torch.topk(candidates_d, min(k_top, len(candidates_d))).indices
        top_d, top_e, top_i = candidates_d[order], candidates_e[order], candidates_i[order]
    chosen_top = rng.choice(len(top_d), min(sizes["sanos_top"], len(top_d)), replace=False)
    memory = pc.state["memory"]
    bank = memory[rng.choice(len(memory), min(sizes["banco"], len(memory)), replace=False)]

    by_image = {}
    for a in gt["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    box_vectors, box_distance, box_side, box_where = [], [], [], []
    for image_id, annotations in by_image.items():  # cajas: el tile de la variante centrado en cada una
        image = images[image_id]
        photo = open_photo(dataset, image)
        for start in range(0, len(annotations), batch_size):
            chunk, arrays, cells = annotations[start:start + batch_size], [], []
            for a in chunk:
                x, y, w, h = a["bbox"]
                x0 = int(min(max(x + w / 2 - tile / 2, 0), image["width"] - tile))
                y0 = int(min(max(y + h / 2 - tile / 2, 0), image["height"] - tile))
                arrays.append(np.asarray(crop(photo, x0, y0, tile)))
                j1 = min(max(int((x - x0) * gw / tile), 0), gw - 1)
                i1 = min(max(int((y - y0) * gh / tile), 0), gh - 1)
                j2 = max(j1 + 1, min(gw, int(np.ceil((x + w - x0) * gw / tile))))
                i2 = max(i1 + 1, min(gh, int(np.ceil((y + h - y0) * gh / tile))))
                cells.append((i1, i2, j1, j2, x0, y0))
            e, (b, _, _) = pc._embed(np.stack(arrays))
            d = _nearest_distance(pc, e).reshape(b, gh, gw)
            e = e.reshape(b, gh, gw, -1)
            for k, ((i1, i2, j1, j2, x0, y0), a) in enumerate(zip(cells, chunk)):
                region = d[k, i1:i2, j1:j2]
                i, j = np.unravel_index(region.argmax(), region.shape)
                box_vectors.append(e[k, i1 + i, j1 + j].numpy())
                box_distance.append(float(region.max()))
                box_side.append(float((a["bbox"][2] * a["bbox"][3]) ** 0.5))
                box_where.append({**_patch_location(image_id, x0, y0, tile, i1 + i, j1 + j, gh, gw),
                                  "caja": [float(v) for v in a["bbox"]]})

    def top_location(k):  # índice global de un parche sano -> su ubicación
        image_id, y0, x0 = rows[k // (gh * gw)]
        return _patch_location(image_id, x0, y0, tile, *divmod(k % (gh * gw), gw), gh, gw)

    groups = {"banco": {"vectores": bank, "distancia": np.zeros(len(bank), np.float32)},
              "sanos": {"vectores": np.concatenate(sampled), "distancia": distances[pick]},
              "sanos_top": {"vectores": top_e[chosen_top].numpy(), "distancia": top_d[chosen_top].numpy(),
                            "ubicacion": [top_location(int(top_i[k])) for k in chosen_top]},
              "cajas": {"vectores": np.stack(box_vectors), "distancia": np.array(box_distance, np.float32),
                        "ubicacion": box_where}}
    cell = top_i % (gh * gw)
    on_border = (cell // gw == 0) | (cell // gw == gh - 1) | (cell % gw == 0) | (cell % gw == gw - 1)
    cut, box_distance, box_side = float(top_d.min()), np.array(box_distance), np.array(box_side)
    bins = {"< 16 px": box_side < 16, "16–32 px": (box_side >= 16) & (box_side < 32), "≥ 32 px": box_side >= 32}
    summary = {
        "variante": variant, "tiles_sanos": len(rows), "parches_sanos": total, "cajas": len(box_distance),
        "puntos": {g: len(v["vectores"]) for g, v in groups.items()},
        "corte_1_por_ciento": cut,
        "mediana_distancia": {"sanos (todos)": float(np.median(distances)),
                              "1 % más lejos (todos)": float(top_d.median()), "cajas": float(np.median(box_distance))},
        "percentil_mediano_de_las_cajas_entre_los_sanos": float(
            100 * np.median(np.searchsorted(np.sort(distances), box_distance) / total)),
        "fraccion_de_cajas_sobre_el_corte": float((box_distance >= cut).mean()),
        "fraccion_de_cajas_sobre_el_corte_por_tamano": {k: float((box_distance[m] >= cut).mean())
                                                        for k, m in bins.items() if m.any()},
        "cajas_por_tamano": {k: int(m.sum()) for k, m in bins.items()},
        # si el 1 % más lejos fuera un efecto del relleno de la CNN, se concentraría en el borde del tile
        "fraccion_del_1_por_ciento_en_el_borde_del_tile": float(on_border.float().mean()),
        "fraccion_de_posiciones_en_el_borde_del_tile": float(1 - (gh - 2) * (gw - 2) / (gh * gw)),
    }
    return groups, summary


def project_latent(groups, seed=SEED):
    """PCA de todos los puntos juntos, sin estandarizar (PatchCore compara distancias euclídeas). Sus dos
    primeras componentes son el panel lineal, que conserva mejor las distancias; las 50 primeras van a UMAP
    (t-SNE si no está umap-learn), que sólo sirve para mirar vecindades."""
    from sklearn.decomposition import PCA

    X = np.concatenate([g["vectores"] for g in groups.values()]).astype(np.float32)
    pca = PCA(n_components=min(50, *X.shape), random_state=seed)
    Z = pca.fit_transform(X)
    try:
        import inspect
        import warnings

        with warnings.catch_warnings():  # umap importa tqdm.auto, que avisa que no hay ipywidgets
            warnings.simplefilter("ignore")
            import umap
        # el pipeline clásico de UMAP (el de 0.5.x); desde 0.6 hay que pedirlo explícitamente
        legacy = {"compatibility_layout": True} if "compatibility_layout" in inspect.signature(umap.UMAP).parameters else {}
        embedding = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed, n_jobs=1, **legacy).fit_transform(Z)
        method = "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE

        embedding, method = TSNE(init="pca", perplexity=30, random_state=seed).fit_transform(Z), "t-SNE"
    bounds = np.cumsum([0] + [len(g["vectores"]) for g in groups.values()])
    split = lambda A: {name: A[a:b] for name, a, b in zip(groups, bounds[:-1], bounds[1:])}  # noqa: E731
    return {"pca": split(Z[:, :2]), "no_lineal": split(embedding), "metodo": method,
            "varianza_pca": pca.explained_variance_ratio_[:2].tolist()}


def plot_latent_space(groups, summary, projection, title):
    """PCA a 2D, PCA a 50 + UMAP y el histograma de la distancia real al banco (sanos, 1 % más lejos, cajas)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fmt = lambda n: f"{n:,}".replace(",", ".")  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, key in zip(axes[:2], ("pca", "no_lineal")):
        for g in ("banco", "sanos", "sanos_top", "cajas"):  # las cajas, encima de todo
            _, color, marker, size = LATENT_STYLE[g]
            P = projection[key][g]
            ax.scatter(P[:, 0], P[:, 1], s=size, c=color, marker=marker, alpha=1 if g == "cajas" else 0.55,
                       edgecolors="white" if g == "cajas" else "none", linewidths=0.6)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    v = projection["varianza_pca"]
    axes[0].set_title("PCA a 2 dimensiones (conserva mejor las distancias)", fontsize=10)
    axes[0].set_xlabel(f"componente 1 ({100 * v[0]:.0f} % de la varianza)", fontsize=9)
    axes[0].set_ylabel(f"componente 2 ({100 * v[1]:.0f} %)", fontsize=9)
    axes[1].set_title(f"PCA a 50 + {projection['metodo']} (ilustrativo: sus distancias no son fiables)", fontsize=10)

    ax = axes[2]
    data = {g: groups[g]["distancia"] for g in ("sanos", "sanos_top", "cajas")}
    edges = np.linspace(min(d.min() for d in data.values()), max(d.max() for d in data.values()), 50)
    for g, d in data.items():
        _, color, _, _ = LATENT_STYLE[g]
        ax.hist(d, bins=edges, density=True, histtype="stepfilled", color=color, alpha=0.15)
        ax.hist(d, bins=edges, density=True, histtype="step", color=color, lw=1.8)
    ax.axvline(summary["corte_1_por_ciento"], color="#444444", ls="--", lw=1)
    above = int(round(summary["fraccion_de_cajas_sobre_el_corte"] * summary["cajas"]))
    ax.set_title(f"Distancia real al vecino más cercano del banco\ncajas sobre el corte: {above} de "
                 f"{summary['cajas']} ({100 * summary['fraccion_de_cajas_sobre_el_corte']:.0f} %); "
                 "sanos: 1 % por definición", fontsize=10)
    ax.set_xlabel("distancia (por parche, sin interpolar ni suavizar)", fontsize=9)
    ax.set_ylabel("densidad", fontsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [Line2D([], [], marker=marker, ls="", color=color, markersize=6,
                      label=f"{name} ({fmt(summary['puntos'][g])})")
               for g, (name, color, marker, _) in LATENT_STYLE.items()]
    handles.append(Line2D([], [], color="#444444", ls="--", lw=1, label="corte: 1 % de los sanos más lejos del banco"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout(rect=(0, 0.09, 1, 0.97))
    return fig


def _pick_per_photo(locations, n, per_photo, rng):
    """Hasta `n` índices al azar, con como mucho `per_photo` de una misma foto."""
    chosen, count = [], {}
    for k in rng.permutation(len(locations)):
        image_id = locations[k]["image_id"]
        if count.get(image_id, 0) < per_photo:
            chosen.append(int(k))
            count[image_id] = count.get(image_id, 0) + 1
            if len(chosen) == n:
                break
    return chosen


def plot_patch_mosaic(dataset, gt, groups, variant, n=24, per_photo=2, context=64, n_cols=6, seed=SEED):
    """Recortes de valid con `context` px de la original alrededor de cada parche. A la izquierda, `n` parches
    al azar del 1 % de sanos más lejanos del banco (de los graficados en el espacio latente); a la derecha, `n`
    de cajas reales (el parche más lejano de cada una). Como mucho `per_photo` por foto, con `seed`.

    Recuadro amarillo: el parche. Celeste punteado: la caja real. Blanco punteado: el borde del tile procesado,
    si cae dentro del recorte (ahí la CNN rellena con ceros)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rng = np.random.default_rng(seed)
    images = {im["id"]: im for im in gt["images"]}
    blocks = {g: _pick_per_photo(groups[g]["ubicacion"], n, per_photo, rng) for g in ("sanos_top", "cajas")}
    n_rows = -(-n // n_cols)
    fig, axes = plt.subplots(n_rows, 2 * n_cols + 1, figsize=(1.55 * (2 * n_cols + 0.3), 1.75 * n_rows + 0.9),
                             gridspec_kw={"width_ratios": [1] * n_cols + [0.3] + [1] * n_cols}, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    photos = {}
    for block, (g, chosen) in enumerate(blocks.items()):
        for number, k in enumerate(chosen):
            where, distance = groups[g]["ubicacion"][k], float(groups[g]["distancia"][k])
            image = images[where["image_id"]]
            if where["image_id"] not in photos:
                photos[where["image_id"]] = open_photo(dataset, image)
            side = where["lado"]
            width = int(round(side + 2 * context))
            cx0 = int(min(max(where["x"] - context, 0), image["width"] - width))
            cy0 = int(min(max(where["y"] - context, 0), image["height"] - width))
            ax = axes[number // n_cols][number % n_cols + block * (n_cols + 1)]
            ax.imshow(photos[where["image_id"]].crop((cx0, cy0, cx0 + width, cy0 + width)),
                      extent=(cx0, cx0 + width, cy0 + width, cy0))
            tx0, ty0, t = where["tile"]
            for x in (tx0, tx0 + t):
                if cx0 <= x <= cx0 + width:
                    ax.axvline(x, color="white", ls=":", lw=1)
            for y in (ty0, ty0 + t):
                if cy0 <= y <= cy0 + width:
                    ax.axhline(y, color="white", ls=":", lw=1)
            if "caja" in where:
                bx, by, bw, bh = where["caja"]
                ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec="#00e5ff", lw=1, ls="--"))
            ax.add_patch(Rectangle((where["x"], where["y"]), side, side, fill=False, ec="#ffd400", lw=1.6))
            ax.set_xlim(cx0, cx0 + width)
            ax.set_ylim(cy0 + width, cy0)
            label = f"#{number + 1}  d {distance:.2f}".replace(".", ",")
            if "caja" in where:
                label += f" · {(where['caja'][2] * where['caja'][3]) ** 0.5:.0f} px"
            ax.set_title(label, fontsize=7)
    patch = f"{int(groups['cajas']['ubicacion'][0]['lado'])} px" if groups["cajas"]["ubicacion"] else ""
    titles = {"sanos_top": f"1 % de parches sanos más lejanos del banco ({len(blocks['sanos_top'])})",
              "cajas": f"parche más lejano de cajas reales ({len(blocks['cajas'])})"}
    plt.tight_layout(rect=(0, 0.04, 1, 0.95))
    for block, g in enumerate(blocks):
        left = axes[0][block * (n_cols + 1)].get_position()
        right = axes[0][block * (n_cols + 1) + n_cols - 1].get_position()
        fig.text((left.x0 + right.x1) / 2, 0.985, titles[g], ha="center", va="top", fontsize=10)
    fig.text(0.5, 0.01, f"CISUTAC {dataset}, valid, PatchCore {variant}. Recuadro amarillo: el parche ({patch} de la "
             f"original); celeste punteado: la caja real; blanco punteado: borde del tile procesado. {context} px de "
             f"contexto; como mucho {per_photo} por foto; d = distancia al vecino más cercano del banco.",
             ha="center", va="bottom", fontsize=8)
    return fig

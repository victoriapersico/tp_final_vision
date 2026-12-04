"""Verificador de segunda etapa para las cajas de YOLO en CISUTAC (notebook 02e).

Motivación (diagnóstico del issue #5, `reports/cisutac/errores/README.md`): la A3 ya ve casi todos los
agujeros entre sus candidatas, pero su confianza no separa los aciertos de las alucinaciones ni de las cajas
mal encuadradas. Este módulo agrega una segunda mirada *coarse-to-fine*:

1. **Primera etapa:** la A3 (YOLO por tiles) propone candidatas, como siempre.
2. **Segunda etapa:** una CNN chica (ResNet18 de ImageNet) mira cada candidata en un recorte de la foto
   original, a mayor resolución y con contexto alrededor, y estima qué tan bien la caja cubre un defecto
   (el IoU con la caja real más cercana, como la «confianza de localización» de IoU-Net, Jiang et al.,
   ECCV 2018). Un cuarto canal marca dónde está la caja dentro del recorte.
3. **Puntaje nuevo:** media geométrica ponderada `conf_yolo^(1-α) · p^α`. Las cajas no cambian.

Para entrenar el verificador hacen falta candidatas de train con los errores que el detector comete en
fotos que **no vio**. Por eso se entrenan dos detectores, cada uno con la mitad de train (agrupada por
fecha, como el split), y cada uno propone sobre la otra mitad (predicciones fuera de pliegue).

Nada de esto toca test. Las métricas son las de `detection_eval.py`, en px de la original.
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import cisutac_baseline as cb
from detection_eval import (best_f1_threshold, bootstrap_interval, coco_ap, match_detections, summarize,
                            xywh_to_xyxy)
from eda_utils import box_iou

RESULTS = cb.RESULTS / "verificador"


# --------------------------------------------------------------------------------------------------
# Pliegues de train y propuestas fuera de pliegue
# --------------------------------------------------------------------------------------------------

def capture_date(file_name):
    """Fecha de la captura (AAAAMMDD), al principio del nombre de archivo de CISUTAC."""
    return Path(file_name).name[:8]


def folds_by_date(gt, k=2):
    """Reparte las fotos de train en `k` pliegues sin partir ninguna fecha, lo más parejos posible.

    Igual que el split de CIS-5, que agrupa por día: así cada detector propone sobre días que no vio.
    Devuelve una lista de `k` listas de `file_name`.
    """
    by_date = defaultdict(list)
    for image in gt["images"]:
        by_date[capture_date(image["file_name"])].append(image["file_name"])
    folds = [[] for _ in range(k)]
    for date in sorted(by_date, key=lambda d: (-len(by_date[d]), d)):  # el más grande primero, al más vacío
        min(folds, key=len).extend(by_date[date])
    return folds


def subset_ground_truth(gt, files):
    files = set(files)
    images = [im for im in gt["images"] if im["file_name"] in files]
    ids = {im["id"] for im in images}
    return {**gt, "images": images, "annotations": [a for a in gt["annotations"] if a["image_id"] in ids]}


def predict_images(weights, dataset, gt, tile=640, overlap=0.2, conf=0.001):
    """Predicciones por tiles (SAHI, mismo criterio que `cb.evaluate`) sobre las fotos de `gt`."""
    predict = cb.make_predictor(weights, "tiles", tile=tile, overlap=overlap, conf=conf)
    folder = cb.original_dir(dataset)
    predictions = []
    for image in gt["images"]:
        predictions += [{"image_id": image["id"], "bbox": [round(v, 2) for v in box], "score": round(s, 5)}
                        for box, s in predict(folder / image["file_name"])]
    return predictions


def top_per_image(predictions, k=100):
    """Las `k` predicciones de mayor confianza por foto: las mismas que cuenta el mAP de COCO."""
    by_image = defaultdict(list)
    for p in predictions:
        by_image[p["image_id"]].append(p)
    return [p for preds in by_image.values() for p in sorted(preds, key=lambda p: -p["score"])[:k]]


# --------------------------------------------------------------------------------------------------
# Candidatas y etiquetas
# --------------------------------------------------------------------------------------------------

def max_iou(gt, predictions):
    """IoU de cada predicción con la caja real más cercana de su foto (0 si la foto no tiene cajas)."""
    truths = defaultdict(list)
    for a in gt["annotations"]:
        truths[a["image_id"]].append(xywh_to_xyxy(a["bbox"]))
    return np.array([max((box_iou(xywh_to_xyxy(p["bbox"]), t) for t in truths[p["image_id"]]), default=0.0)
                     for p in predictions], dtype=np.float32)


def jittered_truths(gt, n=4, scale=0.3, seed=0):
    """Copias corridas y reescaladas de cada caja real, para que el verificador vea cajas buenas y malas
    del mismo defecto. Devuelve candidatas con el formato de las predicciones (sin `score`)."""
    rng = random.Random(seed)
    out = []
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        out.append({"image_id": a["image_id"], "bbox": [x, y, w, h]})
        for _ in range(n):
            nw, nh = w * np.exp(rng.uniform(-scale, scale) * 2), h * np.exp(rng.uniform(-scale, scale) * 2)
            cx, cy = x + w / 2 + rng.uniform(-scale, scale) * w, y + h / 2 + rng.uniform(-scale, scale) * h
            out.append({"image_id": a["image_id"], "bbox": [cx - nw / 2, cy - nh / 2, nw, nh]})
    return out


def training_candidates(gt, predictions, negatives_per_image=30, jitter=4, seed=0):
    """Candidatas de train para el verificador: dict con `cajas` (formato de predicción) y `iou`.

    - Todas las propuestas que tocan un defecto (IoU ≥ 0,1).
    - Las `negatives_per_image` propuestas de mayor confianza que no tocan ninguno (alucinaciones difíciles).
    - Las cajas reales y `jitter` copias corridas de cada una.
    """
    iou = max_iou(gt, predictions)
    by_image = defaultdict(list)
    for p, v in zip(predictions, iou):
        by_image[p["image_id"]].append((p, v))
    boxes = []
    for preds in by_image.values():
        preds.sort(key=lambda item: -item[0]["score"])
        boxes += [p for p, v in preds if v >= 0.1]
        boxes += [p for p, v in preds if v < 0.1][:negatives_per_image]
    boxes += jittered_truths(gt, jitter, seed=seed)
    return {"cajas": boxes, "iou": max_iou(gt, boxes)}


# --------------------------------------------------------------------------------------------------
# Recortes
# --------------------------------------------------------------------------------------------------

def crop_boxes(dataset, gt, boxes, context=3.0, size=128, min_side=16):
    """Recorte cuadrado de la original alrededor de cada caja, en uint8 de forma (N, 4, size, size).

    Lado del recorte: `context` · max(ancho, alto, `min_side`), centrado en la caja. Los defectos chicos
    se ven ampliados (un agujero de 10 px ocupa unos 40 px de 128) y los grandes reducidos. Canal 4: 255
    dentro de la caja y 0 fuera, para que la red sepa qué se le pregunta. Fuera de la foto queda negro.
    """
    from PIL import Image, ImageDraw

    files = {im["id"]: im["file_name"] for im in gt["images"]}
    by_image = defaultdict(list)
    for k, b in enumerate(boxes):
        by_image[b["image_id"]].append(k)
    out = np.zeros((len(boxes), 4, size, size), dtype=np.uint8)
    folder = cb.original_dir(dataset)
    for image_id, indices in by_image.items():
        with Image.open(folder / files[image_id]) as im:
            im = im.convert("RGB")
            for k in indices:
                x, y, w, h = boxes[k]["bbox"]
                side = context * max(w, h, min_side)
                x0, y0 = x + w / 2 - side / 2, y + h / 2 - side / 2
                patch = im.crop((round(x0), round(y0), round(x0 + side), round(y0 + side)))
                out[k, :3] = np.asarray(patch.resize((size, size), Image.BILINEAR)).transpose(2, 0, 1)
                mask = Image.new("L", (size, size), 0)
                f = size / side
                ImageDraw.Draw(mask).rectangle(((x - x0) * f, (y - y0) * f, (x + w - x0) * f - 1, (y + h - y0) * f - 1),
                                               fill=255)
                out[k, 3] = np.asarray(mask)
    return out


# --------------------------------------------------------------------------------------------------
# Red y entrenamiento
# --------------------------------------------------------------------------------------------------

MEAN = (0.485, 0.456, 0.406, 0.5)
STD = (0.229, 0.224, 0.225, 0.5)


def build_net(pretrained=True):
    """ResNet18 de ImageNet con 4 canales de entrada (el 4.º arranca en cero) y una salida."""
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    old = net.conv1
    net.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        net.conv1.weight.zero_()
        net.conv1.weight[:, :3] = old.weight
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


def _as_float(batch, device):
    import torch

    return torch.as_tensor(batch, device=device).float() / 255


def _normalize(x):
    import torch

    mean = torch.tensor(MEAN, device=x.device).view(1, 4, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 4, 1, 1)
    return (x - mean) / std


def _to_input(batch, device):
    return _normalize(_as_float(batch, device))


def _augment(x, generator):
    """Las 8 simetrías del cuadrado (un agujero no tiene orientación) y ±20 % de brillo, por muestra."""
    import torch

    out = torch.empty_like(x)
    group = torch.randint(0, 8, (len(x),), generator=generator).to(x.device)
    for g in range(8):
        sel = group == g
        if sel.any():
            y = torch.rot90(x[sel], g % 4, dims=(2, 3))
            out[sel] = torch.flip(y, dims=(3,)) if g >= 4 else y
    gain = (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, generator=generator)).to(x.device)
    out[:, :3] = (out[:, :3] * gain).clamp(0, 1)
    return out


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train_verifier(crops, iou, groups, target="iou", epochs=15, batch=128, lr=3e-4, holdout=0.15, seed=0,
                   out_dir=None, pretrained=True):
    """Entrena el verificador y devuelve (red, historial).

    - `target="iou"`: BCE contra el IoU con la caja real (etiqueta blanda); `"binario"`: 1 si IoU ≥ 0,5.
    - `groups`: foto de cada recorte. Una fracción `holdout` de las fotos de train queda afuera para elegir
      la época (mayor AP para separar IoU ≥ 0,5 del resto); valid no se usa para entrenar ni elegir épocas.
    - Si `out_dir` tiene `verificador.pt` e `historial.json`, se reutilizan sin entrenar.
    """
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    out_dir = Path(out_dir) if out_dir else None
    device = _device()
    net = build_net(pretrained).to(device)
    if out_dir and (out_dir / "verificador.pt").exists():
        net.load_state_dict(torch.load(out_dir / "verificador.pt", map_location=device))
        print(f"Verificador ya entrenado, se reutiliza {out_dir / 'verificador.pt'}")
        return net.eval(), json.loads((out_dir / "historial.json").read_text(encoding="utf-8"))

    rng = random.Random(seed)
    photos = sorted(set(groups))
    held = set(rng.sample(photos, max(1, round(holdout * len(photos)))))
    is_held = np.array([g in held for g in groups])
    train_idx, held_idx = np.flatnonzero(~is_held), np.flatnonzero(is_held)
    y = iou.astype(np.float32) if target == "iou" else (iou >= 0.5).astype(np.float32)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * max(1, int(np.ceil(len(train_idx) / batch)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history, best, best_state = [], -1.0, None
    start = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        order = train_idx[torch.randperm(len(train_idx), generator=generator).numpy()]
        total = 0.0
        for s in range(0, len(order), batch):
            idx = np.sort(order[s:s + batch])
            x = _normalize(_augment(_as_float(crops[idx], device), generator))
            target_batch = torch.as_tensor(y[idx], device=device)
            loss = loss_fn(net(x).squeeze(1), target_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        p = predict_crops(net, crops[held_idx], batch=batch * 2)
        positive = iou[held_idx] >= 0.5
        ap = float(average_precision_score(positive, p)) if positive.any() else float("nan")
        auroc = float(roc_auc_score(positive, p)) if 0 < positive.sum() < len(positive) else float("nan")
        history.append({"epoca": epoch + 1, "perdida_train": total / len(train_idx), "ap_holdout": ap,
                        "auroc_holdout": auroc})
        print(f"  época {epoch + 1}/{epochs}: pérdida {total / len(train_idx):.4f} · AP holdout {ap:.3f} · "
              f"AUROC holdout {auroc:.3f}")
        if not np.isnan(ap) and ap > best or best_state is None:
            best, best_state = (ap if not np.isnan(ap) else best), {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    summary = {"historial": history, "mejor_ap_holdout": best, "fotos_holdout": len(held),
               "recortes_train": int(len(train_idx)), "recortes_holdout": int(len(held_idx)), "objetivo": target,
               "minutos": round((time.perf_counter() - start) / 60, 2), "dispositivo": device}
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), out_dir / "verificador.pt")
        (out_dir / "historial.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return net.eval(), summary


def predict_crops(net, crops, batch=256):
    """Probabilidad del verificador para cada recorte (sin aumentos)."""
    import torch

    device = next(net.parameters()).device
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(crops), batch):
            out.append(torch.sigmoid(net(_to_input(crops[s:s + batch], device)).squeeze(1)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------------------------------
# Repuntuación y evaluación
# --------------------------------------------------------------------------------------------------

def rescore(predictions, probs, alpha=0.5):
    """Puntaje nuevo `score^(1-α) · p^α`. α = 0 deja YOLO; α = 1 usa sólo el verificador."""
    return [dict(p, score=round(float(p["score"]) ** (1 - alpha) * float(q) ** alpha, 6))
            for p, q in zip(predictions, probs)]


def evaluation_metrics(name, dataset, split, gt, predictions, threshold=None, extra=None, out_root=None):
    """Mismas métricas que `cb.evaluate`, a partir de predicciones ya calculadas (no infiere).

    Escribe predicciones.json y metricas.json en `out_root/<name>` (por defecto, junto a las evaluaciones
    del bloque A) para que `scripts/analyze_detection_errors.py` las lea igual que a las demás.
    """
    if split == "test" and threshold is None:
        raise ValueError("En test el umbral tiene que venir de valid.")
    if threshold is None:
        threshold = best_f1_threshold(gt, predictions)
    matched = match_detections(gt, predictions, score_threshold=threshold)
    metrics = {"corrida": name, "dataset": dataset, "split": split, "modo": "tiles+verificador",
               "imagenes": len(gt["images"]), "cajas_reales": len(gt["annotations"]),
               "predicciones": len(predictions), **coco_ap(gt, predictions), "umbral_confianza": threshold,
               **summarize(matched), "ic95_recall": bootstrap_interval(matched, "recall"),
               "ic95_f1": bootstrap_interval(matched, "f1"), "encontrados_por_tamano": cb._found_by_size(matched),
               **(extra or {})}
    out = Path(out_root or cb.RESULTS / "evaluaciones") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "predicciones.json").write_text(json.dumps(predictions), encoding="utf-8")
    (out / "metricas.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def paired_bootstrap_map(gt, predictions_a, predictions_b, n=1000, seed=0, metric="mAP@0.5"):
    """Diferencia `metric`(b) − `metric`(a) con intervalo del 95 %, remuestreando fotos (las mismas para los dos).

    Cada foto remuestreada recibe un id nuevo, así una foto repetida cuenta dos veces como en un test más grande.
    """
    rng = random.Random(seed)
    ids = [im["id"] for im in gt["images"]]
    images = {im["id"]: im for im in gt["images"]}
    truths, preds_a, preds_b = defaultdict(list), defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        truths[a["image_id"]].append(a)
    for p in predictions_a:
        preds_a[p["image_id"]].append(p)
    for p in predictions_b:
        preds_b[p["image_id"]].append(p)

    def build(sample):
        new_gt = {**gt, "images": [], "annotations": []}
        pa, pb = [], []
        for new_id, old in enumerate(sample, start=1):
            new_gt["images"].append(dict(images[old], id=new_id))
            new_gt["annotations"] += [dict(a, image_id=new_id, id=len(new_gt["annotations"]) + j + 1)
                                      for j, a in enumerate(truths[old])]
            pa += [dict(p, image_id=new_id) for p in preds_a[old]]
            pb += [dict(p, image_id=new_id) for p in preds_b[old]]
        return new_gt, pa, pb

    point = coco_ap(gt, predictions_b)[metric] - coco_ap(gt, predictions_a)[metric]
    diffs = []
    for _ in range(n):
        g, pa, pb = build(rng.choices(ids, k=len(ids)))
        if not g["annotations"]:
            continue
        diffs.append(coco_ap(g, pb)[metric] - coco_ap(g, pa)[metric])
    diffs.sort()
    return {"diferencia": point, "ic95": (diffs[int(0.025 * len(diffs))], diffs[min(int(0.975 * len(diffs)), len(diffs) - 1)]),
            "remuestreos": len(diffs), "fraccion_mayor_a_0": sum(d > 0 for d in diffs) / len(diffs)}


# --------------------------------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------------------------------

def plot_crop_grid(crops, titles, n_cols=8, title=None):
    """Recortes RGB con el contorno de la caja (canal 4) en verde."""
    import matplotlib.pyplot as plt

    n = len(crops)
    rows = max(1, int(np.ceil(n / n_cols)))
    fig, axes = plt.subplots(rows, n_cols, figsize=(1.9 * n_cols, 2.1 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, crop, t in zip(axes.flat, crops, titles):
        ax.imshow(crop[:3].transpose(1, 2, 0))
        ax.contour(crop[3] > 127, levels=[0.5], colors="lime", linewidths=0.8)
        ax.set_title(t, fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    return fig

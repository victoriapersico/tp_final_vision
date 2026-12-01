"""E5 · Sugerencias del tutor para PatchCore en CISUTAC (exploratorio, sólo valid).

Parte de la configuración congelada de cada dataset (×0,5 en Spots, ×1 en Holes) y cambia una sola cosa:

- gris: tiles en escala de grises (0,299 R + 0,587 G + 0,114 B) replicada a 3 canales, en el banco y al
  evaluar (mapas y disco sintético).
- hsv: el banco son los mismos 1.000 tiles sanos más 2 copias de cada uno con jitter fuerte de brillo,
  saturación y tono (`JITTER`, semilla 2026). La evaluación usa los tiles sin aumentar.
- banco3000: 3.000 tiles sanos de train en lugar de 1.000. Es el mismo muestreo de `cp.sample_bank`, así que
  contiene a los 1.000 del banco congelado.

Presupuesto, con un criterio fijo para las tres: el coreset recibe siempre un pool de 1.024.000 vectores, como
el banco congelado (1.000 tiles × 1.024 posiciones). Si el banco tiene más tiles, el pool es un subconjunto al
azar de todas sus posiciones (semilla 2027). La memoria queda en 10.240 vectores y el ajuste cuesta lo mismo
que el congelado. En gris el pool es completo.

Compara contra los mapas de valid de la variante congelada, ya calculados. No abre test ni escribe
configuracion_congelada.json ni resultados_test.json. Uso, desde la raíz del repo:

    python scripts/e5_sugerencias_tutor.py verificar            # el ajuste de este script = ab.PatchCore.fit
    python scripts/e5_sugerencias_tutor.py spots gris [--prueba]
    python scripts/e5_sugerencias_tutor.py spots medianas       # después de las tres: puntaje_mediano.json
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cisutac_patchcore as cp  # noqa: E402
import detection_eval as de  # noqa: E402

ab = cp.ab
SUGERENCIAS = ("gris", "hsv", "banco3000")
N_SANOS, N_GRANDE, COPIAS_HSV = 1000, 3000, 2
POOL = 1000 * 1024                     # vectores que entran al coreset: los del banco congelado
SEMILLA_POOL = cp.SEED + 1
JITTER = {"brillo": (0.6, 1.4), "saturacion": (0.2, 1.8), "tono": (-0.5, 0.5)}  # factores uniformes
SEGUNDOS_POR_ITERACION = 0.035         # coreset con buffers sobre POOL vectores, medido en la Mac M2
SEGUNDOS_POR_TILE = 0.03               # cargar, aumentar y pasar un tile por la ResNet18
SALIDA = "sugerencias_tutor"
DESCRIPCION = {
    "gris": "tiles en escala de grises (0,299 R + 0,587 G + 0,114 B) replicada a 3 canales, en el banco y al evaluar",
    "hsv": ("banco: los 1.000 tiles sanos del banco congelado más 2 copias de cada uno con jitter de brillo "
            "×U(0,6; 1,4), saturación ×U(0,2; 1,8) y tono U(−0,5; 0,5) de vuelta completa (torchvision, en ese "
            "orden, semilla 2026); evaluación con tiles sin aumentar"),
    "banco3000": "banco con 3.000 tiles sanos de train en lugar de 1.000 (el mismo muestreo; contiene a los 1.000)",
}
PRESUPUESTO = (f"el coreset (1 %) recibe siempre un pool de {POOL:,} vectores, como el banco congelado; si el "
               f"banco tiene más tiles, el pool es un subconjunto al azar de todas sus posiciones (semilla "
               f"{SEMILLA_POOL}). Memoria: 10.240 vectores, igual que la congelada.").replace(",", ".")
CRITERIO_MEJORA = "IC 95 % de la diferencia pareada (sugerencia − congelada) entero sobre 0; sólo entonces se calcula mAP"


def to_gray(images):
    """(B, H, W, 3) uint8 -> luma 0,299 R + 0,587 G + 0,114 B, replicada a 3 canales."""
    luma = np.rint(images.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))
    return np.repeat(np.clip(luma, 0, 255).astype(np.uint8)[..., None], 3, axis=-1)


def jitter(image, factors):
    """Brillo, saturación y tono, en ese orden (torchvision), sobre un tile uint8 (H, W, 3)."""
    import torch
    import torchvision.transforms.functional as F

    brightness, saturation, hue = (float(f) for f in factors)
    t = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    t = F.adjust_hue(F.adjust_saturation(F.adjust_brightness(t, brightness), saturation), hue)
    return t.permute(1, 2, 0).numpy()


class Transformed:
    """PatchCore que transforma los tiles antes de inferir (gris). Sirve para `cp.compute_maps` y el disco."""

    def __init__(self, pc, transform):
        self.pc, self.transform = pc, transform

    def predict_batch(self, images):
        return self.pc.predict_batch(self.transform(images))


def new_patchcore():
    return ab.PatchCore(backbone=cp.BACKBONE, coreset=cp.CORESET, size=cp.INPUT_SIZE, seed=cp.SEED)


def greedy_coreset(features, ratio, projection_dim=128, seed=0):
    """`ab.greedy_coreset` con las mismas operaciones, pero reutilizando buffers en lugar de crear dos tensores
    del tamaño del pool en cada paso. Da los mismos índices (`verificar`) y en CPU es unas 2,5 veces más rápido."""
    import torch

    n = features.shape[0]
    k = max(1, int(n * ratio))
    if k >= n:
        return torch.arange(n)
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(features.shape[1], projection_dim, generator=generator) / projection_dim ** 0.5
    z = features @ projection
    selected = [int(torch.randint(n, (1,), generator=generator))]
    buffer, distance = torch.empty_like(z), torch.empty(n, dtype=z.dtype)

    def squared_distance(index, out):
        torch.sub(z, z[index], out=buffer)
        buffer.square_()
        return torch.sum(buffer, 1, out=out)

    min_distance = squared_distance(selected[0], torch.empty(n, dtype=z.dtype))
    for _ in range(k - 1):
        index = int(torch.argmax(min_distance))
        selected.append(index)
        torch.minimum(min_distance, squared_distance(index, distance), out=min_distance)
    return torch.tensor(selected)


def embed_pool(pc, items, factors=None, transform=None, pool=POOL, batch_size=32):
    """Características de los tiles del banco (los originales y, con `factors`, sus copias con jitter), en el
    orden y con los lotes de `ab.batches`. Si superan `pool` vectores, quedan `pool` posiciones al azar."""
    import torch

    copies = 0 if factors is None else factors.shape[1]
    sources = [(k, None) for k in range(len(items))] + [(k, c) for c in range(copies) for k in range(len(items))]
    _, (_, h, w) = pc._embed(np.zeros((1, cp.INPUT_SIZE, cp.INPUT_SIZE, 3), np.uint8))
    total = len(sources) * h * w
    keep = (np.arange(total) if total <= pool else
            np.sort(np.random.default_rng(SEMILLA_POOL).choice(total, pool, replace=False)))
    out, filled = None, 0
    for start in range(0, len(sources), batch_size):
        chunk = sources[start:start + batch_size]
        images = np.stack([ab.load_image(items[k]["path"], cp.INPUT_SIZE) if c is None else
                           jitter(ab.load_image(items[k]["path"], cp.INPUT_SIZE), factors[k, c]) for k, c in chunk])
        e, _ = pc._embed(images if transform is None else transform(images))
        lo = start * h * w
        a, b = np.searchsorted(keep, [lo, lo + len(e)])
        if out is None:
            out = torch.empty(len(keep), e.shape[1], dtype=e.dtype)
        out[filled:filled + b - a] = e[torch.from_numpy(keep[a:b] - lo)]
        filled += b - a
    assert filled == len(keep)
    return out, len(sources)


def fit_memory(pc, features):
    """Lo mismo que el final de `ab.PatchCore.fit`, con `greedy_coreset` de este script."""
    index = greedy_coreset(features, pc.coreset, seed=pc.seed)
    pc.state = {"memory": features[index].numpy(), "bank_size": np.array(features.shape[0])}


def verificar(n=40):
    """Sin jitter ni gris, el ajuste de este script da la misma memoria que `ab.PatchCore.fit`, bit a bit."""
    dataset, tile = "spots", cp.VARIANTS["x0.5"]
    gt = cp.ground_truth(dataset, "train")
    items = cp.bank_items(dataset, gt, cp.sample_bank(cp.index_tiles(dataset, "train", gt), tile, n), tile)
    reference = new_patchcore()
    start = time.perf_counter()
    reference.fit(items)
    print(f"ab.PatchCore.fit con {n} tiles: {time.perf_counter() - start:.1f} s")
    this = new_patchcore()
    start = time.perf_counter()
    features, _ = embed_pool(this, items)
    embedded = time.perf_counter() - start
    fit_memory(this, features)
    print(f"este script: {time.perf_counter() - start:.1f} s ({embedded / n:.3f} s por tile para las características)")
    same = np.array_equal(reference.state["memory"], this.state["memory"])
    print("memoria idéntica bit a bit:", same, reference.state["memory"].shape)
    assert same


def fit(dataset, name, variant, gt_train, tiles_train, prueba=False):
    """Banco de la sugerencia `name` sobre la escala congelada. Se guarda en results/ y se reutiliza."""
    tile, scale = cp.VARIANTS[variant], 20 if prueba else 1
    n, pool = (N_GRANDE if name == "banco3000" else N_SANOS) // scale, POOL // scale
    rows = cp.sample_bank(tiles_train, tile, n)
    items = cp.bank_items(dataset, gt_train, rows, tile)
    factors = None
    if name == "hsv":
        lows, highs = zip(*JITTER.values())
        factors = np.random.default_rng(cp.SEED).uniform(lows, highs, size=(len(items), COPIAS_HSV, 3))
    transform = to_gray if name == "gris" else None
    out = cp.RESULTS / dataset / f"{variant}_{name}{'_prueba' if prueba else ''}"
    signature = {"sugerencia": name, "variante": variant, "tile": tile, "entrada": cp.INPUT_SIZE,
                 "backbone": cp.BACKBONE, "coreset": cp.CORESET, "semilla": cp.SEED, "pool_maximo": pool,
                 "semilla_pool": SEMILLA_POOL, "jitter": JITTER if factors is not None else None,
                 "copias": 0 if factors is None else COPIAS_HSV, "tiles": [i["name"] for i in items]}
    pc = new_patchcore()
    bank, meta = out / "banco.npz", out / "banco.json"
    if bank.exists() and meta.exists() and json.loads(meta.read_text())["firma"] == signature:
        with np.load(bank) as saved:
            pc.state = {k: saved[k] for k in saved.files}
        info = json.loads(meta.read_text())
        print(f"banco leído de {out.relative_to(ROOT)}", flush=True)
    else:
        shutil.rmtree(out, ignore_errors=True)  # mapas de un banco anterior
        out.mkdir(parents=True)
        start = time.perf_counter()
        features, sources = embed_pool(pc, items, factors, transform, pool)
        embedded = time.perf_counter() - start
        print(f"características: {sources} tiles en {embedded / 60:.1f} min; pool {features.shape[0]:,}", flush=True)
        fit_memory(pc, features)
        np.savez(bank, **pc.state)
        info = {"firma": signature, "tiles_en_el_banco": sources, "tiles_distintos": len(items),
                "fotos_en_el_banco": len({i["image_id"] for i in items}),
                "pool": int(features.shape[0]), "tamano_memoria": int(pc.state["memory"].shape[0]),
                "segundos_caracteristicas": round(embedded, 1),
                "segundos_ajuste": round(time.perf_counter() - start, 1)}
        meta.write_text(json.dumps(info, ensure_ascii=False, indent=2))
        print(f"banco ajustado en {info['segundos_ajuste'] / 60:.1f} min", flush=True)
    info = {k: v for k, v in info.items() if k != "firma"}
    info["sha256_banco"] = cp.sha256(bank)
    if name == "banco3000":
        info["contiene_el_banco_congelado"] = set(cp.sample_bank(tiles_train, tile, N_SANOS // scale)) <= set(rows)
    model = pc if transform is None else Transformed(pc, transform)
    return model, items, factors, info, out


def plot_inputs(items, factors, n=6, seed=cp.SEED):
    """Tiles del banco tal como entran a PatchCore: original, gris y las dos copias con jitter."""
    import matplotlib.pyplot as plt

    chosen = np.random.default_rng(seed).choice(len(items), n, replace=False)
    labels = ["original (banco congelado)", "gris", "HSV, copia 1", "HSV, copia 2"]
    fig, axes = plt.subplots(4, n, figsize=(1.75 * n + 0.6, 7.6), squeeze=False)
    for col, k in enumerate(chosen):
        image = ab.load_image(items[k]["path"], cp.INPUT_SIZE)
        panels = [image, to_gray(image[None])[0], *(jitter(image, factors[k, c]) for c in range(COPIAS_HSV))]
        for row, panel in enumerate(panels):
            axes[row, col].imshow(panel)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        for c in range(COPIAS_HSV):
            b, s, h = factors[k, c]
            axes[2 + c, col].set_title(f"brillo ×{b:.2f} · sat. ×{s:.2f}\ntono {h:+.2f}".replace(".", ","), fontsize=6.5)
    for row, label in enumerate(labels):
        axes[row, 0].set_ylabel(label, fontsize=8)
    fig.suptitle("Tiles del banco como entran a PatchCore (las copias HSV sólo van al banco)", fontsize=9)
    plt.tight_layout()
    return fig


def run(dataset, name, prueba=False):
    config = json.loads((cp.REPORTS / dataset / "configuracion_congelada.json").read_text())
    variant = config["congelado"]["variante"]
    tag = "_prueba" if prueba else ""
    limit = {"train": 25, "valid": 5} if prueba else {"train": None, "valid": None}
    gt = {s: cp.ground_truth(dataset, s, limit[s]) for s in ("train", "valid")}
    tiles = {s: cp.index_tiles(dataset, s, gt[s], tag) for s in ("train", "valid")}
    report = (cp.RESULTS / dataset / "prueba" if prueba else cp.REPORTS / dataset) / SALIDA
    report.mkdir(parents=True, exist_ok=True)
    frozen_maps = cp.RESULTS / dataset / variant / "mapas_valid"

    timing = json.loads((frozen_maps / "tiempos.json").read_text())
    n_tiles = {"gris": N_SANOS, "hsv": N_SANOS * (1 + COPIAS_HSV), "banco3000": N_GRANDE}[name]
    estimate = (n_tiles * SEGUNDOS_POR_TILE + int(POOL * cp.CORESET) * SEGUNDOS_POR_ITERACION
                + sum(t["segundos"] for t in timing.values()) + 120)
    print(f"[{dataset} · {name}] escala congelada {variant}; estimado: {estimate / 60:.0f} min", flush=True)
    start = time.perf_counter()

    model, items, factors, bank, out = fit(dataset, name, variant, gt["train"], tiles["train"], prueba)
    if name == "hsv" and not prueba:
        plot_inputs(items, factors).savefig(report / "entradas_gris_hsv.png", dpi=130, bbox_inches="tight")
    maps = out / "mapas_valid"
    cost = cp.compute_maps(model, dataset, gt["valid"], tiles["valid"], variant, maps)
    print(f"mapas de valid: {cost['segundos_por_foto']:.2f} s por foto", flush=True)

    scores = cp.tile_scores(tiles["valid"], {"congelada": frozen_maps, name: maps}, {})
    labels, groups = scores.defecto.to_numpy(), scores.image_id.to_numpy()
    auroc = {}
    for column in ("congelada", name):
        within, within_ci, photos = cp.within_photo(scores, column)
        auroc[column] = {"AUROC_tile": ab.patch_auroc(labels, scores[column]),
                         "ic95_AUROC_tile": ab.grouped_bootstrap_auroc(labels, scores[column].to_numpy(), groups,
                                                                       seed=cp.SEED),
                         "AUROC_dentro_de_foto": within, "ic95_dentro_de_foto": within_ci,
                         "fotos_con_ambas_clases": photos}
    if not prueba:  # los mapas congelados reproducen el AUROC de configuracion_congelada.json
        assert abs(auroc["congelada"]["AUROC_tile"] - config["valid"]["AUROC_tile"][f"PatchCore {variant}"]) < 1e-6
    diff, diff_ci = cp.paired_difference(scores, name, "congelada")
    clear = bool(diff_ci[0] > 0)
    print(f"AUROC por tile: congelada {auroc['congelada']['AUROC_tile']:.3f}, {name} {auroc[name]['AUROC_tile']:.3f};"
          f" diferencia {diff:+.3f} ({diff_ci[0]:+.3f} a {diff_ci[1]:+.3f}); mejora clara: {clear}", flush=True)

    disc = cp.synthetic_defect_control(model, dataset, gt["valid"], scores, variant,
                                       n=min(60, int((scores.defecto == 0).sum())))
    boxes = cp.box_percentiles(dataset, gt["valid"], maps)
    frozen_controls = json.loads((cp.REPORTS / dataset / "controles_valid.json").read_text())
    print(f"disco: AUROC {disc['AUROC_con_vs_sin']:.3f}; percentil mediano en las cajas:",
          boxes["50%"].round(0).to_dict(), flush=True)

    detection = None
    if clear:
        tau, scale, table = cp.choose_tau(gt["valid"], maps)
        predictions = cp.patchcore_predictions(gt["valid"], maps, tau, scale)
        threshold = de.best_f1_threshold(gt["valid"], predictions)
        detection = {"tau": tau, "tau_candidatos": table, **cp.detection_metrics(gt["valid"], predictions, threshold)}
        print(f"mAP@0.5 en valid: {detection['mAP@0.5']:.4f}", flush=True)

    result = {
        "experimento": "E5 · sugerencias del tutor (exploratorio, sólo valid)", "dataset": dataset,
        "sugerencia": name, "cambio": DESCRIPCION[name], "escala_congelada": variant, "modo_prueba": prueba,
        "presupuesto": PRESUPUESTO, "banco": bank,
        "tiles_evaluados": scores.defecto.value_counts().rename({0: "sanos", 1: "con_defecto"}).to_dict(),
        "auroc_por_tile": auroc,
        "diferencia_sugerencia_menos_congelada": {"valor": diff, "ic95": diff_ci},
        "criterio_mejora_clara": CRITERIO_MEJORA, "mejora_clara": clear,
        "disco_sintetico": {"sugerencia": disc, "congelada": frozen_controls[f"disco_{variant}"]},
        "percentil_cajas": {"sugerencia": boxes.reset_index().to_dict(orient="records"),
                            "congelada": frozen_controls[f"percentil_cajas_{variant}"]},
        "deteccion": detection if clear else "no calculada: la mejora por tile no es clara",
        "costo": {"minutos_estimados": round(estimate / 60, 1),
                  "minutos_reales": round((time.perf_counter() - start) / 60, 1), "mapas_valid": cost},
    }
    path = report / f"{name}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                               default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"[{dataset} · {name}] listo en {result['costo']['minutos_reales']:.0f} min -> {path.relative_to(ROOT)}",
          flush=True)


def medians(dataset):
    """Puntaje mediano por tile de los sanos y de los con defecto, y cuánto sube el máximo con el disco, en la
    congelada y en cada sugerencia. Responde si los normales quedan más cerca del banco y si los defectos se
    siguen distinguiendo. Usa los mapas y JSON ya calculados; escribe puntaje_mediano.json."""
    variant = json.loads((cp.REPORTS / dataset / "configuracion_congelada.json").read_text())["congelado"]["variante"]
    gt = cp.ground_truth(dataset, "valid")
    maps = {"congelada": cp.RESULTS / dataset / variant / "mapas_valid",
            **{n: cp.RESULTS / dataset / f"{variant}_{n}" / "mapas_valid" for n in SUGERENCIAS}}
    scores = cp.tile_scores(cp.index_tiles(dataset, "valid", gt), maps, {})
    report = cp.REPORTS / dataset / SALIDA
    discs = {n: json.loads((report / f"{n}.json").read_text())["disco_sintetico"] for n in SUGERENCIAS}
    discs = {"congelada": discs[SUGERENCIAS[0]]["congelada"], **{n: d["sugerencia"] for n, d in discs.items()}}
    result = {}
    for name in maps:
        healthy, defect = (float(scores[scores.defecto == k][name].median()) for k in (0, 1))
        result[name] = {"sanos": healthy, "con_defecto": defect, "con_defecto_menos_sanos": defect - healthy,
                        "disco_con_menos_sin": discs[name]["maximo_con_disco"] - discs[name]["maximo_sin_disco"]}
    (report / "puntaje_mediano.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    for name, r in result.items():
        print(name, {k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E5 · sugerencias del tutor para PatchCore (sólo valid)")
    parser.add_argument("dataset", choices=["spots", "holes", "verificar"])
    parser.add_argument("sugerencia", nargs="?", choices=[*SUGERENCIAS, "medianas"])
    parser.add_argument("--prueba", action="store_true", help="pocas fotos y banco chico, para probar el pipeline")
    args = parser.parse_args()
    if args.dataset == "verificar":
        verificar()
    elif args.sugerencia == "medianas":
        medians(args.dataset)
    else:
        run(args.dataset, args.sugerencia, args.prueba)

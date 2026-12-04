"""E7: alerta «posible defecto: revisar imagen» en CISUTAC, a partir de predicciones ya guardadas.

No entrena ni vuelve a inferir. Lee las corridas del bloque A en reports/cisutac/predicciones_bloque_a/
(predicciones.json sin filtrar y metricas.json con el umbral elegido en valid) y, para cada imagen:

- alerta: alguna predicción con confianza >= umbral de la corrida;
- defecto encontrado: alguna de esas predicciones tiene IoU >= 0,1 con una caja anotada (y, como
  referencia, IoU >= 0,5);
- marcas sin defecto: predicciones >= umbral que no tocan ninguna caja (IoU < 0,1 con todas).

Las reglas están fijadas en el E7 de reports/protocolo_experimental.md. Escribe en --salida:
alertas_por_imagen.csv, resumen.csv, por_tamano.csv, curva_valid.png y ejemplos_valid.jpg.

Ejemplo (desde la raíz del repo, con CISUTAC en data/ o en REWEAR_DATA_DIR):
  python scripts/alerta_por_imagen.py
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cisutac_baseline as cb  # noqa: E402
from detection_eval import xywh_to_xyxy  # noqa: E402
from eda_utils import box_iou  # noqa: E402

PREDICCIONES = ROOT / "reports" / "cisutac" / "predicciones_bloque_a"
CORRIDAS = [  # (variante, carpeta); A3 es la elegida en valid en el notebook 02, A0 la referencia
    ("A3", "holes/holes_A3_tiles640_neg1__valid_tiles640_o20"),
    ("A0", "holes/holes_A0_completa640__valid_completa640"),
    ("A3", "spots/spots_A3_tiles640_neg0__valid_tiles640_o20"),
    ("A0", "spots/spots_A0_completa640__valid_completa640"),
    ("A3", "spots/spots_A3_tiles640_neg0__test_tiles640_o20"),
    ("A0", "spots/spots_A0_completa640__test_completa640"),
]
IOU_TOCA, IOU_ESTRICTO = 0.1, 0.5
GRUPOS_TAMANO = ((0, 16, "< 16 px"), (16, 32, "16–32 px"), (32, float("inf"), "> 32 px"))
N_BOOTSTRAP, SEMILLA = 1000, 0


def grupo_tamano(lado):
    return next(nombre for desde, hasta, nombre in GRUPOS_TAMANO if desde <= lado < hasta)


def filas_por_imagen(gt, predicciones, umbral):
    """Una fila por imagen con su alerta, si encontró el defecto y cuántas marcas no tocan ninguno."""
    cajas, preds = {}, {}
    for a in gt["annotations"]:
        cajas.setdefault(a["image_id"], []).append(a)
    for p in predicciones:
        preds.setdefault(p["image_id"], []).append(p)
    filas = []
    for imagen in gt["images"]:
        reales = [xywh_to_xyxy(a["bbox"]) for a in cajas.get(imagen["id"], [])]
        todas = preds.get(imagen["id"], [])
        sobre = [p for p in todas if p["score"] >= umbral]
        mejor_iou = [max((box_iou(xywh_to_xyxy(p["bbox"]), r) for r in reales), default=0.0) for p in sobre]
        lado_max = max((a["area"] ** 0.5 for a in cajas.get(imagen["id"], [])), default=0.0)
        filas.append({
            "image_id": imagen["id"],
            "archivo": imagen["file_name"],
            "defectos": len(reales),
            "lado_max_px": round(lado_max, 1),
            "grupo_tamano": grupo_tamano(lado_max),
            "conf_max": round(max((p["score"] for p in todas), default=0.0), 4),
            "alerta": int(bool(sobre)),
            "encontrado_iou01": int(any(i >= IOU_TOCA for i in mejor_iou)),
            "encontrado_iou05": int(any(i >= IOU_ESTRICTO for i in mejor_iou)),
            "marcas_sobre_umbral": len(sobre),
            "marcas_sin_defecto": sum(i < IOU_TOCA for i in mejor_iou),
        })
    return filas


def proporcion_con_ic(valores, rng):
    """Proporción y su IC 95 % por bootstrap de imágenes."""
    n = len(valores)
    if not n:
        return None, None, None
    medias = sorted(sum(rng.choices(valores, k=n)) / n for _ in range(N_BOOTSTRAP))
    return sum(valores) / n, medias[int(0.025 * N_BOOTSTRAP)], medias[int(0.975 * N_BOOTSTRAP) - 1]


def mediana(valores):
    v = sorted(valores)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2 if v else None


def resumir(filas, rng):
    resumen = {"imagenes": len(filas)}
    for clave, nombre in (("alerta", "alerta"), ("encontrado_iou01", "encontrado_iou01"),
                          ("encontrado_iou05", "encontrado_iou05")):
        p, lo, hi = proporcion_con_ic([f[clave] for f in filas], rng)
        resumen.update({nombre: p, f"{nombre}_ic_inf": lo, f"{nombre}_ic_sup": hi})
    resumen["mediana_marcas_sobre_umbral"] = mediana([f["marcas_sobre_umbral"] for f in filas])
    resumen["mediana_marcas_sin_defecto"] = mediana([f["marcas_sin_defecto"] for f in filas])
    resumen["imagenes_con_marcas_sin_defecto"] = sum(f["marcas_sin_defecto"] > 0 for f in filas) / len(filas)
    return resumen


def curva(gt, predicciones, umbrales):
    """Proporción de imágenes con alerta y con defecto encontrado (IoU 0,1) para cada umbral."""
    salida = []
    for u in umbrales:
        filas = filas_por_imagen(gt, predicciones, u)
        salida.append((u, sum(f["alerta"] for f in filas) / len(filas),
                       sum(f["encontrado_iou01"] for f in filas) / len(filas)))
    return salida


def guardar_csv(path, filas):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0]))
        writer.writeheader()
        writer.writerows(filas)


def figura_curva(curvas, path):
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, len(curvas), figsize=(5.2 * len(curvas), 3.8), squeeze=False)
    for ax, (titulo, umbral, puntos_a3, puntos_a0) in zip(ejes[0], curvas):
        for puntos, variante, estilo in ((puntos_a3, "A3 (tiles)", "-"), (puntos_a0, "A0 (foto a 640)", "--")):
            u = [p[0] for p in puntos]
            ax.plot(u, [p[1] for p in puntos], estilo, color="#888888", label=f"{variante}: alerta")
            ax.plot(u, [p[2] for p in puntos], estilo, color="#1f5fa8", label=f"{variante}: defecto encontrado")
        ax.axvline(umbral, color="#c0392b", lw=1, label=f"umbral de la A3 en valid ({umbral:.2f})")
        ax.set(title=titulo, xlabel="umbral de confianza τ", ylabel="proporción de imágenes", ylim=(0, 1.02))
        ax.grid(alpha=0.3)
    ejes[0][0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figura_ejemplos(casos, path, lado=300):
    """Recortes alrededor de un defecto (el más grande de los encontrados, o el más grande si no se encontró
    ninguno): cajas anotadas en verde, predicciones >= umbral en rojo."""
    from PIL import Image, ImageDraw

    hoja = Image.new("RGB", (lado * 4, (lado + 22) * len(casos)), "white")
    dibujo_hoja = ImageDraw.Draw(hoja)
    for fila, (titulo, dataset, gt, predicciones, umbral, imagenes) in enumerate(casos):
        y0 = fila * (lado + 22)
        dibujo_hoja.text((4, y0 + 4), titulo, fill="black")
        for col, image_id in enumerate(imagenes[:4]):
            imagen = next(i for i in gt["images"] if i["id"] == image_id)
            cajas = [a["bbox"] for a in gt["annotations"] if a["image_id"] == image_id]
            marcas = [xywh_to_xyxy(p["bbox"]) for p in predicciones
                      if p["image_id"] == image_id and p["score"] >= umbral]
            tocadas = [b for b in cajas if any(box_iou(m, xywh_to_xyxy(b)) >= IOU_TOCA for m in marcas)]
            grande = max(tocadas or cajas, key=lambda b: b[2] * b[3])  # centra en un defecto encontrado
            cx, cy = grande[0] + grande[2] / 2, grande[1] + grande[3] / 2
            medio = max(160, 2 * max(grande[2], grande[3]))
            caja_recorte = (cx - medio, cy - medio, cx + medio, cy + medio)
            with Image.open(cb.original_dir(dataset) / imagen["file_name"]) as original:
                recorte = original.convert("RGB").crop(caja_recorte)
            escala = lado / recorte.width
            recorte = recorte.resize((lado, lado))
            lapiz = ImageDraw.Draw(recorte)

            def a_recorte(b):
                x1, y1, x2, y2 = xywh_to_xyxy(b)
                return [(x1 - caja_recorte[0]) * escala, (y1 - caja_recorte[1]) * escala,
                        (x2 - caja_recorte[0]) * escala, (y2 - caja_recorte[1]) * escala]

            for b in cajas:
                lapiz.rectangle(a_recorte(b), outline=(0, 200, 0), width=3)
            for p in predicciones:
                if p["image_id"] == image_id and p["score"] >= umbral:
                    lapiz.rectangle(a_recorte(p["bbox"]), outline=(220, 30, 30), width=2)
            hoja.paste(recorte, (col * lado, y0 + 22))
    hoja.save(path, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--salida", type=Path, default=ROOT / "reports" / "cisutac" / "alerta_por_imagen")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    por_imagen, resumen, por_tamano, datos = [], [], [], {}
    for variante, carpeta in CORRIDAS:
        metricas = json.loads((PREDICCIONES / carpeta / "metricas.json").read_text(encoding="utf-8"))
        predicciones = json.loads((PREDICCIONES / carpeta / "predicciones.json").read_text(encoding="utf-8"))
        dataset, split, umbral = metricas["dataset"], metricas["split"], metricas["umbral_confianza"]
        gt = cb.load_ground_truth(dataset, split)
        assert len(gt["images"]) == metricas["imagenes"], f"{carpeta}: no coincide la cantidad de imágenes"
        filas = filas_por_imagen(gt, predicciones, umbral)
        datos[(dataset, split, variante)] = (gt, predicciones, umbral, filas)
        base = {"dataset": dataset, "split": split, "variante": variante, "corrida": Path(carpeta).name,
                "umbral": umbral}
        por_imagen += [{**base, **f} for f in filas]
        resumen.append({**base, **resumir(filas, random.Random(SEMILLA))})
        for _, _, grupo in GRUPOS_TAMANO:
            del_grupo = [f for f in filas if f["grupo_tamano"] == grupo]
            if del_grupo:
                p, lo, hi = proporcion_con_ic([f["encontrado_iou01"] for f in del_grupo], random.Random(SEMILLA))
                por_tamano.append({**base, "grupo_tamano": grupo, "imagenes": len(del_grupo),
                                   "encontrado_iou01": p, "ic_inf": lo, "ic_sup": hi})

    guardar_csv(args.salida / "alertas_por_imagen.csv", por_imagen)
    guardar_csv(args.salida / "resumen.csv", [{k: round(v, 3) if isinstance(v, float) else v
                                               for k, v in r.items()} for r in resumen])
    guardar_csv(args.salida / "por_tamano.csv", [{k: round(v, 3) if isinstance(v, float) else v
                                                  for k, v in r.items()} for r in por_tamano])

    umbrales = [k / 100 for k in range(0, 100, 2)]
    curvas = []
    for dataset in ("holes", "spots"):
        gt3, pred3, u3, _ = datos[(dataset, "valid", "A3")]
        gt0, pred0, _, _ = datos[(dataset, "valid", "A0")]
        curvas.append((f"CISUTAC {dataset.capitalize()} · valid", u3, curva(gt3, pred3, umbrales),
                       curva(gt0, pred0, umbrales)))
    figura_curva(curvas, args.salida / "curva_valid.png")

    casos = []
    for dataset in ("holes", "spots"):
        gt, pred, umbral, filas = datos[(dataset, "valid", "A3")]
        rng = random.Random(SEMILLA)
        for encontrado, texto in ((1, "defecto encontrado"), (0, "defecto no encontrado")):
            ids = [f["image_id"] for f in filas if f["encontrado_iou01"] == encontrado]
            rng.shuffle(ids)
            casos.append((f"{dataset.capitalize()} · valid · A3 · {texto} (verde: anotado; rojo: alerta)",
                          dataset, gt, pred, umbral, ids))
    figura_ejemplos(casos, args.salida / "ejemplos_valid.jpg")

    for r in resumen:
        print(f"{r['dataset']:5} {r['split']:5} {r['variante']}  τ={r['umbral']:.2f}  n={r['imagenes']:2}  "
              f"alerta={r['alerta']:.2f}  encontrado@0,1={r['encontrado_iou01']:.2f} "
              f"({r['encontrado_iou01_ic_inf']:.2f}–{r['encontrado_iou01_ic_sup']:.2f})  "
              f"@0,5={r['encontrado_iou05']:.2f}  marcas sin defecto (mediana)={r['mediana_marcas_sin_defecto']}")


if __name__ == "__main__":
    main()

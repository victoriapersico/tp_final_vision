"""Junta en una tabla las métricas de todos los experimentos (E1–E7) y la escribe en reports/.

Sólo lee archivos versionados en el repositorio (no hace falta tener datos ni GPU):

- E1 (CISUTAC, detección con cajas): los metricas.json de reports/cisutac/predicciones_bloque_a/. La A3 de
  Holes con presupuesto extendido no tiene metricas.json: se lee de la salida del notebook ejecutado 02b.
- E2 (RAW-FABRID, anomalías): tablas de salida del notebook ejecutado 03 y la diferencia pareada escrita en
  el texto de sus conclusiones.
- E3 (FabriD v3, segmentación vs. anomalías): reports/fabrid/04_validacion_v3.json (valid) y las tablas de
  salida del notebook ejecutado 04b (test).
- E1 con YOLO26n y tres semillas (notebook 02c): reports/cisutac/semillas/<dataset>_resumen.csv (media) y
  <dataset>_por_semilla.csv (controles).
- Mejoras sobre la A3 de Holes (sólo valid, YOLO26n, semilla 0): salidas del notebook ejecutado 02d,
  reports/cisutac/mineria_fotos/holes/ (02f) y reports/cisutac/verificador/holes/ (E6).
- E5 (PatchCore vs. YOLO por tiles en CISUTAC): reports/cisutac/patchcore_vs_yolo/<dataset>/resultados_*.json.
- E7 (alerta por imagen en CISUTAC): reports/cisutac/alerta_por_imagen/resumen.csv.
- Resultados que todavía no existen (modelo final y test de Holes, E4, E7 en FabriD): lista PENDIENTES.

Las celdas de los notebooks se buscan por su código, no por su número. Antes de escribir se controlan
conteos, umbrales y coherencia entre fuentes; si algo no coincide, el script se detiene y dice qué falló.

Escribe reports/tabla_comparativa.csv (una fila por modelo, variante y split) y reports/tabla_comparativa.md
(una sección por experimento). Sólo se comparan filas del mismo `grupo_comparacion` (experimento y split).

Uso:
  python scripts/generate_comparison_table.py
"""

from __future__ import annotations

import csv
import json
import math
import re
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PREDICCIONES_CISUTAC = REPORTS / "cisutac" / "predicciones_bloque_a"
EJECUTADOS = ROOT / "notebooks" / "ejecutados"
NB_02B = EJECUTADOS / "02b_ejecutado_a3_extendida_holes.ipynb"
NB_03 = EJECUTADOS / "03_anomalias_raw_fabrid_resultados.ipynb"
NB_04B = EJECUTADOS / "04b_ejecutado_test_fabrid.ipynb"
JSON_04 = REPORTS / "fabrid" / "04_validacion_v3.json"
NB_02D = EJECUTADOS / "02d_mejora_a3_cisutac_ejecutado_holes.ipynb"
SEMILLAS = REPORTS / "cisutac" / "semillas"
MINERIA_02F = REPORTS / "cisutac" / "mineria_fotos" / "holes"
VERIFICADOR = REPORTS / "cisutac" / "verificador" / "holes"
E5 = REPORTS / "cisutac" / "patchcore_vs_yolo"
E7 = REPORTS / "cisutac" / "alerta_por_imagen" / "resumen.csv"
SALIDA_CSV = REPORTS / "tabla_comparativa.csv"
SALIDA_MD = REPORTS / "tabla_comparativa.md"

COLUMNAS = [
    "experimento", "dataset", "tarea", "paradigma", "modelo", "variante_id", "variante", "corrida", "split",
    "estado", "fue_a_test", "grupo_comparacion", "unidad_evaluacion", "n_evaluadas",
    # Detección con cajas (E1, E4): precisión, recall y F1 por caja con IoU ≥ 0,5 y umbral elegido en valid.
    "map50", "map50_95", "ap_small", "precision_caja", "recall_caja", "recall_caja_ic95_inf",
    "recall_caja_ic95_sup", "f1_caja", "f1_caja_ic95_inf", "f1_caja_ic95_sup", "umbral_confianza",
    "tiles_por_captura",
    # Anomalías y segmentación (E2, E3): precisión, recall y F1 por patch con umbral elegido en valid.
    "auroc_patch", "auroc_patch_ic95_inf", "auroc_patch_ic95_sup", "auroc_imagen", "auroc_imagen_ic95_inf",
    "auroc_imagen_ic95_sup", "auroc_pixel", "aupro_0.3", "precision_patch", "recall_patch", "f1_patch",
    "dice_micro", "iou_micro",
    # E5: AUROC por tile calculado dentro de cada foto. E7: proporción de imágenes con alerta y con el defecto
    # encontrado (alguna predicción sobre el umbral con IoU >= 0,1 con una caja anotada).
    "auroc_dentro_foto", "imagenes_con_alerta", "imagenes_defecto_encontrado",
    "imagenes_defecto_encontrado_ic95_inf", "imagenes_defecto_encontrado_ic95_sup",
    "segundos_por_unidad", "fuente", "nota",
]

UNIDAD_CAJA = "caja (IoU ≥ 0,5) en la captura original"
DATASET_E1 = {"holes": "CISUTAC Holes", "spots": "CISUTAC Spots"}
EXPERIMENTO_E1 = {"holes": "E1-H", "spots": "E1-S"}
# Capturas originales por split según reports/protocolo_experimental.md (Holes test todavía no evaluado).
CAPTURAS_E1 = {("holes", "valid"): 43, ("spots", "valid"): 59, ("spots", "test"): 66}

# (entrenamiento, inferencia) → (ID, descripción). A2 reutiliza el modelo de A0 con tiles sólo en inferencia.
VARIANTES_E1 = {
    ("A0_completa640", "completa640"): ("A0", "Foto completa 640"),
    ("A1_completa1280", "completa1280"): ("A1", "Foto completa 1280"),
    ("A0_completa640", "tiles640_o20"): ("A2", "Modelo A0 + tiles 640 en inferencia"),
    ("A0_completa640", "tiles640_o20+completa"): ("A2", "Modelo A0 + tiles 640 y foto completa en inferencia"),
    ("A3_tiles640_neg1", "tiles640_o20"): ("A3", "Tiles 640, 1 negativo por positivo"),
    ("A3_tiles640_neg1", "tiles640_o20+completa"): ("A3", "Tiles 640 neg1 + foto completa en inferencia"),
    ("A3_tiles640_neg0", "tiles640_o20"): ("A3-abl", "Tiles 640, sin negativos"),
    ("A3_tiles640_neg3", "tiles640_o20"): ("A3-abl", "Tiles 640, 3 negativos por positivo"),
    ("A3_tiles1024_neg1", "tiles1024_o20"): ("A3-abl", "Tiles 1024, 1 negativo por positivo"),
    ("A3_tiles640_neg1_ext100", "tiles640_o20"): ("A3-abl", "Tiles 640 neg1, presupuesto extendido a 100 épocas"),
}

# Corrida del notebook 03 → (ID, modelo, descripción). Configuración base de las celdas de parámetros.
VARIANTES_E2 = {
    "B0_estadistica_local": ("B0", "Estadística local", "clásico, media y desvío en ventana 15×15"),
    "B1_padim_resnet18": ("B1", "PaDiM", "ResNet18, 100 canales"),
    "B2_patchcore_resnet18_c0.01": ("B2", "PatchCore", "base: ResNet18, coreset 1 %, 256 px, 500 normales"),
    "B2_patchcore_wide_resnet50_2_c0.01": ("B2-abl", "PatchCore", "base con WideResNet50"),
    "B2_patchcore_resnet18_c0.1": ("B2-abl", "PatchCore", "base con coreset 10 %"),
    "B2_patchcore_resnet18_c0.01_n100": ("B2-abl", "PatchCore", "base con 100 normales"),
    "B2_patchcore_resnet18_c0.01_n2000": ("B2-abl", "PatchCore", "base con 2000 normales"),
    "B2_patchcore_resnet18_c0.01_r128": ("B2-abl", "PatchCore", "base con patches reducidos a 128 px"),
}

_E1_H = {"experimento": "E1-H", "dataset": "CISUTAC Holes", "tarea": "detección con cajas",
         "paradigma": "supervisado", "unidad_evaluacion": UNIDAD_CAJA}
PENDIENTES = [
    {**_E1_H, "modelo": "YOLO26n, modelo final", "variante_id": "A3",
     "variante": "Elegida en el issue #7, con selección de checkpoint según el diagnóstico del issue #5",
     "split": "test", "nota": ["Falta cerrar el issue #7."]},
    {"experimento": "E5 Holes", "dataset": "CISUTAC Holes", "tarea": "anomalías por tile vs. detección",
     "paradigma": "anomalías", "modelo": "PatchCore", "variante_id": "", "variante": "PatchCore x1",
     "split": "test", "unidad_evaluacion": "tile de 256 px", "nota": ["Test de Holes cerrado hasta el issue #7."]},
    {"experimento": "E7", "dataset": "FabriD v3", "tarea": "alerta por imagen", "paradigma": "supervisado y anomalías",
     "modelo": "YOLO11n-seg y PatchCore de E3", "variante_id": "", "variante": "Umbral de valid del E3",
     "split": "test", "unidad_evaluacion": "imagen",
     "nota": ["Faltan los puntajes y máscaras por imagen del 04b (están en Kaggle)."]},
    {"experimento": "E4", "dataset": "FabriD v3 → CISUTAC (test congelado)", "tarea": "detección con cajas",
     "paradigma": "supervisado", "modelo": "YOLO11n-seg de E3", "variante_id": "",
     "variante": "Transferencia sin ajuste, máscaras convertidas a cajas: hole → agujero, stain → mancha",
     "split": "test", "unidad_evaluacion": UNIDAD_CAJA, "nota": ["Falta el best.pt del E3."]},
]

CONTROLES = []      # mensajes de los controles aprobados, para mostrarlos al final
DETALLES = {}       # grupo_comparacion → tamaño del conjunto evaluado, para el markdown
DIFERENCIAS = {}    # experimento → texto de la diferencia pareada en test


def exigir(condicion, mensaje):
    if not condicion:
        raise SystemExit(f"ERROR: {mensaje}")


def control(condicion, mensaje):
    exigir(condicion, f"control fallido: {mensaje}")
    CONTROLES.append(mensaje)


def fila(valores):
    exigir(set(valores) <= set(COLUMNAS), f"columnas desconocidas: {set(valores) - set(COLUMNAS)}")
    resultado = {c: valores.get(c) for c in COLUMNAS}
    resultado["nota"] = list(valores.get("nota") or [])
    resultado["grupo_comparacion"] = f"{resultado['experimento']}/{resultado['split']}"
    return resultado


# ---------------------------------------------------------------------------------------------------------
# Lectura de notebooks ejecutados

class _LectorTabla(HTMLParser):
    """Filas de una tabla HTML como listas de textos (th y td)."""

    def __init__(self):
        super().__init__()
        self.filas, self._fila, self._celda = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._fila = []
        elif tag in ("th", "td") and self._fila is not None:
            self._celda = ""

    def handle_data(self, data):
        if self._celda is not None:
            self._celda += data

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self._celda is not None:
            self._fila.append(self._celda.strip())
            self._celda = None
        elif tag == "tr" and self._fila is not None:
            self.filas.append(self._fila)
            self._fila = None


def leer_tabla_html(html):
    """DataFrame de pandas mostrado en un notebook → {índice: {columna: texto}}."""
    lector = _LectorTabla()
    lector.feed(html)
    columnas = lector.filas[0][1:]
    # La fila con el nombre del índice (p. ej. "corrida") tiene todas las celdas vacías y se descarta.
    datos = [f for f in lector.filas[1:] if len(f) == len(columnas) + 1 and any(f[1:])]
    return {f[0]: dict(zip(columnas, f[1:])) for f in datos}


@lru_cache(maxsize=None)
def _celdas(notebook):
    exigir(notebook.is_file(), f"no existe {notebook.relative_to(ROOT)}")
    return json.loads(notebook.read_text(encoding="utf-8"))["cells"]


def buscar_celda(notebook, fragmento):
    """(número, celda) de la única celda del notebook cuyo texto contiene `fragmento`."""
    encontradas = [(i, c) for i, c in enumerate(_celdas(notebook)) if fragmento in "".join(c["source"])]
    exigir(len(encontradas) == 1,
           f"{notebook.name}: se esperaba una celda con «{fragmento}» y hay {len(encontradas)}")
    return encontradas[0]


def tablas_html(celda):
    return [leer_tabla_html("".join(o["data"]["text/html"])) for o in celda.get("outputs", [])
            if o["output_type"] in ("display_data", "execute_result") and "text/html" in o["data"]]


def texto_impreso(celda):
    return "".join("".join(o["text"]) for o in celda.get("outputs", []) if o["output_type"] == "stream")


def fuente_notebook(notebook, numero):
    return f"{notebook.relative_to(ROOT).as_posix()}, celda {numero}"


def numero(texto):
    return None if texto in ("", "NaN", "None") else float(texto)


def con_intervalo(texto):
    """'0.868 (0.824–0.908)' → (0.868, 0.824, 0.908)."""
    m = re.fullmatch(r"([\d.]+) \(([\d.]+)–([\d.]+)\)", texto)
    exigir(m is not None, f"valor con intervalo inesperado: {texto!r}")
    return tuple(float(x) for x in m.groups())


# ---------------------------------------------------------------------------------------------------------
# E1 — CISUTAC

def partes_corrida(corrida):
    """'spots_A3_tiles640_neg0__test_tiles640_o20' → ('spots', 'A3_tiles640_neg0', 'test', 'tiles640_o20')."""
    dataset, resto = corrida.split("_", 1)
    entrenamiento, evaluacion = resto.split("__")
    split, inferencia = evaluacion.split("_", 1)
    return dataset, entrenamiento, split, inferencia


def fila_e1(m, fuente, nota=()):
    dataset, entrenamiento, split, inferencia = partes_corrida(m["corrida"])
    exigir((entrenamiento, inferencia) in VARIANTES_E1, f"variante de E1 sin descripción: {m['corrida']}")
    variante_id, descripcion = VARIANTES_E1[(entrenamiento, inferencia)]
    ic_recall = m["ic95_recall"] or (None, None)
    ic_f1 = m["ic95_f1"] or (None, None)
    return fila({
        "experimento": EXPERIMENTO_E1[dataset], "dataset": DATASET_E1[dataset], "tarea": "detección con cajas",
        "paradigma": "supervisado", "modelo": "YOLO11n", "variante_id": variante_id, "variante": descripcion,
        "corrida": m["corrida"], "split": split, "estado": "evaluado", "unidad_evaluacion": UNIDAD_CAJA,
        "n_evaluadas": m["imagenes"], "map50": m["mAP@0.5"], "map50_95": m["mAP@0.5:0.95"],
        "ap_small": m["AP_small"], "precision_caja": m["precision"], "recall_caja": m["recall"],
        "recall_caja_ic95_inf": ic_recall[0], "recall_caja_ic95_sup": ic_recall[1], "f1_caja": m["f1"],
        "f1_caja_ic95_inf": ic_f1[0], "f1_caja_ic95_sup": ic_f1[1], "umbral_confianza": m["umbral_confianza"],
        "tiles_por_captura": m["tiles_por_imagen"], "segundos_por_unidad": m["segundos_por_imagen"],
        "fuente": fuente, "nota": list(nota),
    })


def cargar_e1():
    archivos = sorted(PREDICCIONES_CISUTAC.glob("*/*/metricas.json"))
    exigir(archivos, f"no hay metricas.json en {PREDICCIONES_CISUTAC.relative_to(ROOT)}")
    metricas = [json.loads(a.read_text(encoding="utf-8")) for a in archivos]
    control(len({frozenset(m) for m in metricas}) == 1,
            f"E1: los {len(archivos)} metricas.json tienen las mismas claves")
    for archivo, m in zip(archivos, metricas):
        dataset, _, split, _ = partes_corrida(m["corrida"])
        exigir(m["corrida"] == archivo.parent.name and (dataset, split) == (m["dataset"], m["split"]),
               f"nombre de carpeta y contenido no coinciden en {archivo.relative_to(ROOT)}")

    control(not any(m["dataset"] == "holes" and m["split"] == "test" for m in metricas),
            "E1-H: no hay corridas de test de Holes en el repo (las filas pendientes siguen vigentes)")
    for (dataset, split), capturas in CAPTURAS_E1.items():
        grupo = [m for m in metricas if (m["dataset"], m["split"]) == (dataset, split)]
        cajas = {m["cajas_reales"] for m in grupo}
        control(grupo and {m["imagenes"] for m in grupo} == {capturas} and len(cajas) == 1,
                f"E1 {dataset} {split}: las {len(grupo)} corridas evalúan {capturas} capturas y "
                f"{min(cajas)} cajas reales")
        DETALLES[f"{EXPERIMENTO_E1[dataset]}/{split}"] = f"{capturas} capturas originales, {min(cajas)} cajas reales"

    por_clave = {partes_corrida(m["corrida"]): m for m in metricas}
    for (dataset, entrenamiento, split, inferencia), m in por_clave.items():
        if split != "test":
            continue
        valid = por_clave.get((dataset, entrenamiento, "valid", inferencia))
        control(valid is not None and valid["pesos"] == m["pesos"]
                and valid["umbral_confianza"] == m["umbral_confianza"],
                f"E1 {m['corrida']}: mismos pesos y umbral de confianza ({m['umbral_confianza']}) que en valid")

    filas = []
    for archivo, m in sorted(zip(archivos, metricas), key=lambda par: par[1]["corrida"]):
        nota = ["Umbral de confianza fijado en valid."] if m["split"] == "test" else []
        filas.append(fila_e1(m, archivo.relative_to(ROOT).as_posix(), nota))
    filas.append(cargar_e1_extendida(next(m for m in metricas if m["corrida"] ==
                                          "holes_A0_completa640__valid_completa640")))

    evaluadas_test = {(f["experimento"], partes_corrida(f["corrida"])[1], partes_corrida(f["corrida"])[3])
                      for f in filas if f["split"] == "test"}
    for f in filas:
        if f["split"] != "valid":
            continue
        _, entrenamiento, _, inferencia = partes_corrida(f["corrida"])
        if (f["experimento"], entrenamiento, inferencia) in evaluadas_test:
            f["fue_a_test"] = "sí"
        elif f["experimento"] == "E1-H" and f["variante_id"] == "A0":
            f["fue_a_test"] = "pendiente"
        elif f["experimento"] == "E1-H" and f["variante_id"].startswith("A3"):
            f["fue_a_test"] = "a definir (issue #7)"
        else:
            f["fue_a_test"] = "no"
    return filas


def cargar_e1_extendida(referencia):
    """A3 de Holes con presupuesto extendido (notebook 02b): sólo valid, sin metricas.json en el repo."""
    numero_celda, celda = buscar_celda(NB_02B, "eval_ext = cb.evaluate(")
    tablas = tablas_html(celda)
    exigir(len(tablas) == 2, "02b: se esperaban la tabla de métricas y la de recall por tamaño")
    (corrida, t), = tablas[0].items()
    (_, por_tamano), = tablas[1].items()
    cajas = {k: int(v.split("/")[1]) for k, v in por_tamano.items()}
    cajas_ref = {k: int(v.split("/")[1]) for k, v in referencia["encontrados_por_tamano"].items()}
    control(cajas == cajas_ref,
            f"E1-H A3 extendida (02b): mismas cajas reales por tamaño que las demás corridas de Holes valid "
            f"({sum(cajas.values())})")
    recall, lo, hi = con_intervalo(t["recall (IC 95 %)"])
    m = {"corrida": corrida, "imagenes": referencia["imagenes"], "mAP@0.5": numero(t["mAP@0.5"]),
         "mAP@0.5:0.95": numero(t["mAP@0.5:0.95"]), "AP_small": numero(t["AP_small"]),
         "precision": numero(t["precision"]), "recall": recall, "ic95_recall": (lo, hi), "f1": numero(t["f1"]),
         "ic95_f1": None, "umbral_confianza": numero(t["umbral_confianza"]),
         "tiles_por_imagen": numero(t["tiles_por_imagen"]), "segundos_por_imagen": numero(t["segundos_por_imagen"])}
    nota = ["Sin metricas.json en el repo; valores de la salida del notebook 02b, con 3 decimales y sin IC de F1."]
    return fila_e1(m, fuente_notebook(NB_02B, numero_celda), nota)


# ---------------------------------------------------------------------------------------------------------
# E2 — RAW-FABRID

def fila_e2(nombre, t, split, n_patches, fuente):
    variante_id, modelo, descripcion = VARIANTES_E2[nombre]
    auroc, lo, hi = con_intervalo(t["AUROC_patch (IC 95 %)"])
    return fila({
        "experimento": "E2", "dataset": "RAW-FABRID", "tarea": "anomalías", "paradigma": "anomalías",
        "modelo": modelo, "variante_id": variante_id, "variante": descripcion, "corrida": nombre, "split": split,
        "estado": "evaluado", "unidad_evaluacion": "patch 256 px y píxel", "n_evaluadas": n_patches,
        "auroc_patch": auroc, "auroc_patch_ic95_inf": lo, "auroc_patch_ic95_sup": hi,
        "auroc_pixel": numero(t["AUROC_pixel"]), "aupro_0.3": numero(t["AUPRO@0.3"]),
        "precision_patch": numero(t["precision"]), "recall_patch": numero(t["recall"]), "f1_patch": numero(t["f1"]),
        "segundos_por_unidad": numero(t["segundos_por_patch"]), "fuente": fuente,
        "nota": ["Valores con 3 decimales, como los muestra el notebook 03."],
    })


def cargar_e2():
    numero_celda, celda = buscar_celda(NB_03, "split_test_parents")
    (particiones,) = tablas_html(celda)
    conteo = {s: {k: int(v) for k, v in particiones[s].items()} for s in ("valid", "test")}
    control(sum(conteo[s]["normales"] for s in conteo) == 4969 and sum(conteo[s]["defectuosos"] for s in conteo) == 687,
            f"E2: valid ({conteo['valid']['patches']}) + test ({conteo['test']['patches']}) cubren los "
            f"4969 test/good + 687 test/defect del protocolo")
    for s, c in conteo.items():
        DETALLES[f"E2/{s}"] = f"{c['patches']} patches de {c['madres']} imágenes madre, {c['defectuosos']} defectuosos"

    numero_base, celda = buscar_celda(NB_03, 'base = ["B0_estadistica_local"')
    base = tablas_html(celda)[0]
    numero_abl, celda = buscar_celda(NB_03, "ABL_BACKBONE = ")
    ablaciones = tablas_html(celda)[0]
    b2 = "B2_patchcore_resnet18_c0.01"
    # Se compara por valor: pandas muestra 5120.0 o 5120 según haya NaN en la columna.
    como_valor = lambda t: {k: v if "(" in v else numero(v) for k, v in t.items()}
    control(como_valor(base[b2]) == como_valor(ablaciones[b2]),
            "E2: el PatchCore base es idéntico en la tabla base y en la de ablaciones")
    valid = {**base, **ablaciones}
    exigir(set(valid) == set(VARIANTES_E2), f"E2: variantes inesperadas en valid: {set(valid) ^ set(VARIANTES_E2)}")

    _, celda = buscar_celda(NB_03, "candidatas = ")
    elegida = re.search(r"Mejor PatchCore en valid: (\S+)", texto_impreso(celda)).group(1)
    patchcores = [n for n in valid if n.startswith("B2_")]
    control(elegida == max(patchcores, key=lambda n: con_intervalo(valid[n]["AUROC_patch (IC 95 %)"])[0]),
            f"E2: la PatchCore que fue a test ({elegida}) es la de mayor AUROC por patch en valid")
    numero_test, celda = buscar_celda(NB_03, "if EVALUAR_TEST:")
    test = tablas_html(celda)[0]
    control(set(test) == {"B0_estadistica_local", "B1_padim_resnet18", elegida},
            "E2: test evaluó sólo B0, B1 y la PatchCore elegida en valid")

    filas = []
    for nombre in VARIANTES_E2:
        numero_fuente = numero_base if nombre in base else numero_abl
        f = fila_e2(nombre, valid[nombre], "valid", conteo["valid"]["patches"], fuente_notebook(NB_03, numero_fuente))
        f["fue_a_test"] = "sí" if nombre in test else "no"
        if nombre == elegida:
            f["nota"].insert(0, "Elegida en valid por AUROC por patch.")
        filas.append(f)
    for nombre in VARIANTES_E2:
        if nombre in test:
            filas.append(fila_e2(nombre, test[nombre], "test", conteo["test"]["patches"],
                                 fuente_notebook(NB_03, numero_test)))

    # La diferencia pareada no es una salida de celda: está escrita en las conclusiones del notebook.
    _, celda = buscar_celda(NB_03, "bootstrap pareado por imagen madre")
    m = re.search(r"diferencia B2 − B1 con bootstrap pareado por imagen madre \(([^)]*)\): "
                  r"([+-]\d+,\d+); IC 95 % \[([+-]\d+,\d+), ([+-]\d+,\d+)\]", "".join(celda["source"]))
    exigir(m is not None, "E2: no se encontró la diferencia pareada B2 − B1 en las conclusiones del notebook 03")
    estimacion, lo, hi = (float(x.replace(",", ".")) for x in m.groups()[1:])
    DIFERENCIAS["E2"] = (f"Diferencia pareada B2 − B1 (PatchCore elegida − PaDiM) en AUROC por patch: "
                         f"{estimacion:+.3f} (IC 95 %: {lo:+.3f} a {hi:+.3f}; {m.group(1)}). Tomada del texto de "
                         f"conclusiones del notebook 03, no de una salida de celda.")
    return filas


# ---------------------------------------------------------------------------------------------------------
# E3 — FabriD v3

def fila_e3(nombre, m, split, descripcion, fuente, ic=(None, None), nota=()):
    supervisado = nombre == "YOLO11n-seg"
    return fila({
        "experimento": "E3", "dataset": "FabriD v3", "tarea": "segmentación" if supervisado else "anomalías",
        "paradigma": "supervisado" if supervisado else "anomalías", "modelo": nombre, "variante_id": "",
        "variante": descripcion, "corrida": nombre, "split": split, "estado": "evaluado",
        "unidad_evaluacion": "imagen y píxel (mapa binario)", "n_evaluadas": int(m["imagenes"]),
        "auroc_imagen": float(m["AUROC_imagen"]), "auroc_imagen_ic95_inf": ic[0], "auroc_imagen_ic95_sup": ic[1],
        "auroc_pixel": float(m["AUROC_pixel"]), "aupro_0.3": float(m["AUPRO@0.3"]),
        "dice_micro": float(m["Dice_micro"]), "iou_micro": float(m["IoU_micro"]),
        "segundos_por_unidad": float(m["segundos_por_imagen"]), "fuente": fuente, "nota": list(nota),
    })


def cargar_e3():
    validacion = json.loads(JSON_04.read_text(encoding="utf-8"))
    config = validacion["configuracion"]
    metricas_valid = validacion["metricas_valid"]
    control(validacion["test_evaluado"] is False and config["modo_prueba"] is False
            and all(m["split"] == "valid" and m["imagenes"] == 375 and m["modo_prueba"] is False
                    for m in metricas_valid.values()),
            "E3: la validación del JSON es completa (375 imágenes) y se hizo con test cerrado")

    numero_celda, celda = buscar_celda(NB_04B, "if not ABRIR_TEST:")
    tablas = tablas_html(celda)
    exigir(len(tablas) == 2, "04b: se esperaban la tabla de métricas de test y la de intervalos")
    metricas_test, intervalos = tablas
    control(set(metricas_test) == set(metricas_valid) == {"YOLO11n-seg", "PatchCore"}
            and all(m["split"] == "test" and m["imagenes"] == "363" for m in metricas_test.values()),
            "E3: test evaluó YOLO11n-seg y PatchCore sobre las mismas 363 imágenes")
    control(all(math.isclose(float(metricas_test[n]["umbral_valid"]), metricas_valid[n]["umbral_valid"], abs_tol=1e-5)
                for n in metricas_valid), "E3: los umbrales usados en test son los fijados en valid")
    ic = {k: json.loads(v["IC95"]) for k, v in intervalos.items()}
    estimaciones = {k: float(v["estimacion"]) for k, v in intervalos.items()}
    diferencia = "Diferencia AUROC_imagen YOLO-PatchCore"
    control(all(math.isclose(estimaciones[f"{n} AUROC_imagen"], float(metricas_test[n]["AUROC_imagen"]), abs_tol=1e-6)
                for n in metricas_test)
            and math.isclose(estimaciones[diferencia], float(metricas_test["YOLO11n-seg"]["AUROC_imagen"])
                             - float(metricas_test["PatchCore"]["AUROC_imagen"]), abs_tol=1e-5),
            "E3: la tabla de intervalos coincide con las métricas de test y con su diferencia")
    for split, tabla in (("valid", metricas_valid), ("test", metricas_test)):
        m = tabla["YOLO11n-seg"]
        DETALLES[f"E3/{split}"] = f"{int(m['imagenes'])} imágenes de {int(m['fuentes'])} fuentes"

    sup, pc = config["supervisado"], config["pc"]
    descripcion = {"YOLO11n-seg": f"imgsz {sup['imgsz']}, hasta {sup['epochs']} épocas, paciencia {sup['patience']}",
                   "PatchCore": f"{pc['backbone'].replace('resnet', 'ResNet')}, {pc['size']} px, "
                                f"coreset {pc['coreset'] * 100:g} %"}
    nota = {"YOLO11n-seg": [], "PatchCore": []}
    if pc["size"] != 128:
        nota["PatchCore"].append("No es la configuración elegida en E2 (patches reducidos a 128 px).")
    fuente_valid = JSON_04.relative_to(ROOT).as_posix()
    filas = [fila_e3(n, metricas_valid[n], "valid", descripcion[n], fuente_valid, nota=nota[n]) for n in metricas_valid]
    for f in filas:
        f["fue_a_test"] = "sí"
    filas += [fila_e3(n, metricas_test[n], "test", descripcion[n], fuente_notebook(NB_04B, numero_celda),
                      ic=ic[f"{n} AUROC_imagen"], nota=nota[n] + ["Umbral fijado en valid."]) for n in metricas_test]
    lo, hi = ic[diferencia]
    DIFERENCIAS["E3"] = (f"Diferencia pareada YOLO11n-seg − PatchCore en AUROC por imagen: "
                         f"{estimaciones[diferencia]:+.3f} (IC 95 %: {lo:+.3f} a {hi:+.3f}; bootstrap pareado por "
                         f"`source_id`, 2000 réplicas).")
    return filas


# ---------------------------------------------------------------------------------------------------------
# E1 con YOLO26n y tres semillas (notebook 02c)

def _leer_csv(path):
    exigir(path.is_file(), f"no existe {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def _resumen_semillas(path):
    """CSV de pandas con encabezado de dos niveles (métrica, estadístico) → {(split, variante): {métrica: {est: v}}}."""
    with path.open(encoding="utf-8") as archivo:
        filas = list(csv.reader(archivo))
    metricas, estadisticos = filas[0], filas[1]
    resultado = {}
    for f in filas[3:]:
        datos = resultado.setdefault((f[0], f[1]), {})
        for m, e, v in zip(metricas[2:], estadisticos[2:], f[2:]):
            datos.setdefault(m, {})[e] = float(v)
    return resultado


def cargar_e1_semillas():
    filas = []
    for dataset in ("holes", "spots"):
        por_semilla = _leer_csv(SEMILLAS / f"{dataset}_por_semilla.csv")
        resumen = _resumen_semillas(SEMILLAS / f"{dataset}_resumen.csv")
        experimento = EXPERIMENTO_E1[dataset]
        for (split, variante), datos in sorted(resumen.items()):
            corridas = [r for r in por_semilla if (r["split"], r["variante"]) == (split, variante)]
            media = sum(float(r["mAP@0.5"]) for r in corridas) / len(corridas)
            control(sorted(r["semilla"] for r in corridas) == ["0", "1", "2"]
                    and math.isclose(media, datos["mAP@0.5"]["mean"], abs_tol=6e-4),
                    f"E1 YOLO26n {dataset} {split} {variante}: tres semillas y la media coincide con el resumen")
            imagenes = {r["imagenes"] for r in corridas}
            exigir(len(imagenes) == 1, f"E1 YOLO26n {dataset} {split}: distinta cantidad de imágenes por semilla")
            if split == "test" and dataset == "holes":
                DETALLES.setdefault(f"{experimento}/test",
                                    f"{imagenes.pop()} capturas originales, {corridas[0]['cajas_reales']} cajas reales")
            descripcion = {"A0": "Foto completa 640", "A1": "Foto completa 1280",
                           "A3": "Tiles 640, 1 negativo por positivo" if dataset == "holes"
                           else "Tiles 640, sin negativos"}[variante]
            m ={k: datos[k]["mean"] for k in datos}
            filas.append(fila({
                "experimento": experimento, "dataset": DATASET_E1[dataset], "tarea": "detección con cajas",
                "paradigma": "supervisado", "modelo": "YOLO26n, media de 3 semillas", "variante_id": variante,
                "variante": descripcion, "split": split, "estado": "evaluado", "unidad_evaluacion": UNIDAD_CAJA,
                "n_evaluadas": int(corridas[0]["imagenes"]), "map50": m["mAP@0.5"], "map50_95": m["mAP@0.5:0.95"],
                "ap_small": m["AP_small"], "precision_caja": m["precision"], "recall_caja": m["recall"],
                "f1_caja": m["f1"], "segundos_por_unidad": m["segundos_por_imagen"],
                "fue_a_test": "sí" if split == "valid" else None,
                "fuente": (SEMILLAS / f"{dataset}_resumen.csv").relative_to(ROOT).as_posix(),
                "nota": [f"Media de 3 semillas (02c); desvío del mAP@0.5 {datos['mAP@0.5']['std']:.3f}. "
                         "Umbral elegido en valid por cada semilla."],
            }))
    return filas


# ---------------------------------------------------------------------------------------------------------
# Mejoras sobre la A3 de Holes (sólo valid, YOLO26n, semilla 0)

def _fila_mejora(variante_id, variante, m, deltas, fuente, nota=()):
    alucinaciones, localizacion = deltas
    return fila({
        "experimento": "E1-H mejoras", "dataset": "CISUTAC Holes", "tarea": "detección con cajas",
        "paradigma": "supervisado", "modelo": "YOLO26n", "variante_id": variante_id, "variante": variante,
        "split": "valid", "estado": "evaluado", "unidad_evaluacion": UNIDAD_CAJA, "n_evaluadas": 43,
        "map50": m["mAP@0.5"], "map50_95": m["mAP@0.5:0.95"], "ap_small": m["AP_small"],
        "precision_caja": m["precision"], "recall_caja": m["recall"], "f1_caja": m["f1"],
        "umbral_confianza": m["umbral_confianza"], "fue_a_test": "no", "fuente": fuente,
        "nota": [f"Ganancia de mAP@0.5 si se corrigieran sólo las alucinaciones: {alucinaciones:.3f}; sólo la "
                 f"localización: {localizacion:.3f}.", *nota],
    })


def cargar_mejoras():
    numerico = lambda d: {k: (numero(v) if k not in ("modo", "recall (IC 95 %)", "") else v) for k, v in d.items()}
    filas = []

    # 02f y la referencia A3 (misma corrida que en 02d, 02e y la semilla 0 del 02c)
    metricas_02f = {r[""]: numerico(r) for r in _leer_csv(MINERIA_02F / "metricas_valid.csv")}
    deltas_02f = {r["variante"]: r for r in _leer_csv(MINERIA_02F / "delta_map_valid.csv")}
    referencia = metricas_02f["A3 (sorteados)"]
    d = deltas_02f["A3 (sorteados)"]
    filas.append(_fila_mejora("A3", "Referencia: negativos sorteados", referencia,
                              (float(d["delta_alucinaciones"]), float(d["delta_localizacion"])),
                              (MINERIA_02F / "metricas_valid.csv").relative_to(ROOT).as_posix()))

    # 02d: tablas de salida del notebook ejecutado
    n_eval, celda_eval = buscar_celda(NB_02D, 'evals = {"A3 (sorteados)": eval_base}')
    tabla_eval = next(t for t in tablas_html(celda_eval) if "M2-50% difíciles" in t)
    n_err, celda_err = buscar_celda(NB_02D, "corridas = [ade.load_run(")
    tabla_err = next(t for t in tablas_html(celda_err) if any("delta_alucinaciones" in f for f in t.values()))
    control(math.isclose(numero(tabla_eval["A3 (sorteados)"]["mAP@0.5"]), referencia["mAP@0.5"], abs_tol=1e-3),
            "Mejoras: la A3 de referencia del 02d y del 02f es la misma corrida (mAP@0.5 igual)")
    for nombre, fraccion in (("M2-100% difíciles", "1"), ("M2-50% difíciles", "0.5")):
        m = numerico(tabla_eval[nombre])
        r = next(v for k, v in tabla_err.items() if f"dificiles{fraccion}_" in k)
        filas.append(_fila_mejora("M-02d", f"Negativos difíciles por tile ({nombre.split('-')[1]})", m,
                                  (numero(r["delta_alucinaciones"]), numero(r["delta_localizacion"])),
                                  fuente_notebook(NB_02D, n_eval)))

    m = metricas_02f["50 % falsas alarmas por foto"]
    d = deltas_02f["50 % falsas alarmas por foto"]
    filas.append(_fila_mejora("M-02f", "Negativos difíciles desde falsas alarmas por foto (50 %)", m,
                              (float(d["delta_alucinaciones"]), float(d["delta_localizacion"])),
                              (MINERIA_02F / "metricas_valid.csv").relative_to(ROOT).as_posix(),
                              ["67 candidatos excluidos tras revisión visual."]))

    # E6: verificador de segunda etapa
    metricas_e6 = {r[""]: numerico(r) for r in _leer_csv(VERIFICADOR / "metricas_valid.csv")}
    deltas_e6 = {r["corrida"].split("__")[-1]: r for r in _leer_csv(VERIFICADOR / "delta_map.csv")}
    control(math.isclose(metricas_e6["A3"]["mAP@0.5"], referencia["mAP@0.5"], abs_tol=1e-3),
            "Mejoras: la A3 de referencia del E6 es la misma corrida que en 02d y 02f")
    for nombre, clave, variante_id, texto_variante in (
            ("A3 + verificador", "ver_principal_a0.5", "M-E6", "Verificador de segunda etapa (E6, principal)"),
            ("A3 + sólo verificador (α = 1)", "ver_principal_a1", "M-E6-abl", "Verificador sin la confianza de YOLO (α = 1)"),
            ("A3 + verificador sin_contexto", "ver_sin_contexto_a0.5", "M-E6-abl", "Verificador sin contexto (recorte ×1,25)")):
        d = deltas_e6[clave]
        nota = []
        if variante_id == "M-E6":
            nota.append("Criterio del E6 no cumplido (ver reports/cisutac/verificador/).")
        filas.append(_fila_mejora(variante_id, texto_variante, metricas_e6[nombre],
                                  (float(d["delta_alucinaciones"]), float(d["delta_localizacion"])),
                                  (VERIFICADOR / "metricas_valid.csv").relative_to(ROOT).as_posix(), nota))
    DETALLES["E1-H mejoras/valid"] = "43 capturas originales, 71 cajas reales; semilla 0"
    return filas


# ---------------------------------------------------------------------------------------------------------
# E5 — PatchCore vs. YOLO por tiles en CISUTAC

def _e5_fue_a_test(dataset, modelo):
    test = E5 / dataset / "resultados_test.json"
    if not test.is_file():
        return "pendiente (issue #7)"
    return "sí" if modelo in json.loads(test.read_text(encoding="utf-8"))["auroc_por_tile"] else "no"


def cargar_e5():
    filas = []
    for dataset in ("spots", "holes"):
        congelada = json.loads((E5 / dataset / "configuracion_congelada.json").read_text(encoding="utf-8"))
        for split in ("valid", "test"):
            path = E5 / dataset / f"resultados_{split}.json"
            if not path.is_file():
                continue
            r = json.loads(path.read_text(encoding="utf-8"))
            tiles = r["tiles_evaluados"]
            DETALLES[f"E5 {DATASET_E1[dataset].split()[1]}/{split}"] = (
                f"{tiles['sanos']} tiles sanos y {tiles['con_defecto']} con defecto")
            if split == "test":
                control(bool(r.get("configuracion_commit")),
                        f"E5 {dataset} test: registra el commit de la configuración congelada antes de abrir test")
            for modelo, a in r["auroc_por_tile"].items():
                det = r["deteccion"].get(modelo, {})
                nota = []
                clave = next((k for k in a if k.startswith("diferencia_")), None)
                if clave:
                    lo, hi = a["ic95_diferencia"]
                    elegido = clave.removeprefix("diferencia_").removesuffix("_menos_este")
                    nota.append(f"Diferencia pareada {elegido} − {modelo}: {a[clave]:+.3f} "
                                f"(IC 95 %: {lo:+.3f} a {hi:+.3f}).")
                filas.append(fila({
                    "experimento": f"E5 {DATASET_E1[dataset].split()[1]}", "dataset": DATASET_E1[dataset],
                    "tarea": "anomalías por tile vs. detección", "paradigma": "anomalías" if modelo.startswith("PatchCore")
                    else "supervisado", "modelo": modelo.split()[0] if modelo.startswith("PatchCore") else "YOLO11n",
                    "variante_id": "", "variante": modelo, "split": split, "estado": "evaluado",
                    "unidad_evaluacion": "tile de 256 px (AUROC) y caja (mAP)", "n_evaluadas": tiles["sanos"] + tiles["con_defecto"],
                    "auroc_patch": a["AUROC_tile"], "auroc_patch_ic95_inf": a["ic95_AUROC_tile"][0],
                    "auroc_patch_ic95_sup": a["ic95_AUROC_tile"][1], "auroc_dentro_foto": a["AUROC_dentro_de_foto"],
                    "map50": det.get("mAP@0.5"), "ap_small": det.get("AP_small"), "recall_caja": det.get("recall"),
                    "fue_a_test": _e5_fue_a_test(dataset, modelo) if split == "valid" else None,
                    "fuente": path.relative_to(ROOT).as_posix(), "nota": nota,
                }))
        control(congelada is not None, f"E5 {dataset}: configuración congelada versionada antes de test")
    return filas


# ---------------------------------------------------------------------------------------------------------
# E7 — alerta por imagen en CISUTAC

def cargar_e7():
    filas = []
    for r in _leer_csv(E7):
        experimento = "E7"
        dataset = DATASET_E1[r["dataset"]]
        filas.append(fila({
            "experimento": experimento, "dataset": dataset, "tarea": "alerta por imagen", "paradigma": "supervisado",
            "modelo": "YOLO11n", "variante_id": r["variante"],
            "variante": f"{dataset.split()[1]}: " + ("tiles 640" if r["variante"] == "A3" else "foto completa 640"),
            "corrida": r["corrida"], "split": r["split"], "estado": "evaluado", "unidad_evaluacion": "imagen",
            "n_evaluadas": int(r["imagenes"]), "umbral_confianza": float(r["umbral"]),
            "imagenes_con_alerta": float(r["alerta"]), "imagenes_defecto_encontrado": float(r["encontrado_iou01"]),
            "imagenes_defecto_encontrado_ic95_inf": float(r["encontrado_iou01_ic_inf"]),
            "imagenes_defecto_encontrado_ic95_sup": float(r["encontrado_iou01_ic_sup"]),
            "fuente": E7.relative_to(ROOT).as_posix(),
            "fue_a_test": (("sí" if r["dataset"] == "spots" else "pendiente (issue #7)") if r["split"] == "valid"
                           else None),
            "nota": ["Umbral de confianza del E1, elegido en valid; no se eligió uno nuevo."],
        }))
    control(len(filas) == 6, "E7: seis corridas (A3 y A0; Holes valid, Spots valid y test)")
    return filas

# ---------------------------------------------------------------------------------------------------------
# Salidas

ORDEN_EXPERIMENTO = {"E1-H": 0, "E1-S": 1, "E1-H mejoras": 2, "E2": 3, "E3": 4, "E4": 5, "E5 Spots": 6,
                     "E5 Holes": 7, "E5": 8, "E7": 9}
ORDEN_ID = {"A0": 0, "A1": 1, "A2": 2, "A3": 3, "A3-abl": 4, "M-02d": 5, "M-02f": 6, "M-E6": 7, "M-E6-abl": 8,
            "B0": 0, "B1": 1, "B2": 2, "B2-abl": 3, "": 0}


def ordenar(filas):
    return sorted(filas, key=lambda f: (ORDEN_EXPERIMENTO[f["experimento"]], f["split"] != "valid",
                                        f["estado"] == "pendiente", ORDEN_ID[f["variante_id"]]))


def escribir_csv(filas):
    with SALIDA_CSV.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        escritor.writeheader()
        for f in filas:
            escritor.writerow({c: (" ".join(v) if c == "nota" else "" if v is None
                                   else round(v, 6) if isinstance(v, float) else v) for c, v in f.items()})


def metrica(titulo, clave, ic=None, decimales=3, negrita=True):
    return {"titulo": titulo, "clave": clave, "ic": ic, "decimales": decimales, "negrita": negrita}


def texto(titulo, clave):
    return {"titulo": titulo, "clave": clave, "texto": True}


IC_RECALL = ("recall_caja_ic95_inf", "recall_caja_ic95_sup")
IC_F1 = ("f1_caja_ic95_inf", "f1_caja_ic95_sup")
IC_AUROC_PATCH = ("auroc_patch_ic95_inf", "auroc_patch_ic95_sup")
IC_AUROC_IMAGEN = ("auroc_imagen_ic95_inf", "auroc_imagen_ic95_sup")
COLUMNAS_E1 = [
    texto("ID", "variante_id"), texto("Variante", "variante"), texto("Modelo", "modelo"),
    metrica("mAP@0.5", "map50"), metrica("mAP@0.5:0.95", "map50_95"), metrica("AP_small", "ap_small"),
    metrica("Precisión", "precision_caja"), metrica("Recall (IC 95 %)", "recall_caja", IC_RECALL),
    metrica("F1 (IC 95 %)", "f1_caja", IC_F1), metrica("Umbral conf.", "umbral_confianza", negrita=False, decimales=2),
    metrica("Tiles/captura", "tiles_por_captura", negrita=False, decimales=1),
    metrica("s/captura", "segundos_por_unidad", negrita=False),
]
COLUMNAS_E2 = [
    texto("ID", "variante_id"), texto("Modelo", "modelo"), texto("Variante", "variante"),
    metrica("AUROC patch (IC 95 %)", "auroc_patch", IC_AUROC_PATCH), metrica("AUROC píxel", "auroc_pixel"),
    metrica("AUPRO@0.3", "aupro_0.3"), metrica("Precisión patch", "precision_patch"),
    metrica("Recall patch", "recall_patch"), metrica("F1 patch", "f1_patch"),
    metrica("s/patch", "segundos_por_unidad", negrita=False),
]
COLUMNAS_E3 = [
    texto("Modelo", "modelo"), texto("Paradigma", "paradigma"), texto("Variante", "variante"),
    metrica("AUROC imagen (IC 95 %)", "auroc_imagen", IC_AUROC_IMAGEN), metrica("AUROC píxel", "auroc_pixel"),
    metrica("AUPRO@0.3", "aupro_0.3"), metrica("Dice", "dice_micro"), metrica("IoU", "iou_micro"),
    metrica("s/imagen", "segundos_por_unidad", negrita=False),
]
COLUMNAS_MEJORAS = [
    texto("ID", "variante_id"), texto("Variante", "variante"),
    metrica("mAP@0.5", "map50"), metrica("mAP@0.5:0.95", "map50_95"), metrica("AP_small", "ap_small"),
    metrica("Precisión", "precision_caja"), metrica("Recall", "recall_caja"), metrica("F1", "f1_caja"),
    metrica("Umbral conf.", "umbral_confianza", negrita=False, decimales=2),
]
COLUMNAS_E5 = [
    texto("Modelo", "variante"), texto("Paradigma", "paradigma"),
    metrica("AUROC por tile (IC 95 %)", "auroc_patch", IC_AUROC_PATCH), metrica("AUROC dentro de cada foto", "auroc_dentro_foto"),
    metrica("mAP@0.5", "map50"), metrica("AP_small", "ap_small"), metrica("Recall de cajas", "recall_caja"),
]
COLUMNAS_E7 = [
    texto("ID", "variante_id"), texto("Variante", "variante"),
    metrica("Umbral conf.", "umbral_confianza", negrita=False, decimales=2),
    metrica("Imágenes con alerta", "imagenes_con_alerta", negrita=False),
    metrica("Defecto encontrado, IoU ≥ 0,1 (IC 95 %)", "imagenes_defecto_encontrado",
            ("imagenes_defecto_encontrado_ic95_inf", "imagenes_defecto_encontrado_ic95_sup")),
]
COLUMNAS_E4 = [texto("Modelo", "modelo"), texto("Variante", "variante"), metrica("mAP@0.5", "map50"),
               metrica("AP_small", "ap_small"), metrica("Recall (IC 95 %)", "recall_caja", IC_RECALL)]

SECCIONES = [
    ("E1-H", "E1-H — CISUTAC Holes: detección de agujeros con cajas (supervisado)", COLUMNAS_E1),
    ("E1-S", "E1-S — CISUTAC Spots: detección de manchas con cajas (supervisado)", COLUMNAS_E1),
    ("E1-H mejoras", "Mejoras sobre la A3 de Holes (sólo valid)", COLUMNAS_MEJORAS),
    ("E2", "E2 — RAW-FABRID: detección de anomalías (entrenamiento sólo con tela normal)", COLUMNAS_E2),
    ("E3", "E3 — FabriD v3: segmentación supervisada vs. anomalías", COLUMNAS_E3),
    ("E4", "E4 — Transferencia FabriD → CISUTAC sin ajuste", COLUMNAS_E4),
    ("E5 Spots", "E5 — CISUTAC Spots: PatchCore vs. YOLO sobre los mismos tiles", COLUMNAS_E5),
    ("E5 Holes", "E5 — CISUTAC Holes: PatchCore vs. YOLO sobre los mismos tiles", COLUMNAS_E5),
    ("E7", "E7 — Alerta por imagen, «posible defecto, revisar imagen» (análisis adicional)", COLUMNAS_E7),
]
INTRO_SECCION = {
    "E1-H": ("YOLO preentrenado en COCO. Compara reducir la foto completa (A0, A1) con recorrerla en tiles (A2, A3). "
             "Las filas YOLO11n son del notebook 02, donde se eligieron las variantes en valid; las filas YOLO26n son "
             "la media de tres semillas del 02c, con las mismas configuraciones."),
    "E1-S": "Mismo diseño que E1-H, con manchas.",
    "E2": "Ningún método ve defectos en entrenamiento. Comparación con un método clásico (B0) y con PaDiM (B1).",
    "E3": ("**Única comparación directa entre paradigmas:** mismas imágenes de test, mismos mapas binarios por "
           "píxel y umbral de cada método fijado en valid. Las métricas por clase del segmentador previstas en el "
           "protocolo todavía no se calcularon."),
    "E4": "Modelo de E3 aplicado sin ajuste al test de CISUTAC, con las métricas de detección de E1.",
    "E1-H mejoras": ("Intentos de mejorar la A3 de Holes con YOLO26n, semilla 0, sólo valid: negativos difíciles (02d y "
                     "02f) y verificador de segunda etapa (E6). Ninguno superó a la referencia por el criterio fijado "
                     "antes de correrlos, así que ninguno fue a test."),
    "E5 Spots": ("Propuesta del tutor. El tile hace de imagen porque CISUTAC no tiene prendas sanas. YOLO usa las "
                 "predicciones guardadas del E1 (YOLO11n), sin reentrenar. Configuración de PatchCore congelada en valid."),
    "E5 Holes": "Mismo diseño que E5 Spots. Test cerrado hasta que se fije el YOLO final de Holes (issue #7).",
    "E5": "Filas pendientes del E5.",
    "E7": ("Una imagen recibe alerta si alguna predicción supera el umbral del E1. Cuenta como defecto encontrado si "
           "alguna de esas predicciones tiene IoU ≥ 0,1 con una caja anotada. CISUTAC no tiene prendas sanas: no se "
           "mide la tasa de falsas alarmas."),
}
# Métricas del resumen de test: (clave, nombre, intervalo). Para E1 el mAP no tiene IC, así que se suma recall.
RESUMEN = {
    "E1-H": [("map50", "mAP@0.5 (métrica principal, sin IC)", None), ("recall_caja", "Recall de cajas", IC_RECALL)],
    "E1-S": [("map50", "mAP@0.5 (métrica principal, sin IC)", None), ("recall_caja", "Recall de cajas", IC_RECALL)],
    "E2": [("auroc_patch", "AUROC por patch (criterio de selección)", IC_AUROC_PATCH)],
    "E3": [("aupro_0.3", "AUPRO@0.3 (criterio de selección en valid, sin IC)", None),
           ("auroc_imagen", "AUROC por imagen", IC_AUROC_IMAGEN)],
    "E4": [],
    "E1-H mejoras": [],
    "E5 Spots": [("auroc_patch", "AUROC por tile", IC_AUROC_PATCH)],
    "E5 Holes": [],
    "E5": [],
    "E7": [("imagenes_defecto_encontrado", "Imágenes con el defecto encontrado",
            ("imagenes_defecto_encontrado_ic95_inf", "imagenes_defecto_encontrado_ic95_sup"))],
}


def formato(f, col, maximo=None):
    valor = f[col["clave"]]
    if col.get("texto"):
        return (valor or "—").replace("|", "\\|")
    if f["estado"] == "pendiente":
        return "pendiente"
    if valor is None:
        return "—"
    d = col["decimales"]
    resultado = f"{valor:.{d}f}"
    if maximo is not None and round(valor, d) == maximo:
        resultado = f"**{resultado}**"
    if col.get("ic") and f[col["ic"][0]] is not None:
        resultado += f" ({f[col['ic'][0]]:.{d}f}–{f[col['ic'][1]]:.{d}f})"
    return resultado


def tabla_md(filas, columnas):
    evaluadas = [f for f in filas if f["estado"] == "evaluado"]
    maximos = {}
    for col in columnas:
        valores = [round(f[col["clave"]], col["decimales"]) for f in evaluadas
                   if not col.get("texto") and col["negrita"] and f[col["clave"]] is not None]
        maximos[col["clave"]] = max(valores) if len(valores) > 1 else None
    lineas = ["| " + " | ".join(c["titulo"] for c in columnas) + " |",
              "|" + "|".join("---" for _ in columnas) + "|"]
    lineas += ["| " + " | ".join(formato(f, c, maximos.get(c["clave"])) for c in columnas) + " |" for f in filas]
    return lineas


def etiqueta(f):
    partes = " ".join(p for p in (f["variante_id"], f["modelo"]) if p)
    return f"{partes} ({f['variante']})"


def notas_md(filas):
    """Notas de las filas, agrupadas: una nota que vale para todas las filas se escribe una sola vez."""
    por_nota = {}
    for f in filas:
        for nota in f["nota"]:
            por_nota.setdefault(nota, []).append(etiqueta(f))
    return [f"- {nota}" if len(etiquetas) == len(filas) else f"- {'; '.join(etiquetas)}: {minuscula(nota)}"
            for nota, etiquetas in por_nota.items()]


def minuscula(frase):
    return frase[:1].lower() + frase[1:]


def nombre_corto(f):
    if f["experimento"].startswith(("E1", "E7")):
        return f"{f['variante_id']} ({f['variante']})"
    if f["experimento"].startswith("E5"):
        return f["variante"]
    return f"{f['modelo']} ({f['variante']})"


def valor_con_ic(f, clave, ic):
    resultado = f"{f[clave]:.3f}"
    return resultado + (f" ({f[ic[0]]:.3f}–{f[ic[1]]:.3f})" if ic and f[ic[0]] is not None else "")


def resumen_test(experimento, filas):
    test = [f for f in filas if f["experimento"] == experimento and f["split"] == "test"]
    evaluadas = [f for f in test if f["estado"] == "evaluado"]
    pendientes = [f for f in test if f["estado"] == "pendiente"]
    titulo = next(t for e, t, _ in SECCIONES if e == experimento).split(":")[0]
    partes = []
    modelos = sorted({f["modelo"] for f in evaluadas}, key=lambda m: [f["modelo"] for f in evaluadas].index(m))
    for clave, nombre, ic in RESUMEN[experimento]:
        # Se compara dentro de un mismo modelo (en E1 conviven YOLO11n y la media de YOLO26n con 3 semillas).
        for modelo in modelos:
            grupo = [f for f in evaluadas if f[clave] is not None and (f["modelo"] == modelo or experimento.startswith("E5"))]
            if len(grupo) < 2:
                continue
            mejor, *otras = sorted(grupo, key=lambda f: -f[clave])
            comparaciones = []
            for o in otras:
                frase = f"{nombre_corto(o)} {valor_con_ic(o, clave, ic)}"
                if ic and mejor[ic[0]] is not None and o[ic[0]] is not None:
                    superponen = mejor[ic[0]] <= o[ic[1]] and o[ic[0]] <= mejor[ic[1]]
                    frase += f": los IC {'se superponen' if superponen else 'no se superponen'}"
                comparaciones.append(frase)
            prefijo = f"{nombre}, {modelo}" if len(modelos) > 1 and not experimento.startswith("E5") else nombre
            partes.append(f"{prefijo}: mayor en {nombre_corto(mejor)} {valor_con_ic(mejor, clave, ic)}, frente a "
                          + "; frente a ".join(comparaciones) + ".")
            if experimento.startswith("E5"):
                break
    if experimento in DIFERENCIAS:
        partes.append(DIFERENCIAS[experimento])
    por_motivo = {}
    for f in pendientes:
        por_motivo.setdefault(minuscula(" ".join(f["nota"]).rstrip(".")), []).append(etiqueta(f))
    partes += [f"Pendiente, {motivo}: {'; '.join(etiquetas)}." for motivo, etiquetas in por_motivo.items()]
    return f"- **{titulo}.** " + " ".join(partes) if partes else None


def nota_a1(filas):
    """A1 frente a la mejor variante con tiles en valid (mAP@0.5), para cada dataset de E1."""
    partes = []
    for experimento, dataset in (("E1-H", "Holes"), ("E1-S", "Spots")):
        valid = [f for f in filas if f["experimento"] == experimento and f["split"] == "valid" and f["estado"] == "evaluado"]
        a1 = next(f for f in valid if f["variante_id"] == "A1")
        tiles = max((f for f in valid if f["variante_id"].startswith("A3")), key=lambda f: f["map50"])
        partes.append(f"{dataset}: A1 {a1['map50']:.3f} frente a {tiles['map50']:.3f} de {nombre_corto(tiles)}")
    return ("> **Nota sobre E1.** Con YOLO11n (notebook 02), la A1 (foto completa a 1280) no fue a test. mAP@0.5 en "
            "valid — " + "; ".join(partes) + ". La comparación A3 contra A1 en test está en las filas YOLO26n (02c, "
            "media de tres semillas): la A3 supera a la A1 en cada semilla, en Holes y en Spots.")


def escribir_md(filas):
    lineas = [
        "# Tabla comparativa de modelos — ReWear AI",
        "",
        f"> Generado por `scripts/generate_comparison_table.py` a partir de archivos del repositorio. No editar a "
        f"mano: volver a correr el script. Todas las columnas están en `{SALIDA_CSV.relative_to(ROOT).as_posix()}`.",
        "",
        "## Cómo leer esta tabla",
        "",
        "- Cada fila es un modelo o variante evaluado en un split. **Sólo se comparan filas del mismo experimento y "
        "split** (columna `grupo_comparacion` del CSV).",
        "- mAP (cajas, E1), AUROC por patch (E2) y AUROC por imagen o píxel (E3) responden preguntas distintas: un "
        "número mayor en un experimento no indica un método mejor que otro de otro experimento.",
        "- Supervisado vs. anomalías se compara directamente en **E3 (FabriD)**, con las mismas imágenes de test, y en "
        "**E5 (CISUTAC)**, con los mismos tiles. E7 mide por imagen, no por caja.",
        "- Valid se usó para elegir variantes, umbrales y épocas; test se evaluó una sola vez con lo elegido en valid.",
        "- IC 95 % por bootstrap: E1 remuestrea capturas (recall y F1), E2 agrupa por imagen madre (AUROC por patch) "
        "y E3 está pareado por `source_id` (AUROC por imagen, sólo test). Si los IC individuales se superponen no se "
        "puede afirmar que un modelo sea mejor; la diferencia pareada, cuando existe, es la evidencia más directa.",
        "- En negrita, el mejor valor de cada columna dentro de su tabla. Los tiempos dependen del hardware y de la "
        "unidad de cada experimento: no se comparan entre experimentos.",
        "- `pendiente`: resultado que todavía no existe; no se completa con estimaciones.",
        "",
        "## Resumen de test",
        "",
    ]
    lineas += [linea for linea in (resumen_test(e, filas) for e, _, _ in SECCIONES) if linea]
    lineas += ["", nota_a1(filas)]
    for experimento, titulo, columnas in SECCIONES:
        lineas += ["", f"## {titulo}", "", INTRO_SECCION[experimento]]
        for split in ("valid", "test"):
            grupo = [f for f in filas if f["experimento"] == experimento and f["split"] == split]
            if not grupo:
                continue
            detalle = DETALLES.get(f"{experimento}/{split}")
            lineas += ["", f"### {split.capitalize()}" + (f" ({detalle})" if detalle else ""), ""]
            cols = columnas
            if split == "valid":
                cols = columnas[:3] + [texto("¿Fue a test?", "fue_a_test")] + columnas[3:]
            lineas += tabla_md(grupo, cols)
            notas = notas_md(grupo)
            if notas:
                lineas += [""] + notas
    SALIDA_MD.write_text("\n".join(lineas) + "\n", encoding="utf-8")


def main():
    filas = (cargar_e1() + cargar_e1_semillas() + cargar_mejoras() + cargar_e2() + cargar_e3() + cargar_e5()
             + cargar_e7() + [fila({**p, "estado": "pendiente"}) for p in PENDIENTES])
    claves = [(f["grupo_comparacion"], f["modelo"], f["variante_id"], f["variante"]) for f in filas]
    control(len(claves) == len(set(claves)), f"{len(filas)} filas sin repetir modelo y variante dentro de un grupo")
    filas = ordenar(filas)
    escribir_csv(filas)
    escribir_md(filas)
    print("Controles:")
    for mensaje in CONTROLES:
        print(f"  [ok] {mensaje}")
    pendientes = sum(f["estado"] == "pendiente" for f in filas)
    print(f"\nEscritos {SALIDA_CSV.relative_to(ROOT)} y {SALIDA_MD.relative_to(ROOT)}: "
          f"{len(filas)} filas ({len(filas) - pendientes} evaluadas, {pendientes} pendientes).")


if __name__ == "__main__":
    main()

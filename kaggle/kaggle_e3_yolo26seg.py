"""Versión script (.py) de kaggle_e3_yolo26seg.ipynb: mismo código, sin celdas.

Sirve para lanzarlo desde un notebook nuevo de Kaggle con una sola celda:

    import urllib.request; exec(urllib.request.urlopen('https://raw.githubusercontent.com/victoriapersico/tp_final_vision/yolo26-seg/kaggle/kaggle_e3_yolo26seg.py').read().decode())

Ver kaggle/README.md.

# E3 en Kaggle: YOLO26n-seg vs. PatchCore en FabriD v3 (corrida real)

Este notebook **no tiene lógica propia**: clona el repo y ejecuta dos notebooks de `notebooks/` con `MODELO = "yolo26n-seg.pt"`:

1. `04_comparacion_fabrid.ipynb`: entrena YOLO26n-seg con la misma receta que YOLO11n-seg (entrada 640, hasta 100 épocas, paciencia 30, mismas imágenes de train con las normales como máscaras vacías), reajusta PatchCore sin cambios y elige los umbrales en valid;
2. `04b_test_fabrid.ipynb`: evalúa una sola vez el test común (85 normales y 278 con defectos) contra PatchCore y YOLO11n-seg de la versión 3, con las métricas del Cuadro V y las diferencias pareadas de AUROC por imagen.

**Settings (panel derecho):** *Accelerator* = **GPU T4 x2** (o P100) · *Internet* = **On**.

**Input (Add Input), los dos obligatorios:**

1. El export anotado de FabriD v3 (`fabrid-v3-export-anotado`, con `train/valid/test` e `images/labels`), el mismo que usaron el 04 y el 04b.
2. La validación de la versión 3 con YOLO11n-seg y PatchCore: el Output del notebook `victoriaprsico/04-comparacion-fabrid` (versión 3) o un dataset con `results_fabrid04.zip`. Tiene que contener `results/fabrid/comparacion04/`.

**Pasos:**

1. Probar con `MODO_PRUEBA = True` y **Run All** (unos minutos: 1 época, 8 imágenes de train y 30 de valid; no abre test).
2. Corrida real: `MODO_PRUEBA = False` y **Save Version → Save & Run All (Commit)**. Estimado: 1–1,5 h de GPU.
3. Al terminar, en *Output*: `results_e3_yolo26n_seg.zip` (validación y test: pesos, métricas, mapas y puntajes por imagen) y los dos notebooks ejecutados.

Si una corrida se corta, agregar su Output con **Add Input** y volver a correr: el 04 reutiliza los pesos y el banco ya calculados."""


# ===== Parámetros: ya fijados para la corrida real =====
MODELO = "yolo26n-seg.pt"
MODO_PRUEBA = False      # corrida real
RAMA = "yolo26-seg"      # rama del repo a usar


# Cada notebook instala sus versiones fijas (ultralytics==8.4.215, que ya trae YOLO26-seg); acá sólo papermill.
PAQUETES = "papermill"

import os, subprocess, sys, shutil, glob, json, zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "tp_final_vision"
INPUT = Path("/kaggle/input")
SUFIJO = "_" + Path(MODELO).stem.replace("-", "_") + ("_prueba" if MODO_PRUEBA else "")
ZIP_RESULTADOS = f"results_e3{SUFIJO}"

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

if not REPO.exists():
    sh(f"git clone --depth 1 -b {RAMA} https://github.com/victoriapersico/tp_final_vision.git {REPO}")
else:
    sh(f"git -C {REPO} pull")
sh(f"git -C {REPO} log --oneline -1")
sh(f"{sys.executable} -m pip install -q {PAQUETES}")

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")


# Los dos Input obligatorios se controlan antes de entrenar, para no perder una hora de GPU.
def es_export(path):
    return all((path / s / k).is_dir() for s in ("train", "valid", "test") for k in ("images", "labels"))

exports = sorted({p.parent for p in INPUT.rglob("train") if p.is_dir() and es_export(p.parent)})
referencia = [p.parent for p in INPUT.rglob("configuracion.json") if p.parent.name == "comparacion04"]
if not referencia:
    referencia = [z for z in INPUT.rglob("*.zip")
                  if "results/fabrid/comparacion04/configuracion.json" in zipfile.ZipFile(z).namelist()]
print("Export anotado de FabriD:", exports)
print("Validación de la versión 3 (YOLO11n-seg y PatchCore):", referencia)
if len(exports) != 1 or not referencia:
    raise RuntimeError("Faltan Input: el export anotado de FabriD v3 y la validación de la versión 3 "
                       "(results/fabrid/comparacion04). Ver la primera celda.")


# Si se agregó como Input el Output de una versión anterior de este notebook, se recupera la validación
# ya hecha: el 04 reutiliza los pesos y el banco de PatchCore si la configuración coincide.
for prev in glob.glob(f"/kaggle/input/**/results/fabrid/comparacion04{SUFIJO}", recursive=True):
    print("Recuperando la validación previa de", prev)
    shutil.copytree(prev, WORK / "results/fabrid" / Path(prev).name, dirs_exist_ok=True)


# Copia de cada notebook con los parámetros fijados y ejecución de punta a punta: primero el 04 (entrena y
# valida) y después el 04b (test, que en la prueba se reemplaza por 30 imágenes de valid).
PARAMETROS = {
    "04_comparacion_fabrid.ipynb": {"MODELO": MODELO, "MODO_PRUEBA": MODO_PRUEBA},
    "04b_test_fabrid.ipynb": {"MODELO": MODELO, "MODO_PRUEBA": MODO_PRUEBA, "ABRIR_TEST": not MODO_PRUEBA},
}

def preparar(notebook, parametros):
    nb = json.loads((REPO / "notebooks" / notebook).read_text(encoding="utf-8"))
    celda = next(c for c in nb["cells"] if c["cell_type"] == "code" and "MODO_PRUEBA =" in "".join(c["source"]))
    lineas = "".join(celda["source"]).splitlines(keepends=True)
    fijados = set()
    for i, linea in enumerate(lineas):
        for nombre, valor in parametros.items():
            if linea.startswith(f"{nombre} ="):
                lineas[i] = f"{nombre} = {valor!r}  # fijado por el lanzador de Kaggle" + chr(10)
                fijados.add(nombre)
    if fijados != set(parametros):
        raise RuntimeError(f"{notebook}: no se encontraron los parámetros {set(parametros) - fijados}")
    celda["source"] = "".join(lineas)
    print(notebook, "|", "".join(l for l in lineas if "lanzador de Kaggle" in l))
    entrada = REPO / "notebooks" / f"_kaggle_{notebook}"
    entrada.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    return entrada

import papermill as pm
try:
    for notebook, parametros in PARAMETROS.items():
        salida = WORK / f"{Path(notebook).stem}_ejecutado{SUFIJO}.ipynb"
        print("Notebook ejecutado en", salida)
        pm.execute_notebook(str(preparar(notebook, parametros)), str(salida), cwd=str(REPO / "notebooks"),
                            log_output=True, kernel_name="python3")
finally:
    # Aunque falle a mitad de camino, se empaqueta lo que se haya llegado a calcular: la validación
    # (comparacion04_yolo26n_seg) y el test (comparacion04_test_yolo26n_seg) del modelo.
    carpetas = sorted(p for p in (WORK / "results/fabrid").glob(f"comparacion04*{SUFIJO}") if p.is_dir())
    with zipfile.ZipFile(WORK / f"{ZIP_RESULTADOS}.zip", "w", zipfile.ZIP_DEFLATED) as archivo:
        for carpeta in carpetas:
            for f in sorted(carpeta.rglob("*")):
                if f.is_file():
                    archivo.write(f, f.relative_to(WORK))
    # Los ZIP que arma cada notebook tienen lo mismo: se borran para no duplicar el Output.
    for z in (WORK / f"results_fabrid04{SUFIJO}.zip", WORK / f"results_fabrid04_test{SUFIJO}.zip"):
        z.unlink(missing_ok=True)
    print("Resultados en", WORK / f"{ZIP_RESULTADOS}.zip", "con", [c.name for c in carpetas])

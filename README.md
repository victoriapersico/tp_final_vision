# ReWear AI

Trabajo Práctico Final de Visión Artificial (I308, UdeSA) de cuatro estudiantes de tercer año de Ingeniería en Inteligencia Artificial. Investigamos cómo detectar y localizar defectos visuales pequeños (agujeros y manchas) en fotos de prendas usadas y en paños industriales.

Comparamos dos paradigmas: **detección supervisada** con YOLO, que aprende de defectos anotados, y **detección de anomalías** con PatchCore, que aprende sólo de tela sana. También medimos cuánto se pierde al reducir la foto y si procesarla por *tiles* a resolución nativa lo evita. No se busca construir una aplicación comercial.

Antes de trabajar en el repo, leer [`notes/AGENTS.md`](notes/AGENTS.md), con el alcance y las decisiones compartidas del equipo.

## Resultados principales

Todas las cifras están en [`reports/tabla_comparativa.md`](reports/tabla_comparativa.md), que se regenera con `python scripts/generate_comparison_table.py` a partir de los archivos del repo. El diseño de cada experimento quedó fijado en [`reports/protocolo_experimental.md`](reports/protocolo_experimental.md) antes de correrlo. En todos los casos, umbrales y configuraciones se eligieron en valid, y test se evaluó una sola vez.

- **Procesar por tiles es la mejora más clara (E1).** En CISUTAC test, con YOLO26n y media de tres semillas, el mAP@0.5 es:
  - Holes: 0,135 con tiles de 640 (A3), contra 0,083 con la foto a 1280 (A1) y 0,043 con la foto a 640 (A0).
  - Spots: 0,109 con A3, contra 0,060 con A1 y 0,027 con A0.
  - La A3 gana en cada semilla. A cambio, tarda unas 10 veces más por foto.
- **El modelo ve los defectos, pero su confianza no los ordena.** El análisis de errores muestra que la A3 de Holes toca el 87 % de los agujeros entre sus candidatas. Tres intentos de corregir eso no mejoraron la A3 en valid: negativos difíciles por tile (02d), negativos desde falsas alarmas por foto (02f) y un verificador de segunda etapa (E6). Los tres bajan las alucinaciones pero empeoran el encuadre de las cajas.
- **PatchCore depende de que «lo normal» sea parejo.** Medido en AUROC:
  - tela industrial homogénea (RAW-FABRID, E2): 0,902 por patch;
  - FabriD, en el mismo test que un segmentador supervisado (E3): 0,643 por imagen, contra 0,874 de YOLO11n-seg;
  - prendas completas de CISUTAC Spots (E5): 0,490 por tile, contra 0,752 de YOLO.
- **Alerta por imagen (E7, análisis adicional).** Con la regla «posible defecto: revisar imagen», la A3 toca el defecto anotado en el 47 % de las fotos de Holes valid y en el 55 % de Spots test. La foto reducida (A0) lo hace en el 28 % y el 18 %.

## Mapa de experimentos

Cada notebook tiene su versión ejecutada, con salidas y conclusiones, en `notebooks/ejecutados/`. Los resultados que se versionan están en `reports/`, cada carpeta con un README que explica cómo regenerarlos. El estado detallado y lo pendiente están en [`docs/mapa_entrega.md`](docs/mapa_entrega.md).

| Exp. | Pregunta | Datos | Notebook o script | Resultados |
|---|---|---|---|---|
| EDA | Qué datos hay y qué riesgos tienen | Los cuatro datasets | `01_eda_datasets_rewear_ai` | `reports/dataset_audit.md`, `reports/eda_*`, `reports/<dataset>/` |
| E1 | Foto reducida, más resolución o tiles | CISUTAC Holes y Spots | `02` (variantes, YOLO11n), `02b` (más épocas), `02c` (3 semillas y test, YOLO26n) | `reports/cisutac/predicciones_bloque_a/`, `reports/cisutac/semillas/` |
| Errores | Por qué el mAP de la A3 es bajo | CISUTAC | `scripts/analyze_detection_errors.py` | `reports/cisutac/errores/` |
| Mejoras | Corregir la confianza de la A3 | CISUTAC Holes | `02d`, `02f` (negativos difíciles), `02e` (verificador, E6) | `reports/cisutac/mineria_fotos/`, `reports/cisutac/verificador/` |
| E2 | Anomalías en tela industrial | RAW-FABRID | `03_anomalias_raw_fabrid` | `notebooks/ejecutados/03_anomalias_raw_fabrid_resultados.ipynb` |
| E3 | Supervisado vs. anomalías en el mismo test | FabriD v3 | `04_comparacion_fabrid` (valid), `04b_test_fabrid` (test), `05_diagnostico_patchcore_fabrid` | `reports/fabrid/04_validacion_v3.json` y los notebooks ejecutados |
| E5 | PatchCore vs. YOLO sobre los mismos tiles | CISUTAC | `06_patchcore_cisutac` | `reports/cisutac/patchcore_vs_yolo/` |
| E7 | Alerta «posible defecto: revisar imagen» | CISUTAC | `scripts/alerta_por_imagen.py` | `reports/cisutac/alerta_por_imagen/` |

El E4 (transferencia FabriD → CISUTAC sin ajuste) figura en el protocolo pero no se corrió.

## Estructura

```text
tp_final_vision/
├── docs/        # datasets, guía conceptual para el oral, mapa de la entrega y consigna
├── kaggle/      # lanzadores para correr los notebooks en Kaggle (GPU)
├── notebooks/   # un notebook por experimento; ejecutados/ guarda las versiones corridas
├── notes/       # pautas del equipo (AGENTS.md) y plan del EDA
├── reports/     # protocolo, tabla comparativa y una carpeta de resultados por dataset
├── scripts/     # descarga de datos y regeneración de reportes y tablas
├── src/         # funciones reutilizables que usan notebooks y scripts
├── results/     # salidas pesadas de las corridas (pesos, predicciones); no se versiona
└── data/        # datos locales; nunca se versionan
```

Los pesos de los modelos y los ZIP de las corridas de Kaggle no están en el repo. Lo necesario para rehacer tablas y figuras sin GPU (predicciones, métricas y CSV) sí está en `reports/`.

## Instalación

```bash
git clone https://github.com/victoriapersico/tp_final_vision.git
cd tp_final_vision
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Preparar los datasets

Los datos no están incluidos en Git. Las instrucciones verificadas de descarga, licencia, tamaños y estructura están en [`docs/DATASETS.md`](docs/DATASETS.md).

Para CISUTAC se puede usar el script conservador:

```bash
python scripts/download_datasets.py holes
python scripts/download_datasets.py spots
```

El script conserva descargas parciales y no vuelve a bajar un dataset si encuentra su estructura completa. Las fuentes de Mendeley requieren descarga manual desde sus páginas oficiales.

Por defecto el código busca `data/` dentro del repositorio. Si los datos están en otra ubicación, configurar una sola variable:

```bash
export REWEAR_DATA_DIR="/ruta/local/a/data"
```

En Windows PowerShell:

```powershell
$env:REWEAR_DATA_DIR="C:\ruta\local\a\data"
```

## Ejecutar el EDA

Desde la raíz del repositorio:

```bash
jupyter lab notebooks/01_eda_datasets_rewear_ai.ipynb
```

Para regenerar el resumen cuantitativo:

```bash
python scripts/generate_eda_summary.py
```

El informe interpretativo está en [`reports/dataset_audit.md`](reports/dataset_audit.md) y los resultados estructurados en [`reports/eda_summary.json`](reports/eda_summary.json).

## Correr los experimentos en Kaggle

Los entrenamientos se corrieron en [Kaggle](https://www.kaggle.com), con GPU T4. Para eso hace falta una cuenta gratuita con el teléfono verificado, que habilita GPU e internet. Cada lanzador de `kaggle/` clona este repo, baja los datos de su fuente oficial y ejecuta un notebook. No hace falta subir datos ni copiar notebooks.

| Lanzador | Ejecuta | Accelerator |
|---|---|---|
| `kaggle_bloque_a.ipynb`, `kaggle_bloque_a_spots.ipynb` | `02_baseline_supervisado_cisutac` (E1) | GPU T4 x2 |
| `kaggle_semillas_holes.ipynb`, `kaggle_semillas_spots.ipynb` | `02c_semillas_cisutac` (E1, 3 semillas y test) | GPU T4 x2 |
| `kaggle_mejora_a3_holes.ipynb` | `02d_mejora_a3_cisutac` (negativos difíciles) | GPU T4 x2 |
| `kaggle_verificador_holes.ipynb`, `kaggle_verificador_spots.ipynb` | `02e_verificador_cisutac` (E6) | GPU T4 x2 |
| `kaggle_bloque_b.ipynb` | `03_anomalias_raw_fabrid` (E2) | None (CPU) |

El 02b, el 02f, el 04, el 04b, el 05 y el 06 se importan directamente en Kaggle: cada uno explica en su primera celda qué *Input* necesita. El paso a paso, los problemas conocidos y cómo retomar una corrida cortada están en [`kaggle/README.md`](kaggle/README.md).

## Regenerar reportes sin GPU

Estos scripts sólo leen archivos del repo, más las fotos de CISUTAC en `data/` cuando dibujan ejemplos. Tardan segundos o pocos minutos en CPU.

| Script | Produce |
|---|---|
| `scripts/generate_comparison_table.py` | `reports/tabla_comparativa.md` y `.csv` (no necesita datos) |
| `scripts/analyze_detection_errors.py`, `scripts/detection_error_checks.py` | `reports/cisutac/errores/` (comandos en su README) |
| `scripts/alerta_por_imagen.py` | `reports/cisutac/alerta_por_imagen/` (E7) |
| `scripts/generate_*_eda.py`, `scripts/generate_eda_summary.py` | Reportes del EDA en `reports/` |

## Reproducibilidad del equipo

- Usar las mismas versiones y estructuras documentadas en `docs/DATASETS.md`.
- Ejecutar comandos desde la raíz del repositorio.
- Configurar `REWEAR_DATA_DIR` si los datos no están en `./data`.
- No modificar originales ni anotaciones oficiales.
- Registrar splits derivados y semillas antes de entrenar.
- No comparar directamente métricas de tareas o dominios incompatibles.

## Licencias

El código y los datos tienen licencias independientes. Los seis datasets auditados declaran CC BY 4.0; cada uso debe conservar la atribución a sus autores y citar la fuente oficial. Consultar [`docs/DATASETS.md`](docs/DATASETS.md) antes de redistribuir cualquier material.

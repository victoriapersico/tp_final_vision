# Lanzadores de Kaggle

Cada lanzador clona este repo (rama indicada en `RAMA`), baja los datos de su fuente oficial y ejecuta un notebook de `notebooks/` con papermill. No tienen lógica propia: para cambiar un experimento se edita el notebook, no el lanzador.

## Corridas pendientes (YOLO26n)

Corren en este orden de prioridad. Kaggle permite **2 sesiones con GPU a la vez**, así que conviene lanzar 1 y 2 juntas y la 3 cuando termine alguna.

| # | Lanzador | Ejecuta | Qué produce | GPU estimada |
|---|---|---|---|---|
| 1 | `kaggle_semillas_holes.ipynb` | `notebooks/02c_semillas_cisutac.ipynb` con Holes | A0, A1 (1280) y A3 con semillas 0, 1 y 2, en valid y **test** (incluye el test de Holes que faltaba) | ~1–1,5 h |
| 2 | `kaggle_semillas_spots.ipynb` | lo mismo con Spots | ídem | ~1–1,5 h |
| 3 | `kaggle_mejora_a3_holes.ipynb` | `notebooks/02d_mejora_a3_cisutac.ipynb` con Holes | A3 con negativos sorteados vs. negativos difíciles (100 % y 50 %), sólo valid | < 1 h |
| 4 | `kaggle_verificador_holes.ipynb` | `notebooks/02e_verificador_cisutac.ipynb` con Holes | Verificador de segunda etapa sobre la A3 (E6): dos A3 por pliegue, verificador y ablaciones, sólo valid | ~1–1,5 h |
| 5 | `kaggle_verificador_spots.ipynb` | lo mismo con Spots | ídem | ~1–1,5 h |
| 6 | `kaggle_e3_yolo26seg.ipynb` | `notebooks/04_comparacion_fabrid.ipynb` y después `04b_test_fabrid.ipynb`, con `MODELO = "yolo26n-seg.pt"` | E3 con YOLO26n-seg: validación, umbral y una evaluación en el test común contra PatchCore y YOLO11n-seg, con las métricas del Cuadro V y las diferencias pareadas. **Necesita dos Input**: ver [E3 con YOLO26n-seg](#e3-con-yolo26n-seg-lanzador-6) | ~1–1,5 h |

Todos ya tienen `MODO_PRUEBA = False`: no hay que tocar nada. Del 1 al 5 usan `RAMA = "sofi"`; el 6 usa `RAMA = "yolo26-seg"`.

## Cómo lanzarlos

**Forma recomendada (la que usamos siempre):**

1. Descargar el `.ipynb` del lanzador desde GitHub (rama `sofi`, carpeta `kaggle/`): botón *Download raw file*.
2. En Kaggle: *Create → New Notebook → File → Import Notebook → File* y subir el archivo.
3. Panel derecho → *Session options*: **Accelerator = GPU T4 x2** e **Internet = On**.
4. *Save Version* → *Save & Run All (Commit)* → en *Advanced Settings* elegir *Run with GPU for this session* → *Save*. Sigue corriendo aunque se cierre la compu.
5. Al terminar, en la pestaña *Output*: descargar el ZIP (`results_semillas_<dataset>.zip` o `results_mejora_a3_holes.zip`) y el notebook ejecutado (`02c_..._ejecutado_<dataset>.ipynb` / `02d_...`).

**Alternativa sin descargar archivos:** crear un notebook nuevo (*New Notebook*), borrar la celda de ejemplo y pegar una sola línea con el `.py` equivalente, por ejemplo para Holes:

```python
import urllib.request; exec(urllib.request.urlopen('https://raw.githubusercontent.com/victoriapersico/tp_final_vision/sofi/kaggle/kaggle_semillas_holes.py').read().decode())
```

(cambiar `kaggle_semillas_holes.py` por `kaggle_semillas_spots.py`, `kaggle_mejora_a3_holes.py` o `kaggle_verificador_<dataset>.py`). Después seguir desde el paso 3.

**Opcional, verificador sin reentrenar la A3:** si se agrega con *Add Input* el Output del 02 (`results_bloque_a_<dataset>.zip`), del 02c (`results_semillas_<dataset>.zip`, su semilla 0 es la misma A3) o del 02d (`results_mejora_a3_holes.zip`), el 02e reutiliza la A3 de referencia y sólo entrena las dos A3 por pliegue.

**Opcional, semilla 0 sin reentrenar:** si alguien tiene el Output de la corrida YOLO26 del notebook 02 (la de Pepo, `results_bloque_a_<dataset>.zip`), agregarlo con *Add Input* antes de lanzar 1 y 2. La semilla 0 reutiliza esos pesos; si no está, se reentrena con la misma semilla.

## Qué hacer con los resultados

- Descomprimir los ZIP en la raíz del repo (crean `results/…`, que no se versiona).
- Guardar los notebooks ejecutados en `notebooks/ejecutados/` y commitearlos.
- Las tablas resumen quedan en `results/cisutac/bloque_a/semillas/` (02c) y `results/cisutac/bloque_a/mejora_a3/holes/` (02d); conviene copiar los CSV chicos a `reports/cisutac/` para versionarlos.

## E3 con YOLO26n-seg (lanzador 6)

`kaggle_e3_yolo26seg.ipynb` repite el E3 con YOLO26n-seg en lugar de YOLO11n-seg. No hay notebooks duplicados: el 04 y el 04b tienen el parámetro `MODELO` (por defecto `yolo11n-seg.pt`), y con otro modelo escriben en carpetas con su nombre (`results/fabrid/comparacion04_yolo26n_seg/` y `comparacion04_test_yolo26n_seg/`), así no pisan los resultados de YOLO11n-seg. La receta es la misma: entrada 640, hasta 100 épocas con paciencia 30, mismas imágenes de train con las normales como máscaras vacías, umbral elegido en valid y mismo test común (85 normales y 278 con defectos). PatchCore y los splits no cambian. Los notebooks instalan `ultralytics==8.4.215`, que ya incluye YOLO26-seg.

**Input obligatorios (Add Input).** El lanzador controla que estén los dos antes de entrenar y frena si falta alguno:

1. El export anotado de FabriD v3 (`fabrid-v3-export-anotado`), el mismo que usaron el 04 y el 04b.
2. La validación de la versión 3 con YOLO11n-seg y PatchCore: el Output del notebook de Kaggle `victoriaprsico/04-comparacion-fabrid` (versión 3) o un dataset con `results_fabrid04.zip`. Tiene que contener `results/fabrid/comparacion04/`. Si quien lanza no es la dueña de ese notebook, ella tiene que compartirlo o subir el ZIP como dataset.

**Pasos:**

1. Importar `kaggle_e3_yolo26seg.ipynb` (rama `yolo26-seg`) como en [Cómo lanzarlos](#cómo-lanzarlos) y agregar los dos Input.
2. **Primero, la prueba:** cambiar `MODO_PRUEBA = True` y **Run All**. Tarda unos minutos: 1 época con 8 imágenes de train, y el 04b corre sobre 30 imágenes de valid, sin abrir test. Sirve para comprobar que los Input se detectan y que nada falla.
3. Corrida real: volver a `MODO_PRUEBA = False` y **Save Version → Save & Run All (Commit)**.
4. Al terminar, en *Output*:
   - `results_e3_yolo26n_seg.zip`, con la validación (pesos, banco de PatchCore, mapas de valid y umbrales) y el test (métricas, `puntajes_imagen.csv`, `intervalos_fuente.json`, `cuadro_v.csv`, `control_cuadro_v.csv` y mapas de YOLO26n-seg);
   - `04_comparacion_fabrid_ejecutado_yolo26n_seg.ipynb` y `04b_test_fabrid_ejecutado_yolo26n_seg.ipynb`.

**Qué reporta el 04b.** Para YOLO26n-seg, YOLO11n-seg y PatchCore: AUROC por imagen con IC 95 %, AUROC por píxel, AUPRO@0.3, Dice e IoU. Agrega las diferencias pareadas de AUROC por imagen YOLO26n-seg − PatchCore, YOLO26n-seg − YOLO11n-seg y, como control, YOLO11n-seg − PatchCore, con bootstrap agrupado por `source_id` (2000 réplicas, semilla 20261122, igual que antes). YOLO11n-seg y PatchCore se evalúan con los pesos, el banco y los umbrales de la versión 3. El 04b comprueba que el banco de PatchCore que reajusta el 04 sea idéntico al de la versión 3 y que las métricas de test de los dos reproduzcan el Cuadro V (`control_cuadro_v.csv`).

**Sobre el protocolo.** El lanzador abre test justo después de valid, sin una revisión en el medio, porque no se elige nada mirando valid: la receta es la de YOLO11n-seg y el umbral sale de la regla automática del 04 (Dice máximo en valid).

**Con los resultados:** guardar los dos notebooks ejecutados en `notebooks/ejecutados/` y copiar los CSV y JSON chicos del test (`cuadro_v.csv`, `control_cuadro_v.csv`, `intervalos_fuente.json` y `metricas_test.json`) a `reports/fabrid/` para versionarlos.

## Prueba interactiva: falsas alarmas por foto en Holes (02f)

El notebook [`notebooks/02f_mineria_falsas_alarmas_holes.ipynb`](../notebooks/02f_mineria_falsas_alarmas_holes.ipynb)
es una alternativa **exploratoria** al 02d. Usa las predicciones fusionadas de A3 sobre las fotos de **train**
para proponer negativos difíciles; compara sólo en **valid** y nunca abre test. No es un lanzador para
ejecutar de una vez antes de revisar candidatos.

1. Descargar ese `.ipynb` desde GitHub e importarlo en un notebook nuevo de Kaggle; GPU T4 x2 e Internet On.
2. Opcional: en *Add Input*, agregar el Output anterior con `results_mejora_a3_holes.zip` (también sirve
   `results_semillas_holes.zip` o `results_bloque_a_holes.zip`). Recupera los pesos de A3 para evitar
   reentrenarla; si no está, el notebook entrena la misma referencia.
3. Ejecutar en orden hasta **Revisión visual**. En `contacto_*.png`, la caja roja marca la detección
   que cayó en un tile sin caja anotada. Revisar los candidatos que se usarían como negativos difíciles.
4. En **Decisión humana**, escribir los ID dudosos en `DESCARTAR_IDS` y poner `REVISION_CONFIRMADA = True`.
   Ejecutar esa celda y la última. Guardar la versión final para conservar el notebook ejecutado.
5. Descargar `results_mineria_fotos_holes.zip`, `metricas_valid.csv`, `delta_map_valid.csv`,
   `candidatos_train.csv` y el notebook ejecutado desde *Output*.

Revisar un candidato no cambia sus etiquetas; los ID descartados se excluyen únicamente del entrenamiento
de esta prueba. Si los resultados de valid mejoran, repetir con más semillas antes de decidir sobre test.

## Problemas conocidos

- **Corrida en "Queued" durante horas.** Nos pasó al lanzar desde la cuenta de Sofía el 26–27/11: varias versiones quedaron en *Queued* y, al cancelarlas, en *Cancelling…* por horas, mientras una sesión interactiva con GPU arrancaba en segundos. No encontramos la causa (la cuenta tiene el teléfono verificado y cuota libre). Si pasa, probar desde otra cuenta.
- **Límite de 2 sesiones con GPU.** Si aparece *GPU Session cap reached*, esperar a que termine una corrida.
- **Si una corrida se corta** (límite de 12 h o error), agregar su Output con *Add Input* y volver a lanzar: los notebooks reutilizan lo que ya está en `results/`.

## Lanzadores anteriores

| Lanzador | Ejecuta |
|---|---|
| `kaggle_bloque_a.ipynb` | notebook 02 (CISUTAC), con `DATASET` y `MODO_PRUEBA` a elegir |
| `kaggle_bloque_a_spots.ipynb` | notebook 02 para Spots con evaluación en test |
| `kaggle_bloque_b.ipynb` | notebook 03 (RAW-FABRID, CPU) |
| `kaggle_semillas.ipynb` | notebook 02c con parámetros a elegir (por defecto `MODO_PRUEBA = True`) |

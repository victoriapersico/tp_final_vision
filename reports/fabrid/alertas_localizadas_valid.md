# Alertas localizadas en FabriD: análisis adicional de validación

Este análisis usa únicamente los 375 mapas de **validación** guardados por el
notebook 04, el manifiesto agrupado y las máscaras del export anotado FabriD v3.
No entrena modelos ni consulta test. Para reproducirlo se necesita el export
anotado de FabriD v3 en `data/fabrid_v3/annotations_export/` y el ZIP del
[Output de la versión 3 del notebook 04](https://www.kaggle.com/code/victoriaprsico/04-comparacion-fabrid?scriptVersionId=372676240)
en `results/fabrid/results_fabrid04_valid_v3.zip` (procedencia y SHA-256 en
`reports/fabrid/04_validacion_v3.json`). Desde la raíz del proyecto, ejecutar
`python3 scripts/analyze_fabrid_alerts.py`; la tabla completa queda en
`reports/fabrid/alertas_localizadas_valid.csv`.

## Definiciones

- Una **marca emitida** significa que hay al menos un píxel del mapa con
  puntaje igual o superior al umbral global del método. No requiere conocer
  la anotación; así se podría aplicar la regla a una imagen nueva.
- Un **defecto localizado correctamente** requiere que algún componente conexo de esos
  píxeles alcance **IoU ≥ 0,25** con algún componente conexo de la máscara
  anotada. La IoU compara área de intersección con área de unión. Esta
  tolerancia admite imprecisión sin que baste con tocar mínimamente el defecto;
  una región inmensa queda penalizada por su área. Como análisis de
  sensibilidad se informa además **IoU ≥ 0,10**.
- Las regiones se forman con conectividad de cuatro vecinos. La unión de
  máscaras de instancia ponderadas por confianza de YOLO y el mapa de
  distancias de PatchCore siguen la definición del notebook 04. Se usa el
  mismo criterio espacial para ambos, con un umbral de puntaje distinto por
  método. Si una marca cae sólo fuera del defecto, la imagen defectuosa
  tiene una marca equivocada y **no** cuenta como detectada correctamente.
- Se cuentan **imágenes**: cada imagen aporta como máximo un acierto, aunque
  contenga varios defectos. Entre las 93 sanas de validación, cualquier
  marca emitida es una alerta errónea; el denominador de localización son las 282
  defectuosas. Las variantes de una misma captura pueden estar relacionadas;
  los conteos son descriptivos, no intervalos de confianza independientes.

## Resultados descriptivos en validación

Los cortes «hasta X % sanas» se calcularon sólo con el puntaje máximo de
cada imagen sana de validación para permitir como máximo ese porcentaje de
alertas erróneas. Se fija para el análisis adicional de **YOLO11n-seg en FabriD**
el escenario de hasta **10 %** de sanas alertadas: umbral global del mapa
**0,19231513142585754** (se marca un píxel si su puntaje es mayor o igual),
con **IoU ≥ 0,25** para contar el defecto como correctamente localizado.
Los otros cortes son escenarios de sensibilidad, no selecciones finales.
«Dice previo» conserva el umbral usado por el análisis
original de segmentación, elegido para Dice de píxeles y no para esta tarea.

| Método y corte | Sanas alertadas / 93 | Defectuosas con alguna marca / 282 | Correctamente localizadas IoU ≥ 0,25 / 282 | Localizadas IoU ≥ 0,10 / 282 |
|---|---:|---:|---:|---:|
| YOLO11n-seg, Dice previo | 10 | 246 | 198 | 227 |
| YOLO11n-seg, hasta 5 % sanas | 4 | 179 | 153 | 164 |
| **YOLO11n-seg, corte fijado: hasta 10 % sanas** | **9** | **235** | **190** | **213** |
| YOLO11n-seg, hasta 20 % sanas | 18 | 267 | 212 | 243 |
| PatchCore, Dice previo | 64 | 245 | 43 | 96 |
| PatchCore, hasta 5 % sanas | 4 | 23 | 1 | 1 |
| PatchCore, hasta 10 % sanas | 9 | 64 | 9 | 14 |
| PatchCore, hasta 20 % sanas | 18 | 91 | 19 | 27 |

Con el corte fijado en validación,
YOLO localiza un defecto en **190/282 (67,4 %)** imágenes con IoU ≥ 0,25,
y en **213/282 (75,5 %)** con la tolerancia exploratoria IoU ≥ 0,10;
**9/93 (9,7 %)** sanas reciben
alerta. Estas cifras corresponden a textiles FabriD, no a prendas usadas
CISUTAC. La discrepancia entre «con alguna marca» y «correctamente localizadas» muestra por qué
no basta con detectar cualquier zona de la foto.

Se inspeccionaron visualmente ejemplos de validación próximos a IoU 0,10 y
0,25, superponiendo máscara anotada y predicción. Cerca de 0,10 aparecieron
marcas alargadas sobre costuras que tocaban sólo una fracción pequeña del
defecto. Por eso se prefiere 0,25 como criterio principal y se conserva 0,10
para mostrar la sensibilidad; esta inspección cualitativa no es una nueva
anotación del dataset ni demuestra que todos los casos cercanos al corte sean
correctos.

Esta elección cierra únicamente el análisis adicional de **YOLO en FabriD**;
no fija umbrales para PatchCore ni para los modelos de CISUTAC. Si se incorpora
al informe, declarar que el análisis y esta elección se formularon después
de la evaluación principal de test. No reajustar estos criterios mirando
test ni presentar este corte como una decisión de producto. El repositorio
local contiene los mapas de validación, no los resultados de test de este
análisis.

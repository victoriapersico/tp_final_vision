# ReWear AI — Protocolo experimental preliminar

**Versión:** 12/11/2026 · **Estado:** listo para revisión del equipo; todavía no se entrenaron modelos.

## 1. Pregunta central

¿Conservar el detalle mediante *tiles* mejora la localización de agujeros y manchas pequeños en prendas usadas frente a reducir la foto completa, y qué se aprende al comparar detección supervisada con PatchCore dentro de dominios compatibles?

> **Tile:** recorte de una imagen grande que permite analizarla sin achicar tanto el defecto.  
> **PatchCore:** método que aprende cómo se ve una tela normal y marca como anómala una zona distinta de ese patrón.

## 2. Experimentos fijados

| ID | Tarea y dataset | Entrenamiento | Evaluación independiente | Salida y unidad | Métricas principales |
|---|---|---|---|---|---|
| E1-H | Detección de agujeros, CISUTAC Holes | 300 capturas originales | valid 43; test 64 | Cajas por captura y por defecto | precision, recall, F1, mAP@0.5, mAP@0.5:0.95 y AP/recall por tamaño |
| E1-S | Detección de manchas, CISUTAC Spots | 361 capturas originales | valid 59; test 66 | Cajas por captura y por defecto | Las mismas que E1-H |
| E2 | Anomalías, RAW-FABRID | 14.196 patches `train/good` | 4.969 `test/good` + 687 `test/defect` | Puntaje por patch y mapa por píxel | AUROC patch, AUROC píxel y AUPRO |
| E3 | Segmentación vs. anomalías, FabriD | Split agrupado; sólo 607 normales concordantes para PatchCore | Test común: 85 normales + 278 defectuosas | Puntaje por imagen y mapa binario por píxel | AUROC imagen/píxel, AUPRO, IoU y Dice binarios; métricas por clase sólo para el segmentador |
| E4 | Transferencia a prendas, sin ajuste | Modelo industrial ya entrenado | Test congelado de CISUTAC | Salida convertida a cajas si corresponde | Mismas métricas de detección antes y después del cambio de dominio |
| E5 | PatchCore vs. YOLO por tiles, CISUTAC Spots (Holes después del issue #7) | PatchCore: 1.000 tiles sanos de fotos de train. YOLO: el del E1-S, sin reentrenar | valid 59 (escala, τ y umbral de PatchCore); test 66, una vez | Puntaje por tile de 256 px y cajas por defecto | AUROC por tile y dentro de cada foto; mAP@0.5, AP_small y recall por tamaño a IoU 0,1/0,3/0,5 |
| E6 | Verificador de segunda etapa sobre la A3, CISUTAC Holes y Spots | Candidatas de train fuera de pliegue (2 pliegues por fecha) | valid para el criterio; test una vez, junto con el issue #7 | Cajas por captura y por defecto (las de la A3, repuntuadas) | Diferencia pareada de mAP@0.5 contra la A3; AP_small, recall por tamaño y Δ mAP por tipo de error |

Los manifiestos son `reports/cisutac/cis5_split_propuesto.csv` y `reports/fabrid/fab4_split_agrupado.csv`. Los originales y sus particiones oficiales no se modifican.

### E5 — PatchCore contra YOLO en CISUTAC (agregado el 29/11/2026, antes de abrir test)

Propuesta del tutor. CISUTAC no tiene prendas sanas, así que el tile hace de imagen: dentro de cada foto hay muchos tiles sin defectos. Código en `src/cisutac_patchcore.py` y `notebooks/06_patchcore_cisutac.ipynb`. Los valores elegidos en valid quedan en `reports/cisutac/patchcore_vs_yolo/<dataset>/configuracion_congelada.json`.

- **Tiles.** Grilla de SAHI con 20 % de solapamiento.
  - Tela: desvío local de gris mayor a 3 en una ventana de 9×9. El fondo de las fotos está difuminado y no tiene textura.
  - Se descartan los tiles con menos de 25 % de tela, para los dos modelos.
  - Tile **sano:** ninguna caja a menos de 64 px. Tile **con defecto:** contiene al menos la mitad de una caja. El resto no se usa.
- **PatchCore.** `anomaly_baseline.PatchCore` sin cambios (ResNet18, coreset 1 %).
  - El banco tiene 1.000 tiles sanos de **fotos de train**, repartidos entre fotos con semilla 2026.
  - Dos escalas: tile de 256 a resolución nativa (×1) y tile de 512 reducido a 256 (×0,5).
- **YOLO.** Las predicciones guardadas del E1-S (A3 tiles640 neg0, elegida en valid; A0 como referencia), con sus umbrales de valid. No se reentrena ni se vuelve a inferir.
- **Criterios fijados antes de mirar test:**
  1. Escala: la de mayor AUROC por tile en valid. Si empatan a 3 decimales, ×0,5, que es la más barata.
  2. τ (umbral del mapa para formar cajas): entre los percentiles 90, 95, 98, 99, 99,5 y 99,9 del mapa en valid, el de mayor mAP@0.5. Si empatan a 3 decimales, el más alto.
  3. Umbral de puntaje: F1 máximo en valid, como en el E1.
  4. Control: YOLO con el mismo filtro de fondo aplicado a sus cajas, con umbral elegido en valid.
- **Comparación 1, por tile.** Se evalúan los mismos tiles de 256 px para los dos modelos.
  - Puntaje de PatchCore: máximo del mapa en el tile. Puntaje de YOLO: confianza máxima de sus cajas con centro en el tile, o 0 si no hay ninguna.
  - Se reporta AUROC con IC por bootstrap agrupado por foto, la diferencia pareada con su IC y el AUROC dentro de cada foto.
- **Comparación 2, por defecto.** Las componentes conexas del mapa ≥ τ se convierten en cajas y se evalúan con `detection_eval`, igual que el E1. Se suma recall a IoU 0,1 y 0,3, porque el mapa tiene una resolución de unos 8 px.
- **Test:** una sola vez, después de commitear la configuración congelada y este apartado. El E5 no cambia el umbral ni la elección de YOLO del E1.

### E6 — Verificador de segunda etapa (agregado el 3/12/2026, antes de correrlo)

Motivación: el diagnóstico del issue #5 mostró que la A3 ve casi todos los agujeros entre sus candidatas, pero su confianza no separa aciertos de alucinaciones ni de cajas mal encuadradas. Código en `src/verificador.py` y `notebooks/02e_verificador_cisutac.ipynb`.

- **Primera etapa:** la A3 (YOLO26n, tiles de 640, 20 % de solapamiento; neg 1 en Holes, neg 0 en Spots). Se repuntúan sus 100 candidatas más confiables por foto, las mismas que cuenta el mAP.
- **Segunda etapa:** ResNet18 de ImageNet con un 4.º canal que marca la caja. Ve un recorte de la original de 3 veces el lado de la caja (mínimo 16 px), llevado a 128 px, y estima el IoU de la caja con el defecto más cercano.
- **Datos del verificador:** train se parte en 2 pliegues sin cortar fechas; una A3 por pliegue propone sobre el otro. La época se elige con el 15 % de las fotos de train que quedan afuera. Valid no se usa para entrenarlo.
- **Puntaje:** `conf^0,5 · p^0,5` (α = 0,5, fijado antes de correr). Las cajas no cambian. El umbral de confianza se elige en valid con máximo F1, como en el E1.
- **Ablaciones (sólo explican, no eligen):** α = 1, recorte ×1,25 (sin contexto) y objetivo binario (IoU ≥ 0,5).
- **Criterio:** la variante principal mejora si el IC 95 % de la diferencia pareada de mAP@0.5 por foto en valid (1.000 remuestreos de fotos) queda entero sobre 0. Si se cumple, se congela y se evalúa en test una sola vez, junto con el YOLO final del issue #7. Si no, se informa como resultado negativo.
- **Resultado (4/12/2026, Holes, valid):** no se cumple. La A3 + verificador pasa de 0,226 a 0,241 de mAP@0.5, con una diferencia pareada de +0,015 (IC 95 %: −0,033 a +0,067). Baja el Δ mAP por alucinaciones (0,158 → 0,078) pero sube el de localización (0,095 → 0,166). No se evalúa en test ni se corre Spots. Detalle en `notebooks/ejecutados/02e_verificador_cisutac_ejecutado_holes.ipynb` y `reports/cisutac/verificador/holes/`.

## 3. Comparación principal de resolución

En E1 se entrenará el mismo detector base, inicialmente **YOLO11n**, bajo dos condiciones:

1. **Imagen completa:** lado mayor redimensionado a 640 px.
2. **Tiles:** entrenamiento e inferencia con recortes iniciales de 640 px y 20 % de solapamiento.

Tamaño de tile y solapamiento alternativos se eligen únicamente con validación. El test se usa una vez para la comparación final. Se mantiene igual el modelo, inicialización, cantidad de épocas y criterio de parada para que el cambio medido sea el procesamiento de escala.

Además de calidad, se informará tiempo por captura, número de tiles y memoria máxima cuando pueda medirse en el mismo hardware.

## 4. Qué significa «defecto pequeño»

La definición principal seguirá COCO: una caja es **small** si su área es menor a `32² px` en las coordenadas originales usadas para evaluar. Las predicciones de tiles o imágenes reducidas se remapean primero a la captura original.

Como análisis comprensible, también se reportará el lado equivalente `sqrt(área)` en tres grupos fijados antes de entrenar: `<16 px`, `16–32 px` y `>32 px`. No se cambiarán estos umbrales después de mirar el test.

## 5. Splits, independencia y casos excluidos

- **CISUTAC:** sólo 407 originales de Holes y 486 de Spots. Las copias 640×640 no cuentan como nuevas fotos. Split agrupado por día/sesión; si aparece evidencia de la misma prenda en días distintos se versiona el manifiesto antes del entrenamiento final.
- **RAW-FABRID:** patches de una misma `parent_raw` no son observaciones independientes. Intervalos de confianza y remuestreo se agrupan por madre; resultados también se desglosan por rollo. Las dos máscaras huérfanas se conservan pero se excluyen.
- **FabriD:** usar el split agrupado por `source_id`. Excluir los 19 casos ambiguos de normalidad. No usar derivados de una misma captura en lados distintos de train/test.
- **FabricSpotDefect:** sólo benchmark complementario de manchas. Las 2.300 versiones COCO y YOLO aumentadas representan los mismos ejemplos y nunca se reparten entre train/test. Las 36 imágenes sin cajas no se suponen sanas.
- **RISE:** no se usa: sólo hay 3 muestras locales, las etiquetas `holes`/`stains` son incompletas y no existen localizaciones.

> **Leakage o fuga:** ocurre cuando una foto, un recorte o una versión casi igual aparece en entrenamiento y test, haciendo que el resultado parezca mejor de lo que realmente es.

## 6. Selección y reproducibilidad

- Semilla base para splits y muestreo: **2026**.
- Comparación final supervisada: semillas **2026, 2027 y 2028** si el costo permite repetir; si se usa una sola, debe declararse como limitación.
- Umbral de confianza, umbral de anomalía, tamaño/solapamiento de tiles y parada temprana se eligen en **validación**, nunca en test.
- Reportar media y dispersión entre semillas; para RAW-FABRID, usar bootstrap agrupado por `parent_raw`.
- Guardar configuración, versión del dataset, manifiesto, semilla y hardware junto a cada resultado.

## 7. Cuándo una comparación es válida

- Supervisado vs. PatchCore sólo se compara directamente en **FabriD**, con las mismas imágenes de test y mapas binarios compatibles, y en **CISUTAC por tiles (E5)**, con los mismos tiles y las mismas fotos de test.
- `mAP` de un detector y `AUROC` de PatchCore contestan preguntas distintas; no se comparan como si una cifra mayor indicara un método mejor.
- En transferencia FabriD → CISUTAC se mapean `hole → agujero` y `stain → mancha`. La salida segmentada puede convertirse a cajas y evaluarse sin *fine-tuning* con las métricas CISUTAC.
- RAW-FABRID → CISUTAC queda exploratorio: al no tener prendas normales verificadas, CISUTAC no permite medir bien los falsos positivos de un detector de anomalías.

> **Domain shift o cambio de dominio:** el modelo se entrena con un tipo de imagen y luego ve imágenes tomadas en condiciones distintas, por lo que su rendimiento puede caer aunque el defecto tenga el mismo nombre.

## 8. Criterio de éxito y límites

La hipótesis principal se apoya si tiles mejora recall/AP de defectos pequeños en el mismo test sin un aumento de costo desproporcionado. Una mejora global sin mejora en defectos pequeños no confirma la hipótesis.

El protocolo no promete que un modelo industrial funcione sobre ropa usada. La transferencia mide esa dificultad; si las salidas no pueden transformarse de manera honesta a la misma unidad, se informa sólo como evidencia cualitativa.


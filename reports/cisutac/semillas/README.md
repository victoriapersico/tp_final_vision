# E1 con tres semillas (notebook 02c)

Resultados de `notebooks/02c_semillas_cisutac.ipynb`, corrido en Kaggle con YOLO26n, una vez por dataset. Los notebooks ejecutados, con sus conclusiones, están en `notebooks/ejecutados/02c_semillas_cisutac_ejecutado_holes.ipynb` y `..._spots.ipynb`.

El 02c no elige nada. Repite las tres variantes que responden la pregunta de escala, con la configuración congelada en el notebook 02:

- **A0:** foto completa a 640;
- **A1:** foto completa a 1280;
- **A3:** tiles de 640 con 20 % de solapamiento.

Cada variante se corre con las semillas 0, 1 y 2, en valid y en test. En test se usa el umbral de confianza que cada corrida eligió en valid.

| Archivo | Contenido |
|---|---|
| `<dataset>_por_semilla.csv` | Una fila por variante, semilla y split: métricas de `metricas.json` |
| `<dataset>_resumen.csv` | Media, desvío, mínimo y máximo entre semillas, por variante y split |
| `<dataset>_diferencias.csv` | A3 − A0 y A3 − A1 por semilla en mAP@0.5, AP_small y recall |
| `<dataset>_distancia_centro.csv` | AP por distancia entre centros (sección siguiente) por variante, semilla y split, con su media y desvío, y diferencias A3 − A0 y A3 − A1 con IC 95 % |

mAP@0.5 en test (media ± desvío):

| Variante | Holes | Spots |
|---|---:|---:|
| A0 | 0,043 ± 0,030 | 0,027 ± 0,012 |
| A1 | 0,083 ± 0,006 | 0,060 ± 0,010 |
| A3 | 0,135 ± 0,016 | 0,109 ± 0,002 |

La A3 supera a A0 y a A1 en cada semilla, en valid y en test. Las predicciones por caja y los pesos de estas corridas no están en el repo.

## AP por distancia entre centros (alternativa al IoU)

El tutor recomendó medir la detección también con la distancia entre centros. No se reentrenó ni se volvió a inferir nada: la métrica se calcula sobre los `predicciones.json` de estas mismas 36 corridas.

**Cómo se mide.** Cada defecto real tiene un lado equivalente l = √(ancho · alto). Una predicción es acierto si su centro está a una distancia ≤ k · l del centro del defecto. Lo demás es igual al mAP@0.5 de pycocotools:

- se usan las 100 predicciones más confiables por foto;
- se emparejan de forma voraz, por confianza descendente, y cada defecto se usa una sola vez;
- el AP se interpola en 101 puntos de recall.

Como hace pycocotools, una predicción no emparejada con área negativa se ignora. YOLO26n dio 4 cajas así entre 690.828, todas con confianza menor a 0,014. El código está en `src/detection_eval.py` (`match_by_criterion`, `average_precision`).

**Criterios:**

- **principal:** k = 0,5, fijado antes de mirar resultados; k = 0,25 y k = 1 se reportan para ver la sensibilidad;
- **secundario, «centro + tamaño»:** k = 0,5 y, además, el lado de la predicción entre 0,5 y 2 veces el del defecto.

El criterio secundario existe porque la distancia sola no controla el tamaño de la caja. Se fijó después de ver la A3 de YOLO11n en valid y antes de abrir test.

**Controles.** Con el mismo código y el criterio IoU ≥ 0,5 se recalculó el mAP@0.5 de las 36 corridas, y coincide con `<dataset>_por_semilla.csv` (pycocotools) con diferencia menor a 10⁻⁹. Si no coincidiera, el script se detiene. Los tests están en `tests/test_detection_eval.py`.

**Diferencias A3 − A0 y A3 − A1.** Se calculan por semilla, con IC del 95 % por bootstrap pareado agrupado por foto (`paired_bootstrap_ap`). El bootstrap replica el procedimiento de `paired_bootstrap_map` (`src/verificador.py`):

- las mismas fotos remuestreadas para las dos variantes;
- 1000 remuestreos;
- intervalo percentil y semilla 0.

Con el criterio IoU da exactamente lo mismo que esa función (está en los tests).

### Resultados en test (media ± desvío entre las 3 semillas)

**Holes** (64 fotos, 125 agujeros):

| Variante | mAP@0.5 (IoU) | Centro, k = 0,5 | Centro + tamaño | Centro, k = 0,25 | Centro, k = 1 |
|---|---:|---:|---:|---:|---:|
| A0 | 0,043 ± 0,030 | 0,094 ± 0,024 | 0,084 ± 0,019 | 0,055 ± 0,029 | 0,117 ± 0,024 |
| A1 | 0,083 ± 0,006 | 0,181 ± 0,018 | 0,175 ± 0,015 | 0,107 ± 0,020 | 0,219 ± 0,028 |
| A3 | 0,135 ± 0,016 | 0,237 ± 0,033 | 0,230 ± 0,031 | 0,160 ± 0,032 | 0,291 ± 0,041 |
| A3 − A0 | 0,092 ± 0,037 | 0,144 ± 0,038 | 0,146 ± 0,034 | 0,104 ± 0,050 | 0,174 ± 0,042 |
| A3 − A1 | 0,052 ± 0,017 | 0,057 ± 0,019 | 0,055 ± 0,018 | 0,053 ± 0,034 | 0,072 ± 0,015 |

**Spots** (66 fotos, 311 manchas):

| Variante | mAP@0.5 (IoU) | Centro, k = 0,5 | Centro + tamaño | Centro, k = 0,25 | Centro, k = 1 |
|---|---:|---:|---:|---:|---:|
| A0 | 0,027 ± 0,012 | 0,075 ± 0,008 | 0,053 ± 0,006 | 0,047 ± 0,011 | 0,093 ± 0,007 |
| A1 | 0,060 ± 0,010 | 0,121 ± 0,011 | 0,104 ± 0,009 | 0,084 ± 0,006 | 0,154 ± 0,011 |
| A3 | 0,109 ± 0,002 | 0,177 ± 0,006 | 0,159 ± 0,004 | 0,121 ± 0,011 | 0,212 ± 0,007 |
| A3 − A0 | 0,082 ± 0,014 | 0,102 ± 0,013 | 0,105 ± 0,009 | 0,074 ± 0,013 | 0,119 ± 0,013 |
| A3 − A1 | 0,050 ± 0,012 | 0,056 ± 0,016 | 0,055 ± 0,013 | 0,037 ± 0,017 | 0,058 ± 0,016 |

Semillas (de 3) en las que el IC 95 % de la diferencia en test no incluye el 0:

| Comparación | Holes, IoU | Holes, k = 0,5 | Holes, centro + tamaño | Spots, IoU | Spots, k = 0,5 | Spots, centro + tamaño |
|---|---:|---:|---:|---:|---:|---:|
| A3 − A0 | 3 | 3 | 3 | 3 | 3 | 3 |
| A3 − A1 | 1 | 0 | 0 | 3 | 2 | 2 |

Los valores de valid, cada semilla y los IC están en `<dataset>_distancia_centro.csv`.

### Lectura

- **Con la distancia entre centros todas las variantes suben.** En Holes test, la A3 pasa de 0,135 a 0,237. Una parte de lo que el IoU cuenta como error son cajas que caen sobre el defecto pero lo encuadran mal, como ya mostraba el diagnóstico de `../errores/`.
- **El orden A0 < A1 < A3 no cambia.** Las 120 diferencias por semilla (2 datasets × 2 splits × 2 comparaciones × 3 semillas × 5 criterios) son positivas.
- **A3 − A0 es claro.** En test, el IC excluye el 0 en las tres semillas de los dos datasets con IoU, con k = 0,5, con k = 1 y con centro + tamaño. Con k = 0,25 lo excluye en 2 de 3 semillas de Holes.
- **A3 − A1 es más chica y no siempre se distingue del 0.** En Holes test, el IC incluye el 0 en las tres semillas con k = 0,5 y en dos de tres con IoU. En Spots test, lo excluye en 2 de 3 semillas con k = 0,5 y en 3 de 3 con IoU.
- **Centro + tamaño queda cerca de la distancia sola** (Holes test, A3: 0,230 contra 0,237). La suba no viene de cajas desproporcionadas. En Spots la baja es algo mayor (0,177 → 0,159).

### Análisis extra: A3 de Holes con YOLO11n, valid

Es la corrida del diagnóstico de `../errores/` (`holes_A3_tiles640_neg1__valid_tiles640_o20`, 43 fotos y 71 agujeros).

| Criterio | AP |
|---|---:|
| mAP@0.5 (IoU) | 0,131 |
| Centro, k = 0,5 | 0,285 |
| Centro + tamaño | 0,270 |
| Centro, k = 0,25 | 0,234 |
| Centro, k = 1 | 0,316 |

El diagnóstico tenía 15 errores de localización con el umbral de 0,18. Con k = 0,5, **9 pasan a ser aciertos**, 5 quedan como duplicados (su centro está cerca, pero el agujero ya lo tomó una predicción más confiable) y 1 sigue lejos. Con «centro + tamaño» pasan los mismos 9.

Con el umbral, los aciertos pasan de 16 a 21 y no a 25: 4 aciertos por IoU pierden su agujero frente a una caja mal encuadrada de mayor confianza, que ahora también cuenta como acierto.

### Limitaciones

- La distancia entre centros no mide el ajuste de la caja: es más permisiva que el IoU y lo complementa, no lo reemplaza. Conviene reportar las dos.
- Los IC son por semilla y no incluyen la variación entre semillas. Con tres semillas, el desvío (n − 1) es poco preciso.
- El criterio secundario se definió después de ver valid de YOLO11n, aunque antes de abrir test.

### Cómo regenerarlo

Las predicciones no están en el repo (`results/` está en el `.gitignore`). Hay que copiar `cisutac/bloque_a/evaluaciones/` de `results_semillas_holes.zip` y `results_semillas_spots.zip` dentro de `results/cisutac/bloque_a/evaluaciones/`. Después, desde la raíz del repo y con las cajas reales de CISUTAC en `data/` (ver `docs/DATASETS.md`):

```
python scripts/evaluate_center_distance.py          # unos 3–4 min de CPU
python scripts/center_distance_errors.py \
    --corrida reports/cisutac/predicciones_bloque_a/holes/holes_A3_tiles640_neg1__valid_tiles640_o20
python tests/test_detection_eval.py
```

El segundo comando es el análisis extra de YOLO11n.

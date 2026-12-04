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

mAP@0.5 en test (media ± desvío):

| Variante | Holes | Spots |
|---|---:|---:|
| A0 | 0,043 ± 0,030 | 0,027 ± 0,012 |
| A1 | 0,083 ± 0,006 | 0,060 ± 0,010 |
| A3 | 0,135 ± 0,016 | 0,109 ± 0,002 |

La A3 supera a A0 y a A1 en cada semilla, en valid y en test. Las predicciones por caja y los pesos de estas corridas no están en el repo.

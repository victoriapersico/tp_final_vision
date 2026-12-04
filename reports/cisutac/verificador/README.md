# Verificador de segunda etapa (E6)

Resultados de `notebooks/02e_verificador_cisutac.ipynb`, corrido en Kaggle con Holes (semilla 0, sólo valid). El notebook ejecutado está en `notebooks/ejecutados/02e_verificador_cisutac_ejecutado_holes.ipynb`.

Los archivos salen de `results/cisutac/bloque_a/verificador/holes/`, que no se versiona. No se copiaron los pesos de los verificadores ni las propuestas de train fuera de pliegue (`propuestas_train_pliegue*.json`, unos 8 MB), porque se regeneran con el notebook.

| Archivo | Contenido |
|---|---|
| `control_propuestas.csv` | Candidatas fuera de pliegue (train) contra las de valid: proporción por IoU y recall en el top-100 |
| `separacion_candidatas_valid.csv` | AUROC y AP de YOLO, los verificadores y la fusión sobre las candidatas de valid |
| `metricas_valid.csv` | mAP, AP por tamaño, precisión, recall y F1 de cada variante |
| `diferencia_pareada_valid.csv` | Diferencia pareada de mAP@0.5 contra la A3 (1.000 remuestreos de fotos) |
| `delta_map.csv` | Δ mAP por tipo de error |
| `resumen_valid.json` | Todo lo anterior junto, más los datos de entrenamiento de cada verificador |
| `verificadores/*/historial.json` | Pérdida y AP por época de cada verificador |
| `*.png` | Recortes de train, curvas, histograma de IoU, errores y ejemplos de alucinaciones y cajas buenas |

Resultado: no se cumple el criterio del E6 (IC 95 % de la diferencia pareada: −0,033 a +0,067). Ver las conclusiones del notebook.

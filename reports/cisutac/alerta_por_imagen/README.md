# E7 · Alerta «posible defecto: revisar imagen» en CISUTAC

Análisis adicional, sin reentrenar ni volver a inferir. Las reglas se fijaron en el E7 de [`reports/protocolo_experimental.md`](../../protocolo_experimental.md) antes de calcular nada. Se regenera con:

```
python scripts/alerta_por_imagen.py
```

Tarda unos segundos en CPU y necesita las fotos de CISUTAC en `data/` (ver `docs/DATASETS.md`).

## Reglas

- **Alerta:** alguna predicción de la imagen tiene confianza ≥ τ. τ es el umbral que cada corrida ya eligió en valid en el E1; no se eligió uno nuevo.
- **Defecto encontrado:** alguna predicción ≥ τ tiene IoU ≥ 0,1 con una caja anotada. IoU ≥ 0,5 queda como referencia.
- **Marcas sin defecto:** predicciones ≥ τ con IoU < 0,1 con todas las cajas. Es lo más parecido a una falsa alarma que se puede medir, porque CISUTAC no tiene prendas sanas.
- **Modelos:** YOLO11n del notebook 02. A3 es la variante por tiles elegida en valid; A0 es la foto completa a 640. Holes sólo tiene valid: no hay predicciones de test guardadas (issue #7).

## Resultados

Los intervalos son IC 95 % por bootstrap de imágenes.

| Dataset · split | Variante | τ | Imágenes | Con alerta | Defecto encontrado (IoU ≥ 0,1) | IoU ≥ 0,5 | Imágenes con alguna marca sin defecto |
|---|---|---:|---:|---:|---:|---:|---:|
| Holes · valid | **A3** | 0,18 | 43 | 65 % | **47 %** (33–60) | 35 % | 33 % |
| Holes · valid | A0 | 0,05 | 43 | 51 % | 28 % (16–40) | 14 % | 30 % |
| Spots · valid | **A3** | 0,09 | 59 | 86 % | **44 %** (32–58) | 34 % | 81 % |
| Spots · valid | A0 | 0,01 | 59 | 39 % | 8 % (2–17) | 5 % | 37 % |
| Spots · test | **A3** | 0,09 | 66 | 91 % | **55 %** (42–67) | 45 % | 85 % |
| Spots · test | A0 | 0,01 | 66 | 55 % | 18 % (9–27) | 5 % | 44 % |

**Lectura:**

- **Los tiles también ayudan a nivel imagen.** Con la A3, alrededor de la mitad de las fotos con defecto reciben una alerta que toca el defecto. Con la foto reducida (A0), entre el 8 % y el 28 %. En Spots los intervalos no se superponen.
- **Una alerta no siempre señala el defecto correcto.** En Spots test, el 91 % de las fotos recibe alerta, pero sólo el 55 % lo hace sobre una mancha anotada. En 24 de las 66 fotos, la alerta viene sólo de marcas en otras zonas.
- **La alerta de Spots es ruidosa.** El 85 % de las fotos de test tiene al menos una marca que no toca ninguna mancha (mediana: 2 por foto). Parte pueden ser manchas sin anotar; no lo verificamos.
- **Holes es más conservador:** el 35 % de las fotos (15 de 43) no recibe ninguna alerta.

### Por tamaño del defecto más grande de la imagen

Proporción de imágenes con el defecto encontrado (IoU ≥ 0,1). Detalle e intervalos en `por_tamano.csv`.

| Dataset · split | Variante | < 16 px | 16–32 px | > 32 px |
|---|---|---:|---:|---:|
| Holes · valid | A3 | 3/4 | 5/9 | 12/30 |
| Holes · valid | A0 | 0/4 | 2/9 | 10/30 |
| Spots · valid | A3 | 0/7 | 8/18 | 18/34 |
| Spots · valid | A0 | 0/7 | 0/18 | 5/34 |
| Spots · test | A3 | 4/8 | 8/15 | 24/43 |
| Spots · test | A0 | 0/8 | 2/15 | 10/43 |

La A0 casi no encuentra defectos chicos: 0 de 19 imágenes cuyo defecto más grande mide menos de 16 px. Los grupos chicos tienen pocas imágenes, así que sólo marcan una tendencia.

## Prenda extendida y fondo simple

No se puede comparar dentro de CISUTAC. Todas las fotos tienen el fondo difuminado artificialmente (`nobg` en el nombre del archivo) y la prenda colgada en una percha, así que no hay variación que comparar. Separar fotos a mano crearía etiquetas nuevas, que quedan fuera del alcance del TP. `ejemplos_valid.jpg` muestra aciertos y fallos de la A3 en valid sólo como ilustración: los fallos incluyen agujeros muy chicos sobre estampados y defectos que se confunden con costuras o pliegues.

## Pendiente

- **FabriD:** misma regla con YOLO11n-seg y PatchCore, más las imágenes sanas con alerta. Hace falta exportar desde Kaggle los puntajes y máscaras por imagen del 04b.
- **Holes test:** cuando se cierre el issue #7 y se guarden las predicciones de test del modelo final.
- **YOLO26n:** estos números son de YOLO11n. Las corridas con YOLO26n (02c) no guardaron predicciones en el repo.

## Archivos

| Archivo | Contenido |
|---|---|
| `alertas_por_imagen.csv` | Una fila por imagen y corrida: confianza máxima, alerta, defecto encontrado, marcas y tamaño |
| `resumen.csv` | La tabla de resultados con todos los intervalos |
| `por_tamano.csv` | Defecto encontrado por tamaño, con intervalos |
| `curva_valid.png` | Alerta y defecto encontrado en función de τ (sólo valid, descriptivo) |
| `ejemplos_valid.jpg` | Aciertos y fallos de la A3 en valid (verde: anotado; rojo: predicción ≥ τ) |

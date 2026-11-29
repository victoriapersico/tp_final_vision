# E5 · PatchCore contra YOLO en CISUTAC Holes (sólo valid)

**Test sin abrir.** Se abre cuando se cierre el issue #7, que fija el YOLO final de Holes (checkpoint, YOLO11n o YOLO26n) y su umbral.
- **PatchCore:** su parte de la configuración quedó elegida en valid y congelada en [`configuracion_congelada.json`](configuracion_congelada.json).
- **YOLO:** su parte está marcada como pendiente (`yolo_pendiente`). Mientras esa marca exista, el notebook se niega a evaluar test.

Mismo diseño, código y criterios que Spots; ver [`../spots/README.md`](../spots/README.md) y el E5 del [protocolo](../../../protocolo_experimental.md). Ejecución: [`notebooks/ejecutados/06_ejecutado_patchcore_holes.ipynb`](../../../../notebooks/ejecutados/06_ejecutado_patchcore_holes.ipynb).

- **YOLO A3** es tiles640 **neg1**, la variante elegida en valid en el notebook 02 para Holes; en Spots era neg0.
- **Escala:** gana **×1**. Supera a ×0,5 a 3 decimales (0,592 contra 0,575).
- **τ:** el percentil 99,9 del mapa.
- **Umbral de puntaje:** 0.

## Valid

43 fotos y 71 agujeros. Se evalúan 2.886 tiles sanos y 77 con defecto.

| Modelo | AUROC por tile (IC 95 %) | AUROC dentro de cada foto (IC 95 %) | Fotos | PatchCore ×1 − modelo (IC 95 %) |
|---|---:|---:|---:|---:|
| **PatchCore ×1** | 0,592 (0,528–0,662) | 0,626 (0,557–0,695) | 43 | — |
| PatchCore ×0,5 | 0,575 (0,516–0,636) | 0,612 (0,547–0,680) | 43 | +0,017 (−0,022 a +0,059) |
| YOLO A3 | 0,876 (0,824–0,924) | 0,879 (0,818–0,931) | 43 | −0,285 (−0,350 a −0,207) |
| YOLO A0 | 0,730 (0,640–0,811) | 0,723 (0,635–0,802) | 43 | −0,138 (−0,251 a −0,015) |

**Por defecto**

| Modelo | mAP@0.5 | AP_small | Umbral | Recall a IoU 0,5 (IC 95 %) | Recall a IoU 0,1 | Cajas |
|---|---:|---:|---:|---:|---:|---:|
| PatchCore ×1 | 0,000 | 0,000 | 0,00 | 0,000 (0,000–0,000) | 0,000 | 106 |
| YOLO A3 | 0,131 | 0,077 | 0,18 | 0,225 (0,143–0,319) | 0,296 | 19.673 |
| YOLO A0 | 0,042 | 0,000 | 0,05 | 0,085 (0,029–0,167) | 0,169 | 4.917 |
| YOLO A3 + filtro de fondo | 0,131 | 0,077 | 0,18 | 0,225 (0,143–0,319) | 0,296 | 19.514 |

El recall por tamaño a IoU 0,1, 0,3 y 0,5 está en [`resultados_valid.json`](resultados_valid.json) y en el notebook.

- **YOLO A3**, de 19 agujeros de menos de 16 px, encuentra el 10,5 % a IoU 0,5 y el 21,1 % a IoU 0,1.
- **PatchCore** no encuentra ninguno en ningún tamaño ni IoU.
- **Recálculo de YOLO:** el mAP@0.5 coincide con el `metricas.json` del bloque A.

**τ y el umbral no significan nada**, igual que en Spots. Con todos los candidatos el mAP@0.5 en valid es 0,0002 o menos.
- Con los τ más bajos (percentiles 90 a 99) alguna caja coincide con un agujero, pero entre 1.000 y 6.000 cajas sobre la estructura de las prendas.
- El criterio de empate eligió el τ más alto, que deja 106 cajas y ninguna sobre un agujero.

## Controles

Están en [`controles_valid.json`](controles_valid.json) y en el notebook.

| Control | PatchCore ×1 | PatchCore ×0,5 |
|---|---:|---:|
| AUROC por tile según la tela del tile: 25–60 % / 60–90 % / 90–100 % | 0,545 / 0,626 / 0,602 | 0,614 / 0,619 / 0,568 |
| Disco oscuro de 20 px en 60 tiles sanos: AUROC con disco contra sin disco | 0,992 | 0,878 |
| Percentil del mapa dentro de las cajas reales (mediana): < 16 / 16–32 / 32–64 / ≥ 64 px | 89 / 96 / 94 / 99 | 92 / 95 / 92 / 96 |
| Mediana del máximo por tile: banco / sanos de train fuera del banco / sanos de valid / con defecto de valid | 2,35 / 2,53 / 2,56 / 2,67 | 2,37 / 2,46 / 2,59 / 2,64 |

En el rango de 25–60 % de tela hay sólo 3 tiles con defecto, así que ese AUROC no es confiable.

**Espacio latente (ilustrativo; sólo valid, ×1; sección 6 bis del notebook).**

![Espacio latente de PatchCore en valid](espacio_latente_valid.png)

El mismo gráfico que en Spots. La proyección es sólo ilustrativa; el respaldo es el histograma de la distancia real al banco.
- **Los agujeros se alejan más que las manchas.** El parche más lejano de cada agujero tiene una mediana de 2,56, contra 2,11 de un parche sano al azar, y queda en el percentil 96 de los sanos. En Spots, las manchas quedaban en el 79.
- **No alcanza para separarlos.** Sólo 6 de 71 agujeros pasan el corte del 1 % de sanos más lejanos, y ninguno de menos de 16 px. Ese 1 % queda todavía más lejos (mediana 3,16) y aparece en otra zona del espacio.
- **Es coherente con los resultados de valid:** un AUROC por tile sobre el azar, pero ningún agujero encontrado por defecto.

## Comparación con Spots (valid)

| | Spots | Holes |
|---|---:|---:|
| PatchCore, AUROC por tile (escala elegida) | 0,437 | 0,592 |
| YOLO A3, AUROC por tile | 0,713 | 0,876 |
| Diferencia PatchCore − YOLO A3 | −0,276 | −0,285 |
| Percentil mediano del mapa en las cajas reales (×1), defectos < 16 px / ≥ 64 px | 61 / 93 | 89 / 99 |
| Puntaje mediano: tiles con defecto contra sanos (×1) | 2,42 < 2,50 | 2,67 > 2,56 |
| Recall por defecto de PatchCore (cualquier IoU) | 0 | 0 |

- **Los agujeros contrastan más que las manchas tenues.** Incluso los de menos de 16 px quedan, en mediana, en el percentil 89 del mapa de su prenda; las manchas de ese tamaño quedaban en el 61. Por eso, en Holes, los tiles con defecto puntúan más que los sanos y PatchCore queda **por encima del azar**: 0,592, con el IC entero sobre 0,5.
- **Sigue lejos de YOLO**, con una brecha del mismo tamaño que en Spots (−0,285). Los agujeros contrastan, pero también contrastan los cuellos, costuras, pliegues y estampados de los tiles sanos.
- **Por defecto sigue sin encontrar ninguno.** El mapa es alto sobre los agujeros, pero no lo bastante como para separarlos en cajas de la estructura de la prenda con un mismo τ para todas las fotos.

Son resultados de valid, con 43 fotos y 77 tiles con defecto: los intervalos son anchos. El número que vale es el de test, cuando se cierre el #7.

## Archivos

Los mismos que en Spots, sin los de test: configuración (con la parte de YOLO pendiente), resultados y controles de valid, figuras de control (`control_tiles.png`, `control_banco.png`, `control_tiles_con_defecto.png`), `roc_tiles_valid.png`, `ejemplos_valid.png` y `espacio_latente_valid.png`. Los bancos y mapas quedan en `results/cisutac/patchcore/holes/`, sin versionar.

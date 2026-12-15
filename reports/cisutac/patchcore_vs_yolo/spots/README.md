# E5 · PatchCore contra YOLO en CISUTAC Spots

**Resultado: negativo para PatchCore.** Sobre los mismos tiles de test, PatchCore no distingue los tiles con manchas de los sanos mejor que el azar:

- **AUROC por tile:** PatchCore 0,490 (IC 95 %: 0,435–0,549); YOLO A3 0,752. La diferencia es −0,262 (IC −0,348 a −0,175).
- **Por defecto:** PatchCore no encuentra ninguna mancha, ni siquiera a IoU 0,1. YOLO A3 encuentra el 17,7 % a IoU 0,5 y el 26,0 % a IoU 0,1.
- **No es un bug:** los cuatro controles de valid lo descartan. PatchCore detecta bien un defecto sintético claro, pero en estas fotos la estructura de la prenda le parece más anómala que las manchas tenues.

Experimento propuesto por el tutor y agregado al protocolo como **E5** ([`reports/protocolo_experimental.md`](../../../protocolo_experimental.md)) antes de abrir test. Código en [`src/cisutac_patchcore.py`](../../../../src/cisutac_patchcore.py) y [`notebooks/06_patchcore_cisutac.ipynb`](../../../../notebooks/06_patchcore_cisutac.ipynb). La ejecución completa, con valid y test, está en [`notebooks/ejecutados/06_ejecutado_patchcore_spots.ipynb`](../../../../notebooks/ejecutados/06_ejecutado_patchcore_spots.ipynb).

## Qué se comparó

CISUTAC no tiene prendas sanas, así que no hay AUROC por imagen. El **tile** hace de imagen: dentro de cada foto hay muchos tiles sin manchas.

- **Tiles:** grilla de 256 px con 20 % de solapamiento.
  - Se descartan los que tienen menos de 25 % de tela. El fondo está difuminado y se reconoce porque no tiene textura (desvío local de gris ≤ 3 en 9×9).
  - **Con defecto:** el tile contiene al menos la mitad de una caja.
  - **Sano:** ninguna caja a menos de 64 px.
  - El resto (dudosos) no se evalúa.
- **PatchCore:** `anomaly_baseline.PatchCore` sin cambios (ResNet18 de ImageNet, coreset 1 %).
  - El banco tiene 1.000 tiles sanos de las 361 fotos de train, con semilla 2026.
  - Se probaron dos escalas: tile de 256 a resolución nativa (×1) y tile de 512 reducido a 256 (×0,5).
  - El mapa de cada foto se cose promediando los tiles que se solapan.
- **YOLO:** las predicciones guardadas del E1-S, sin reentrenar ni volver a inferir, con su umbral de valid.
  - **A3** tiles640 neg0 es la variante elegida en valid en el notebook 02.
  - **A0** foto completa a 640 queda como referencia.
- **Comparación 1, por tile:** sobre los mismos tiles para los dos modelos.
  - Puntaje de PatchCore: el máximo de su mapa en el tile.
  - Puntaje de YOLO: la confianza máxima de sus cajas con centro en el tile, o 0 si no hay ninguna.
  - Los intervalos remuestrean fotos. La diferencia pareada usa los mismos remuestreos para los dos modelos.
- **Comparación 2, por defecto:**
  - las componentes conexas del mapa ≥ τ se convierten en cajas;
  - se evalúan con `detection_eval`, igual que el E1, contando todas las cajas reales;
  - se suma recall a IoU 0,3 y 0,1, porque el mapa tiene una resolución de unos 8 px.
- **Control de YOLO:** "YOLO A3 + filtro de fondo" descarta las cajas de YOLO fuera de los tiles con tela, para ver si el filtro por sí solo explica alguna diferencia.

**Qué se eligió en valid.** Todo quedó en [`configuracion_congelada.json`](configuracion_congelada.json), commiteado antes de abrir test.
- **Escala:** ×0,5. Empata con ×1 a 3 decimales de AUROC por tile (0,437 contra 0,425), y el criterio de empate elige la más barata.
- **τ:** el percentil 99,9 del mapa.
- **Umbral de puntaje:** 0.

## Resultados en test (una sola evaluación)

66 fotos y 311 manchas. Se evalúan 3.878 tiles sanos y 303 con defecto. "Fotos" cuenta las que tienen tiles de las dos clases.

**Por tile**

| Modelo | AUROC por tile (IC 95 %) | AUROC dentro de cada foto (IC 95 %) | Fotos | PatchCore ×0,5 − modelo (IC 95 %) |
|---|---:|---:|---:|---:|
| **PatchCore ×0,5** | 0,490 (0,435–0,549) | 0,453 (0,397–0,513) | 62 | — |
| YOLO A3 | 0,752 (0,709–0,799) | 0,789 (0,750–0,829) | 62 | −0,262 (−0,348 a −0,175) |
| YOLO A0 | 0,581 (0,521–0,642) | 0,632 (0,581–0,686) | 62 | −0,091 (−0,171 a −0,016) |

![ROC por tile en test](roc_tiles_test.png)

*El tramo recto de YOLO A0 corresponde a los tiles sin ninguna caja con centro adentro, que tienen puntaje 0 y quedan empatados.*

**Por defecto** (umbrales de valid)

| Modelo | mAP@0.5 | AP_small | Umbral | Precisión | Recall (IC 95 %) | F1 | Cajas |
|---|---:|---:|---:|---:|---:|---:|---:|
| PatchCore ×0,5 | 0,000 | 0,000 | 0,00 | 0,000 | 0,000 (0,000–0,000) | 0,000 | 211 |
| YOLO A3 | 0,097 | 0,044 | 0,09 | 0,165 | 0,177 (0,125–0,238) | 0,171 | 83.639 |
| YOLO A0 | 0,002 | 0,002 | 0,01 | 0,045 | 0,010 (0,000–0,023) | 0,016 | 2.415 |
| YOLO A3 + filtro de fondo | 0,094 | 0,044 | 0,09 | 0,163 | 0,170 (0,121–0,230) | 0,167 | 78.413 |

**Recall por tamaño** (lado equivalente en la original)

| Modelo | IoU | Recall total (IC 95 %) | < 16 px | 16–32 px | ≥ 32 px |
|---|---:|---:|---:|---:|---:|
| PatchCore ×0,5 | 0,5 / 0,3 / 0,1 | 0,000 en los tres | 0,000 | 0,000 | 0,000 |
| YOLO A3 | 0,5 | 0,177 (0,125–0,238) | 0,157 | 0,254 | 0,154 |
| YOLO A3 | 0,3 | 0,225 (0,160–0,300) | 0,207 | 0,299 | 0,202 |
| YOLO A3 | 0,1 | 0,260 (0,193–0,336) | 0,207 | 0,328 | 0,288 |
| YOLO A0 | 0,5 | 0,010 (0,000–0,023) | 0,000 | 0,015 | 0,019 |
| YOLO A0 | 0,3 | 0,032 (0,015–0,056) | 0,000 | 0,030 | 0,077 |
| YOLO A0 | 0,1 | 0,042 (0,021–0,070) | 0,000 | 0,030 | 0,106 |
| YOLO A3 + filtro de fondo | 0,5 | 0,170 (0,121–0,230) | 0,157 | 0,254 | 0,135 |
| YOLO A3 + filtro de fondo | 0,3 | 0,219 (0,157–0,290) | 0,207 | 0,299 | 0,183 |
| YOLO A3 + filtro de fondo | 0,1 | 0,254 (0,189–0,328) | 0,207 | 0,328 | 0,269 |

Los números de YOLO A3 y A0 en test coinciden con los del bloque A (mAP@0.5 de 0,097 y 0,002). El E5 sólo agrega el análisis por tile y el recall a IoU más bajo.

## Resultados en valid (donde se eligió todo)

59 fotos y 284 manchas. Se evalúan 3.171 tiles sanos y 293 con defecto.

**Por tile**

| Modelo | AUROC por tile (IC 95 %) | AUROC dentro de cada foto (IC 95 %) | Fotos | PatchCore ×0,5 − modelo (IC 95 %) |
|---|---:|---:|---:|---:|
| **PatchCore ×0,5** | 0,437 (0,380–0,493) | 0,457 (0,398–0,523) | 58 | — |
| PatchCore ×1 | 0,425 (0,372–0,480) | 0,434 (0,372–0,498) | 58 | +0,013 (−0,007 a +0,033) |
| YOLO A3 | 0,713 (0,655–0,762) | 0,691 (0,626–0,748) | 58 | −0,276 (−0,354 a −0,192) |
| YOLO A0 | 0,606 (0,563–0,656) | 0,588 (0,535–0,643) | 58 | −0,169 (−0,227 a −0,118) |

**Por defecto**

| Modelo | mAP@0.5 | AP_small | Umbral | Precisión | Recall (IC 95 %) | F1 | Cajas |
|---|---:|---:|---:|---:|---:|---:|---:|
| PatchCore ×0,5 | 0,000 | 0,000 | 0,00 | 0,000 | 0,000 (0,000–0,000) | 0,000 | 108 |
| YOLO A3 | 0,039 | 0,017 | 0,09 | 0,137 | 0,130 (0,081–0,179) | 0,133 | 61.890 |
| YOLO A0 | 0,011 | 0,000 | 0,01 | 0,045 | 0,011 (0,000–0,025) | 0,017 | 2.753 |
| YOLO A3 + filtro de fondo | 0,043 | 0,019 | 0,09 | 0,150 | 0,130 (0,081–0,179) | 0,139 | 58.800 |

**Recall por tamaño**

| Modelo | IoU | Recall total (IC 95 %) | < 16 px | 16–32 px | ≥ 32 px |
|---|---:|---:|---:|---:|---:|
| PatchCore ×0,5 | 0,5 / 0,3 / 0,1 | 0,000 en los tres | 0,000 | 0,000 | 0,000 |
| YOLO A3 | 0,5 | 0,130 (0,081–0,179) | 0,130 | 0,148 | 0,118 |
| YOLO A3 | 0,3 | 0,187 (0,127–0,241) | 0,188 | 0,213 | 0,165 |
| YOLO A3 | 0,1 | 0,211 (0,149–0,267) | 0,203 | 0,230 | 0,212 |
| YOLO A0 | 0,5 | 0,011 (0,000–0,025) | 0,000 | 0,000 | 0,035 |
| YOLO A0 | 0,3 | 0,014 (0,003–0,031) | 0,000 | 0,000 | 0,047 |
| YOLO A0 | 0,1 | 0,021 (0,005–0,042) | 0,000 | 0,016 | 0,059 |
| YOLO A3 + filtro de fondo | 0,5 | 0,130 (0,081–0,179) | 0,130 | 0,148 | 0,118 |
| YOLO A3 + filtro de fondo | 0,3 | 0,183 (0,123–0,238) | 0,188 | 0,213 | 0,153 |
| YOLO A3 + filtro de fondo | 0,1 | 0,208 (0,146–0,263) | 0,203 | 0,230 | 0,200 |

**Elección de τ** (escala ×0,5): ningún candidato encuentra manchas.

| Percentil del mapa | τ | Cajas en valid | mAP@0.5 |
|---:|---:|---:|---:|
| 90 | 2,344 | 2.871 | 0,00005 |
| 95 | 2,453 | 1.966 | 0,00002 |
| 98 | 2,602 | 1.064 | 0,00004 |
| 99 | 2,721 | 664 | 0 |
| 99,5 | 2,840 | 398 | 0 |
| 99,9 | 3,123 | 108 | 0 |

## Controles: ¿es un bug?

Un AUROC menor que 0,5 en valid podía indicar un error, por ejemplo un corrimiento entre mapa y tiles o etiquetas invertidas. Se hicieron cuatro controles, sólo en valid. Están en el notebook y en [`controles_valid.json`](controles_valid.json).

1. **No es el borde de la prenda ni el fondo.** El AUROC de PatchCore queda bajo 0,5 en todos los rangos de tela del tile, incluso con casi toda tela. YOLO A3 queda entre 0,67 y 0,73 en los tres.

   | Tela del tile | Con defecto / sanos | PatchCore ×1 | PatchCore ×0,5 | YOLO A3 |
   |---|---:|---:|---:|---:|
   | 25–60 % | 48 / 1.036 | 0,483 | 0,483 | 0,719 |
   | 60–90 % | 101 / 1.139 | 0,388 | 0,420 | 0,669 |
   | 90–100 % | 144 / 996 | 0,425 | 0,424 | 0,729 |

2. **El pipeline detecta una anomalía clara.** Se pegó un disco oscuro de 20 px en el centro de 60 tiles sanos de valid. PatchCore separa los tiles con disco de los originales con:
   - **AUROC 0,991 con ×1** (mediana del máximo de 2,59 a 3,62);
   - **0,876 con ×0,5**, donde el disco llega con 10 px.

   Los recortes, el modelo y el máximo por tile funcionan. Lo que no detecta son las manchas reales.
3. **PatchCore sí reacciona a las manchas, pero no lo suficiente.** Se ubicó el máximo del mapa dentro de cada caja real en la distribución de la tela de su propia foto (50 = como la tela típica de esa prenda):

   | Lado de la mancha | Cajas | ×1: percentil mediano (p25–p75) | ×0,5: percentil mediano (p25–p75) |
   |---|---:|---:|---:|
   | < 16 px | 138 | 61 (40–76) | 50 (33–73) |
   | 16–32 px | 61 | 78 (58–90) | 67 (51–79) |
   | 32–64 px | 34 | 87 (72–93) | 74 (61–89) |
   | ≥ 64 px | 51 | 93 (84–97) | 84 (70–96) |

   Las manchas grandes quedan altas, pero rara vez en lo más alto de la foto. El máximo de cada tile lo ponen otras cosas.
4. **El banco funciona y no generaliza.** Mediana del máximo por tile:

   | Tiles | ×1 | ×0,5 |
   |---|---:|---:|
   | Del banco (train) | 2,29 | 2,30 |
   | Sanos de train fuera del banco | 2,51 | 2,49 |
   | Sanos de valid | 2,50 | 2,53 |
   | Con defecto de valid | 2,42 | 2,48 |

   - Los tiles del banco puntúan bajo, como corresponde.
   - Los tiles sanos de prendas de train que no entraron al banco puntúan igual que los de prendas nuevas de valid.
   - Los tiles con defecto puntúan **menos** que los sanos.

![Ejemplos en valid](ejemplos_valid.png)

*Arriba: cajas reales (verde) y de YOLO sobre su umbral (azul). Abajo: el mapa de PatchCore. En estos cuatro ejemplos se encienden el cuello en V, la percha, los pliegues y las costuras; las manchas apenas. Qué domina en general se ve en el mosaico de más abajo.*

**Espacio latente (ilustrativo; sólo valid, ×0,5; sección 6 bis del notebook).**

![Espacio latente de PatchCore en valid](espacio_latente_valid.png)

Las características de PatchCore de cuatro grupos de parches, proyectadas con PCA y con UMAP. La proyección es sólo ilustrativa; el respaldo es el histograma de la distancia real al banco.
- **Las manchas no se separan de los sanos.** El parche más lejano de cada mancha cae dentro de la nube de los sanos, a una distancia apenas mayor (mediana 2,32 contra 2,14), en el percentil 79 de los sanos.
- **Lo más lejano del banco no son las manchas.** Sólo 7 de 284 manchas pasan el corte del 1 % de sanos más lejanos, y ese 1 % aparece en otra zona del espacio. Qué es se ve en el mosaico de abajo.

**Mosaico: qué son los parches sanos más lejanos del banco (sección 6 bis del notebook).**

![Mosaico de parches en valid](mosaico_outliers_valid.png)

A la izquierda, 24 parches al azar del 1 % de sanos más lejanos del banco; a la derecha, 24 parches de manchas reales. Se toman como mucho 2 por foto. Contados a ojo, los de la izquierda son:
- **unos 11 estampados, bordados o parches:** letras, dibujos, un camuflado, lunares chicos;
- **2 etiquetas;**
- **4 herrajes:** botones, broches y un cordón;
- **4 costuras, pliegues o bordes de la prenda;**
- **3 texturas gruesas:** dos tejidos acolchados o gruesos y un cuello de piel.

No aparece la percha, y el único cuello es el de piel.
- **No es un efecto del relleno de la CNN.** Sólo el 1,4 % del 1 % cae en el borde del tile, contra el 12 % de las posiciones.
- **El 1 % está repartido entre prendas.** La prenda que más aporta (13 %) es una blusa rosa con lunares chicos en toda la tela. La segunda (12 %) es un piloto con cuello de piel y forro escocés.
- **Las manchas, en cambio, son marcas tenues sobre tela lisa.** Sólo 1 de las 24 de la derecha pasa el corte, y está sobre una tela a rayas.

## Interpretación

- **El AUROC dentro de cada foto es prácticamente igual al global** (0,453 contra 0,490 en test; 0,457 contra 0,437 en valid). Por eso el problema no es sólo que cada prenda sea distinta y que el banco no haya visto esa tela, que era la hipótesis del notebook 05 para FabriD.
- **Dentro de la misma prenda, gana lo que tiene dibujo propio, sobre todo los estampados.** En el mosaico de valid, más de la mitad del 1 % de parches sanos más lejanos del banco son estampados, bordados, parches o etiquetas. Le siguen botones y broches; costuras, pliegues, bordes y texturas gruesas son una minoría. Las manchas, en cambio, están casi siempre sobre tela lisa, lo que es coherente con que los tiles con defecto puntúen menos que los sanos.
- **Esto corrige una lectura anterior.** Antes lo atribuíamos sobre todo a costuras, cuellos y la percha, a partir de los cuatro ejemplos de arriba, y el mosaico no lo confirma: la percha no aparece y el único cuello es uno de piel. El mosaico mira la distancia de cada parche, no el máximo del mapa suavizado de cada tile, pero los dos salen de la misma distancia al banco.
- **YOLO aprende lo contrario.** Al entrenar con cajas de manchas, aprende a ignorar esa estructura y sólo así supera al azar: 0,75 por tile y 0,79 dentro de cada foto. Igual queda lejos de resolver la tarea, con un recall de 18 % a IoU 0,5.
- **La escala no cambia nada.** ×1 y ×0,5 dan lo mismo (diferencia +0,013, IC −0,007 a +0,033). El límite no es la resolución sino qué considera "anómalo" un banco de características de ImageNet.

## Limitaciones

- **τ y el umbral de PatchCore no significan nada.** El mAP@0.5 de valid es 0 a 3 decimales con todos los τ (a lo sumo 0,00005). El criterio de empate eligió el τ más alto, y el F1 es 0 con todos los umbrales, así que quedó el primero (0). Son una consecuencia del criterio fijado, no un ajuste que funcione. Con cualquier otro τ y umbral el resultado por defecto sería igual de nulo.
- **Una sola configuración de PatchCore:** ResNet18, 1.000 tiles, coreset 1 % y una semilla. No se probó WideResNet50, el backbone del paper, por costo en CPU. En RAW-FABRID, cambiar a WideResNet50 subió el AUROC de 0,87 a 0,90 (notebook 03). Una mejora de ese tamaño no cerraría una brecha de 0,26 con YOLO.
- **"Sano" depende de la anotación.** Spots no anota agujeros, y alguna mancha tenue puede no tener caja. Esos tiles pueden haber entrado al banco o a los sanos de la evaluación. El margen de 64 px sólo cubre las manchas vecinas a una caja.
- **YOLO no se volvió a correr.** Se usan sus predicciones y umbrales de valid del bloque A, y su variante A3 se eligió en ese mismo valid en el notebook 02. Con PatchCore, valid sólo eligió escala, τ y umbral.
- **Los dos puntajes por tile se agregan distinto:** máximo de un mapa contra máximo de cajas con centro en el tile. Los dos miden "la evidencia más fuerte dentro del tile", pero no son idénticos.
- **Hardware distinto.** PatchCore ×0,5 tardó 1,6 s por foto en la CPU de una Mac M2, más 16 min por banco. YOLO A3 tardó 0,48 s por foto en la GPU de Kaggle. No son comparables directamente.
- **Sólo Spots en test.** Holes se reporta sólo en validación (ver [`../holes/`](../holes/README.md)).

## Qué probaríamos después (no se corrió)

- **Características específicas de tela en lugar de ImageNet.** Las de ImageNet separan "objetos": un estampado, un logo o un botón es más distinto que una mancha gris tenue. Un backbone ajustado con tela, por ejemplo con aprendizaje autosupervisado sobre tiles de train de CISUTAC o sobre las normales de RAW-FABRID y FabriD, podría hacer que la estructura habitual de una prenda quede cerca en el espacio de características y que un cambio de color o de textura quede lejos. Habría que comprobar en valid que el disco sintético se siga detectando y que suba el AUROC dentro de cada foto.
- **Banco de referencia de la misma prenda.** Puntuar cada tile contra los demás tiles de su propia foto, sin etiquetas, en lugar de contra prendas de train. El control 4 indica que esto solo no alcanzaría: los tiles sanos de prendas de train fuera del banco puntúan igual que los de prendas nuevas. Convendría combinarlo con el punto anterior y medirlo primero con el AUROC dentro de cada foto, que es justamente lo que tendría que mejorar.

## Sugerencias del tutor (exploratorio, sólo valid)

Después del test, el tutor sugirió tres cambios. Se probaron **sólo en valid**, sin tocar la configuración congelada ni volver a abrir test. Cada variante parte de la congelada (×0,5) y cambia una sola cosa:

- **Gris:** tiles en escala de grises (0,299 R + 0,587 G + 0,114 B) replicada a 3 canales, en el banco y al evaluar.
- **HSV:** el banco son los mismos 1.000 tiles más 2 copias de cada uno con jitter fuerte de brillo (×0,6–1,4), saturación (×0,2–1,8) y tono (vuelta completa), con semilla fija. Se evalúa sin aumentar. Muchas prendas son blancas, grises o negras, y en ellas el tono casi no cambia ([`entradas_gris_hsv.png`](sugerencias_tutor/entradas_gris_hsv.png)).
- **Banco de 3.000 tiles:** 3.000 tiles sanos de train en lugar de 1.000; incluye a los 1.000 del congelado.

**Presupuesto:** el coreset recibe siempre 1.024.000 vectores, como el congelado, y la memoria queda en 10.240. En HSV y en el banco de 3.000 son 1 de cada 3 posiciones, al azar. Con los 3.072.000 vectores y el coreset al 1 %, cada banco habría tardado cerca de una hora. Por eso el banco de 3.000 mide **más variedad de prendas con la misma memoria**, no una memoria más grande.

| Variante | AUROC por tile (IC 95 %) | Variante − congelada (IC 95 %) | AUROC dentro de cada foto (IC 95 %) | Disco sintético (AUROC) | Percentil mediano en las cajas: < 16 / 16–32 / 32–64 / ≥ 64 px |
|---|---:|---:|---:|---:|---:|
| **Congelada (×0,5)** | 0,437 (0,380–0,493) | — | 0,457 (0,398–0,523) | 0,876 | 50 / 67 / 74 / 84 |
| Gris | 0,428 (0,371–0,483) | −0,009 (−0,025 a +0,005) | 0,435 (0,377–0,494) | 0,729 | 59 / 68 / 73 / 87 |
| HSV | 0,430 (0,372–0,484) | −0,008 (−0,016 a +0,002) | 0,456 (0,401–0,513) | 0,874 | 57 / 64 / 75 / 86 |
| Banco de 3.000 tiles | 0,439 (0,384–0,490) | +0,002 (−0,010 a +0,014) | 0,448 (0,395–0,503) | 0,867 | 54 / 69 / 79 / 89 |

Disco sintético y percentil en las cajas: los controles 2 y 3 de más arriba, con los mismos tiles y cajas. El **mAP no se calculó**: el criterio, fijado antes de correr, era que el IC de la diferencia quedara entero sobre 0, y ninguna variante lo cumple.

- **Ninguna mueve el AUROC por tile:** las tres diferencias son menores que 0,01, todos los IC cruzan el 0, y Spots sigue por debajo del azar.
- **El color no parece ser lo que confunde a PatchCore.** Con un banco que ya incluye las mismas telas en muchos colores da lo mismo. En gris tampoco cambia nada, y además detecta peor el disco sintético (0,73 contra 0,88). Es coherente con el mosaico: lo sano más lejano del banco son estampados, herrajes y costuras, que siguen ahí con cualquier color.
- **Más tiles tampoco alcanza:** las manchas de 32 px o más suben unos 5 puntos de percentil, pero el máximo de cada tile lo siguen poniendo otras cosas. Apunta, como antes, a las características de ImageNet (ver «Qué probaríamos después»). Código: [`scripts/e5_sugerencias_tutor.py`](../../../../scripts/e5_sugerencias_tutor.py); un JSON por variante en [`sugerencias_tutor/`](sugerencias_tutor/).

**¿Quedan más cerca los normales? ¿Se siguen distinguiendo los defectos?** Era la duda del tutor sobre el gris. La tabla da el puntaje mediano por tile en valid, que es la distancia al banco: más alto, más anómalo. Los datos están en [`puntaje_mediano.json`](sugerencias_tutor/puntaje_mediano.json).

| Variante | Tiles sanos | Tiles con defecto | Con defecto − sanos | Disco: con − sin |
|---|---:|---:|---:|---:|
| Congelada (×0,5) | 2,53 | 2,48 | −0,05 | 0,36 |
| Gris | 2,44 | 2,38 | −0,06 | 0,16 |
| HSV | 2,59 | 2,52 | −0,07 | 0,35 |
| Banco de 3.000 tiles | 2,60 | 2,56 | −0,04 | 0,31 |

- **En gris, los sanos sí quedan más cerca del banco (−0,09), pero los defectos se acercan lo mismo.** La diferencia entre unos y otros no cambia, y el disco sintético sube la mitad que con color.
- **HSV y el banco de 3.000 alejan un poco a los sanos (+0,05 a +0,07).** Con la misma memoria, el banco cubre el triple de variedad con menos detalle. Es un efecto del presupuesto, así que estas dos variantes no descartan del todo que falten imágenes. El control 4 sí va en contra de esa hipótesis: los tiles sanos de prendas de train fuera del banco ya puntuaban igual que los de prendas nuevas de valid.

## Cómo regenerar

```bash
# Requiere data/cisutac_spots y data/derived/cisutac_spots (scripts/prepare_cisutac_yolo.py).
# Corre en CPU: unos 42 min la primera vez (dos bancos de unos 16 min); después lee la caché de results/.
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebooks/06_patchcore_cisutac.ipynb
```

Con `EVALUAR_TEST = False` sólo corre valid y comprueba que reproduce `configuracion_congelada.json`. Test ya se evaluó una vez: con `EVALUAR_TEST = True` el notebook lee `resultados_test.json` en lugar de volver a evaluar.

| Archivo | Contenido |
|---|---|
| `configuracion_congelada.json` | Escala, τ, escala del puntaje, umbrales y hash de los bancos, fijados en valid antes de abrir test |
| `resultados_valid.json` / `resultados_test.json` | AUROC por tile con IC, diferencias pareadas, AUROC dentro de cada foto y métricas por defecto |
| `controles_valid.json` | Los cuatro controles |
| `predicciones_patchcore_test.json` | Cajas de PatchCore en test, en formato de resultados COCO y px de la original |
| `control_tiles.png`, `control_banco.png`, `control_tiles_con_defecto.png` | Máscara de tela, estado de los tiles, tiles del banco y tiles con defecto |
| `roc_tiles_valid.png`, `roc_tiles_test.png`, `ejemplos_valid.png` | Curvas ROC por tile y ejemplos de mapas |
| `espacio_latente_valid.png` | Espacio latente de PatchCore en valid (ilustrativo) y distancia real al banco |
| `mosaico_outliers_valid.png` | Parches sanos más lejanos del banco y parches de manchas, en valid |
| `sugerencias_tutor/` | Sugerencias del tutor (sólo valid): un JSON por variante, `puntaje_mediano.json` y `entradas_gris_hsv.png`. Se regeneran con `python scripts/e5_sugerencias_tutor.py spots gris` (o `hsv`, `banco3000`), unos 10 min cada una, y después `spots medianas` |

No se versionan, porque están en `results/` y `data/`: los bancos (`results/cisutac/patchcore/spots/<escala>/banco.npz`), los mapas por foto y los recortes del banco (`data/derived/cisutac_spots_patchcore/`).

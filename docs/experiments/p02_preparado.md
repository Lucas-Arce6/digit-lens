# P2 etapa 4: ¿hace falta preparar el dibujo? (9/12/2026)

Pregunta: la red de la app acierta 99,15% con los números de MNIST tal cual vienen (28×28,
achicados a 20×20 y centrados por su centro de peso). En la app, la gente dibuja en un lienzo
de 280×280, del tamaño y en el lugar que quiere. ¿Cuánto pierde la red si no se prepara el
dibujo como los de MNIST?

Cómo: los 10.000 números de test de MNIST, cada uno recortado a su tinta, agrandado (bilineal)
hasta que su lado más largo mida lo indicado y pegado en un lienzo negro de 280×280 en tres
modos. Después, dos caminos hasta la red de la app (`models/cnn.pt`, en CPU):
- **con el preparado:** `prepare_image` (recortar, achicar a 20×20 promediando, centrar por el
  centro de peso en 28×28): lo mismo que hace la app con los trazos;
- **sin el preparado:** el lienzo entero achicado a 28×28 promediando (lo que hace la app con
  `center_drawing=no`).

| El número en el lienzo | Lado más largo | Con el preparado | Sin el preparado |
|---|---|---|---|
| Grande y centrado | 200 px | 99,06% | 98,76% |
| Chico en una esquina (arriba a la izquierda) | 50 px | 98,98% | **7,07%** |
| Mediano, corrido abajo a la derecha | 110 px | 99,02% | **9,52%** |

Referencia: MNIST tal cual, 99,15%.

Lectura:
- **Con el preparado, la red no se entera** de cómo se dibujó: pierde una décima contra MNIST
  tal cual (el agrandar y achicar suaviza un poco los bordes).
- **Sin el preparado, un número chico o corrido es otro idioma:** 7% y 9,5%, peor que adivinar
  al azar (10%). La red se acostumbró a números de 20×20 en el medio; ni siquiera los dibujos
  movidos con que practicó (hasta 2 píxeles y 10 grados) la preparan para esto.
- Grande y centrado casi coincide con o sin el preparado: un número de 200 px en el medio de 280
  queda, achicado, casi como uno de MNIST (que ocupa 20 de 28).

El grosor del trazo (`pen_ratio`, solo en la app: acá los números ya traen su tinta), medido con
trazos de prueba de un 1, un 7, un 0, un 8 y un 4: de 0,08 a 0,15 todos al 100%; con 0,03 la red
duda (el 4 al 60%); con 0,3 el 8 pasa a ser un 0 y con 0,45 también el 4 (se tapan los agujeros).
Detalle en `proyectos/p02_numeros/docs/tour-etapa-4.md`.

Lo que no mide: la letra de Lucas (eso es la etapa 5, con el modo examen) ni dibujos con el
mouse de verdad; acá los números son de MNIST, solo cambiados de tamaño y de lugar.

Programa usado (de una sola vez, no quedó en el proyecto): por cada número, recortar su tinta,
`Image.resize` bilineal al tamaño del modo, pegar en un lienzo de ceros de 280×280 y pasar por
`prepare_image` o por `Image.resize((28, 28), BOX)`; acierto = `argmax` de la red contra la
etiqueta.

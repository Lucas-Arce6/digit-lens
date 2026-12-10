# P2 etapa 3: evolución contra corregir errores (9/12/2026)

Pregunta: con la misma red simple y el mismo tiempo de GPU, ¿cuánto se queda atrás la evolución
del Proyecto 1 frente a corregir errores (backprop)? ¿Y depende del tamaño de la red?

Cómo: `python proyectos/p02_numeros/evolve.py` (perillas de fábrica) en la RTX 2060, fp16.
Para cada tamaño de red simple (8, 32, 128 y 512 neuronas) corren las dos formas de aprender,
20 segundos de GPU cada una:
- **corregir errores:** la red de la etapa 2 (Adam, `lr` 0.001, tandas de 128), sin tocar;
- **evolución:** 200 redes por generación, élite 10, torneo de 3, cruce de neuronas enteras,
  muta 1 de cada 10 números con un empujón de ±0,01; cada red se califica con 1.000 dibujos de
  entrenamiento al azar (nuevos en cada generación).

Lo que se hizo para que sea justo:
- **Mismo puntaje:** la evolución califica con el mismo error que corrige backprop (cross
  entropy, con signo menos).
- **Mismo punto de partida:** las redes de la evolución nacen con los mismos pesos al azar que
  `nn.Linear` (entre ±1/√entradas).
- **Mismo reloj:** cuenta solo el tiempo de entrenar, esperando a la GPU antes de leer la hora;
  el simulacro (5.000 dibujos de validación, uno por segundo) va con el reloj parado. Antes de
  cada tamaño, los dos calientan 3 pasos sin reloj.
- **Mismo examen:** el campeón de cada uno es la foto de su mejor simulacro, y esa foto rinde el
  examen (los 10.000 dibujos de test), con el mismo código.
- **Ventaja para la evolución, no para backprop:** sus perillas se afinaron con un barrido (abajo);
  las de backprop son las de fábrica de la etapa 2.

Logs en `runs/p02/evolucion_fabrica/` (fuera de git): `carrera.csv` (un simulacro por fila),
`resumen.csv` (una fila por corrida) y `carrera.png` (copiado a
`proyectos/p02_numeros/docs/etapa3-carrera.png`).

## 1. El resultado

| Neuronas | Números ajustables | Forma de aprender | Pasos en 20 s | Dibujos mirados | Mejor simulacro | Examen | Errores en el examen |
|---|---|---|---|---|---|---|---|
| 8 | 6.370 | corregir errores | 7.966 correcciones | 1,0 millones | 92,38% | 92,60% | 7,4% |
| 8 | 6.370 | evolución | 6.420 generaciones | 1.284 millones | 90,36% | 90,97% | 9,0% (1,2 veces más) |
| 32 | 25.450 | corregir errores | 8.150 correcciones | 1,0 millones | 95,76% | 96,42% | 3,6% |
| 32 | 25.450 | evolución | 4.653 generaciones | 931 millones | 92,64% | 93,48% | 6,5% (1,8 veces más) |
| 128 | 101.770 | corregir errores | 8.651 correcciones | 1,1 millones | 97,56% | 97,84% | 2,2% |
| 128 | 101.770 | evolución | 1.969 generaciones | 394 millones | 91,66% | 91,89% | 8,1% (3,8 veces más) |
| 512 | 407.050 | corregir errores | 8.596 correcciones | 1,1 millones | 97,92% | 98,16% | 1,8% |
| 512 | 407.050 | evolución | 521 generaciones | 104 millones | 88,92% | 89,22% | 10,8% (6 veces más) |

"Dibujos mirados" en la evolución suma todas las redes: 200 redes × 1.000 dibujos por
generación.

**Repetido:** una primera corrida completa (antes del arreglo del calentamiento por tamaño, que
pidió la revisión) dio la misma figura: 1,3 / 1,9 / 4 / 6 veces más errores. Los pasos cambian
un poco entre corridas (el reloj es real), el orden y el tamaño de la diferencia no.

## 2. Lectura
1. **Cuanto más grande la red, más se queda atrás la evolución.** La razón de errores crece con
   el tamaño: 1,2 → 1,8 → 3,8 → 6 veces. Con 8 neuronas casi empatan.
2. **Las dos tendencias van al revés.** Corregir errores mejora al agrandar la red (7,4% → 1,8%
   de errores: más neuronas, más rasgos que aprender). La evolución mejora de 8 a 32 y después
   empeora (6,5% → 8,1% → 10,8%): una red más grande tiene más números que adivinar al azar, y
   cada generación cuesta más (de 6.420 generaciones con 8 neuronas a 521 con 512).
3. **Mirar no es aprender.** La evolución miró entre 95 y 1.260 veces más dibujos que backprop y
   aprendió menos. Cada mirada le deja un solo dato por red (cuánto se equivocó: "frío o
   caliente"); a backprop, cada tanda le deja una flecha para cada uno de sus números.
4. **Velocidad:** primera vez que cada uno pasa el 90% en validación (simulacro por segundo):

   | Neuronas | Corregir errores | Evolución |
   |---|---|---|
   | 8 | 3 s | 15 s |
   | 32 | 1 s | 7 s |
   | 128 | 1 s | 11 s |
   | 512 | 1 s | nunca (88,9% a los 20 s, todavía subiendo) |

   Con más tiempo la evolución achica la diferencia, pero no al ritmo de backprop (ver perillas,
   sección 4).

Por qué igual usamos evolución en los autos: no había respuestas correctas para corregir (nadie
sabía el volantazo justo en cada instante; solo hasta dónde llegó cada auto) y el cerebro tenía
74 números, el terreno donde la evolución anda bien.

## 3. Barrido previo de la mutación (prototipo, 8 s por corrida, 32 neuronas)
Con un prototipo del mismo algoritmo (fuera del repo) antes de escribir `evolution.py`. Acierto
en validación de la red líder al final de cada corrida:

| `mutation_rate` \ `mutation_strength` | 0,003 | 0,01 | 0,03 | 0,1 | 0,3 |
|---|---|---|---|---|---|
| 0,01 | 70,2% | 87,6% | 90,4% | **90,6%** | 84,8% |
| 0,1 | 86,9% | **90,6%** | 88,7% | 77,1% | 47,3% |
| 1 | 90,2% | 89,1% | 78,4% | 34,0% | 10,0% |

La zona buena es una diagonal: mutar pocos números con empujón grande o muchos con empujón
chico. Se eligió `mutation_rate=0.1` (la de los autos) con `mutation_strength=0.01`. Con 8, 128 y
512 neuronas (10 s) se probaron cuatro combinaciones de la diagonal: quedaron a 2,5 puntos o
menos entre sí y la elegida estuvo siempre entre las dos mejores. El 0,3 de los autos rompe la evolución: los pesos de estas redes nacen ~30 veces más
chicos (cada neurona escucha 784 píxeles, no 6 sensores).

## 4. Perillas tocadas (128 neuronas)
Corridas con el agente experimentador, una por una (`evolve.py --set race_sizes=128 ...`);
logs en `runs/p02/exp_evolucion/<nombre>/`. Cada corrida vuelve a correr las dos formas.

| Perilla | Forma de aprender | Pasos | Mejor simulacro | Examen | Primera vez ≥ 90% en validación |
|---|---|---|---|---|---|
| de fábrica (20 s) | corregir errores | 8.651 | 97,56% | 97,84% | 1 s |
| de fábrica (20 s) | evolución | 1.969 gen. | 91,66% | 91,89% | 11 s |
| `mutation_strength=0.3` (la de los autos) | corregir errores | 7.912 | 97,46% | 97,90% | – |
| `mutation_strength=0.3` | evolución | 1.845 gen. | 17,06% | 17,06% | nunca |
| `race_seconds=60` | corregir errores | 24.002 | 97,68% | 97,97% | – |
| `race_seconds=60` | evolución | 5.504 gen. | 93,68% | 93,97% | 14 s |
| `fitness_size=100` | corregir errores | 8.037 | 97,46% | 97,80% | – |
| `fitness_size=100` | evolución | 2.864 gen. | 89,60% | 89,46% | nunca |

- **Empujón de los autos:** la evolución se rompe (17%): la mutación tapa a la selección.
- **Triple de tiempo:** la evolución sube de 91,9% a 94,0% en el examen y la curva no se aplanó
  (92,1% a los 30 s, 93,2% a los 50 s, 93,5% a los 60 s en validación). Sigue haciendo 3 veces
  más errores que corregir errores, y su validación a los 60 s (93,7%) es la que backprop tenía
  entre el segundo 1 (92,4%) y el 2 (94,7%). La corrida de 60 s llegó al 90% a los 14 s y la de
  fábrica a los 11 s: es la variación normal de un reloj real (los primeros 20 s son la misma
  carrera).
- **Puntaje con 100 dibujos:** 45% más generaciones, pero peor (89,5%): el puntaje ruidoso elige
  ganadoras por suerte.

## 5. Lo que no mide
- **Con redes chicas, "segundos de GPU" es más bien tiempo de mandarle trabajo a la GPU:** las
  cuentas de 8 neuronas son tan chicas que la GPU espera más de lo que calcula. Vale para los
  dos métodos.
- El tiempo de backprop incluye copiar los números de orden de cada tanda a la GPU y el
  `GradScaler` en cada paso; el de la evolución, sortear millones de números por generación.
- El campeón de la evolución en cada simulacro es la mejor de la última generación (calificada
  con 1.000 dibujos de entrenamiento), no la mejor de toda la corrida; quedarse con la foto del
  mejor simulacro compensa en parte.
- Una sola semilla por configuración (más la corrida repetida). Otras variantes de evolución
  (estrategias evolutivas, NEAT) no se probaron.

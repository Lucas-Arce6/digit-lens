# Tour de la etapa 3: evolución contra corregir errores

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![La misma red, 20 segundos de GPU: corregir errores contra evolución](etapa3-carrera.png)

**La idea de la etapa:** la misma red simple de la etapa 2, entrenada de dos formas con el mismo
tiempo de GPU (20 segundos cada una), en cuatro tamaños:
- **corregir errores** (backprop): una sola red que, tanda por tanda, recibe para cada uno de
  sus números una flechita de "movete para acá";
- **evolución**: el criadero de pilotos del Proyecto 1 (élite, torneo, cruce y mutación) con 200
  redes en vez de 200 autos.

Lo medido en tu compu (`evolve.py`, perillas de fábrica):

| Neuronas | Números ajustables | Corregir errores (examen) | Evolución (examen) | La evolución hace |
|---|---|---|---|---|
| 8 | 6.370 | 92,60% | 90,97% | 1,2 veces más errores |
| 32 | 25.450 | 96,42% | 93,48% | 1,8 veces más errores |
| 128 | 101.770 | 97,84% | 91,89% | 3,8 veces más errores |
| 512 | 407.050 | 98,16% | 89,22% | 6 veces más errores |

En 20 segundos, corregir errores hizo unas 8.000 correcciones (1 millón de dibujos mirados) con
cualquier tamaño. La evolución hizo 6.420 generaciones con 8 neuronas y 521 con 512, y miró
entre 100 y 1.300 millones de dibujos (200 redes × 1.000 dibujos por generación). Tabla
completa, el barrido de la mutación y lo que no mide: `experimentos/p02_evolucion.md`.

**La lectura:** con la red más chica casi empatan. A medida que la red crece, corregir errores
mejora (más neuronas, más rasgos que puede aprender) y la evolución, pasadas las 32 neuronas,
empeora: con 512 neuronas hace 6 veces más errores. Y fijate en los dibujos mirados: la
evolución miró cientos de veces más dibujos y aprendió menos.

## Por qué pasa esto: frío o caliente contra un mapa con flechas
- **La evolución juega a "frío o caliente".** Cada generación prueba 200 redes y lo único que se
  entera de cada una es un número: cuánto se equivocó. No sabe *qué* número de la red tuvo la
  culpa. Prueba cambios al azar y se queda con los que, por suerte, mejoraron.
- **Corregir errores tiene un mapa con una flecha por número.** Con una sola pasada, backprop le
  dice a cada uno de los 100.000 números "si te movés un pelito para acá, el error baja". Todos
  mejoran a la vez, en la dirección justa.
- **Por qué el tamaño importa:** con 74 números (el auto) o 6.000 (la red de 8 neuronas), probar
  al azar todavía encuentra cambios buenos seguido. Con 400.000, un empujón al azar casi siempre
  arruina tanto como arregla, y además cada generación tarda más (200 redes grandes que evaluar):
  con 512 neuronas la evolución llegó a 521 generaciones en 20 segundos, contra
  6.420 con 8.

**¿Y por qué en los autos usamos evolución?** Porque para corregir errores hace falta saber la
respuesta correcta de cada ejemplo ("este dibujo es un 7"). En la pista nadie sabía cuál era el
volantazo correcto en cada instante: solo se sabía, al final, hasta dónde llegó cada auto. Con
eso alcanza para evolucionar, no para corregir. Además el cerebro era chico (74 números), justo
donde la evolución anda bien.

## 1. La población de redes (`digits/evolution.py`, `Population`)
- **Qué hace:** las 200 redes viven en la GPU como cuatro planillas apiladas, una hoja por red
  (filas = neuronas, como la planilla W del módulo 1). Para calificarlas, todas miran los mismos
  dibujos **a la vez**, con una sola cuenta: los 200 autos pensando juntos, pero en la GPU.
- **Recibe → devuelve:** cuántas redes y cuántas neuronas → la población. Al nacer, cada peso
  sale al azar igual que en la red de backprop (`nn.Linear`): la carrera es pareja desde la
  largada. `to_mlp(i)` copia la red `i` a una red simple más, para que rinda el mismo simulacro
  y el mismo examen que la otra.
- **Perillas:** `population` (200) y el tamaño de las redes, `race_sizes`.
- **Síntoma si anda mal:** si pedís más redes o más grandes de las que entran en los 6 GB,
  frena antes de empezar y te dice qué achicar (200 redes de 512 neuronas usan 2,2 GB medidos;
  `race_sizes=1024` no arranca).

## 2. El puntaje (`fitness`)
- **Qué hace:** en cada generación se sacan 1.000 dibujos de entrenamiento al azar y cada red
  los adivina. Su puntaje es "menos su error", el **mismo error** que corrige backprop: no solo
  si acertó, sino cuán segura estaba de la respuesta correcta (como el progreso fino por la
  pista, que casi no deja empates). Así las dos formas de aprender usan el mismo puntaje; lo
  único distinto es qué hacen con él.
- **Recibe → devuelve:** la población y los dibujos → un puntaje por red (0 sería perfecto).
- **Perilla:** `fitness_size` (1.000 dibujos).
- **Síntoma si anda mal:** muy pocos dibujos y gana la red con suerte en ese puñado (puntaje
  ruidoso); muchos, y cada generación tarda más. Una red rota (pesos tan grandes que dan `nan`)
  queda última: si no, ganaría todos los torneos.

## 3. El criadero (`tournament`, `crossover`, `mutate`, `next_generation`)
- **Qué hace:** el mismo del Proyecto 1. Élite: las 10 mejores pasan intactas. Torneo: de 3 al
  azar, gana la de menos error. Cruce: la hija se lleva cada neurona **entera** de la mamá o del
  papá (sus 784 pesos, su sesgo y lo que le dice a cada número), como los asesores de los autos.
  Mutación: 1 de cada 10 números recibe un empujoncito.
- **Lo único distinto:** el empujón es de ±0,01, no de ±0,3 como en los autos. Acá cada neurona
  escucha 784 píxeles (en los autos, 6 sensores), así que sus pesos nacen unas 30 veces más
  chicos: un empujón de 0,3 es como girar el volante entero cuando había que corregir un grado.
- **Perillas:** `elite` (10), `tournament_size` (3), `mutation_rate` (0,1), `mutation_strength`
  (0,01).
- **Síntoma si anda mal:** con el empujón de los autos (`mutation_strength=0.3`) la evolución
  se queda en 17%, casi adivinando al azar (medido, ver perillas): cada hija nace con cambios tan
  grandes que pierde lo que heredó. Es el síntoma de "mutación alta" del Proyecto 1: el mejor
  no sube.
- **Copias:** la élite y las hijas son siempre planillas nuevas (la lección del `.copy()`): hay
  tests que vigilan que mutar una hija no toque a nadie más.

## 4. El reloj de ajedrez (`digits/race.py`, `Stopwatch`)
- **Qué hace:** como el reloj de una partida de ajedrez: corre solo mientras el corredor
  entrena y se para durante el simulacro, así medir no le come tiempo a nadie. Antes de mirar la
  hora espera a que la GPU termine (`synchronize`, la cocina donde dejás el pedido de la etapa
  1): si no, el reloj mediría cuándo se *pidió* el trabajo, no cuándo se terminó.
- **Recibe → devuelve:** el trabajo de un paso → los segundos acumulados.
- **Perillas:** `race_seconds` (20 s por corredor y tamaño) y `check_every` (un simulacro por
  segundo).
- **Síntoma si anda mal:** sin esperar a la GPU, un método parecería rapidísimo y haría
  "trampa" sin querer. Hay un test que comprueba que el simulacro no se cuenta.

## 5. Los dos corredores y la carrera (`BackpropRunner`, `EvolutionRunner`, `run_race`)
- **Qué hace:** los dos tienen la misma forma: `step()` (una corrección de 128 dibujos, o una
  generación entera) y `champion()` (la red que los representa ahora: la red de backprop, o la
  mejor de la última generación). `run_race` los hace correr con el reloj, les toma el simulacro
  en el segundo 0 (los dos largan del mismo lugar: ~10%, adivinar al azar), cada segundo y al
  final, y se queda con la **foto del mejor simulacro**, que rinde el examen final. Es la misma
  regla de la etapa 2: al campeón se lo elige con una pista que no vio.
- **Recibe → devuelve:** un corredor y las pilas de dibujos → la historia de simulacros, cuántos
  pasos dio, cuántos dibujos miró y el examen final.
- **Detalle justo:** antes de cada tamaño, los dos corredores calientan unos pasos **sin reloj**
  (`warm_up`): la primera cuenta de cada tamaño prepara herramientas y pide memoria (prender el
  horno), y eso no tiene que caerle a nadie. Lo encontró la revisión: con un solo calentamiento
  chico, la evolución de 512 neuronas pagaba 2 GB de memoria con el reloj corriendo.

## 6. El programa y el gráfico (`evolve.py`, `save_evolution_chart`)
- **Qué hace:** corre los cuatro tamaños, imprime una fila por corrida y al final cuántos
  errores más hace la evolución en el examen. Deja en `runs/p02/evolucion/` los simulacros
  (`carrera.csv`), una fila por corrida (`resumen.csv`) y el gráfico (`carrera.png`, se regraba
  después de cada corrida: se puede mirar mientras corre).
- **Cómo leer el gráfico:** un panel por tamaño, de izquierda a derecha redes más grandes. Azul,
  corregir errores; naranja, evolución. Mirá cómo se abre la distancia entre las dos líneas.
- **En VS Code:** "Números: evolución contra corregir errores" (unos 3 minutos) y "Números:
  evolución con perillas (--set)".

## Perillas para tocar
Las tres con la red de 128 neuronas, desde la carpeta neural_networks (o el botón "Números:
evolución con perillas (--set)" de VS Code, pegando lo que va después de `evolve.py`). De
fábrica, con 128 neuronas: corregir errores 97,84% y evolución 91,89% en el examen. Ya las medí;
corrélas y fijate si te da parecido (el reloj es real: cambia un poco).

1. **El empujón de los autos:** `python proyectos/p02_numeros/evolve.py --set race_sizes=128 --set
   mutation_strength=0.3`
   - Qué debería pasar: la evolución se rompe. **Medido: 17,06%** (casi al azar), contra 91,89%.
     Corregir errores, igual que siempre (97,90%): no usa esa perilla.
   - Qué enseña: la mutación es el precio de probar; si el empujón es enorme para el tamaño de
     los pesos, cada hija olvida lo que heredó y la selección no llega a acumular nada.
2. **El triple de tiempo:** `python proyectos/p02_numeros/evolve.py --set race_sizes=128 --set
   race_seconds=60`
   - Qué debería pasar: la evolución sigue subiendo, despacio. **Medido: 93,97%** a los 60 s
     (91,89% a los 20 s); corregir errores, 97,97%. La evolución sigue haciendo 3 veces más
     errores, y su 93,7% de validación a los 60 s es lo que corregir errores tenía entre el
     segundo 1 y el 2.
   - Qué enseña: no es que a la evolución le falte un ratito; aprende mucho más lento por cada
     segundo de GPU.
3. **Calificar con menos dibujos:** `python proyectos/p02_numeros/evolve.py --set race_sizes=128
   --set fitness_size=100`
   - Qué debería pasar: más generaciones (cada una mira menos), pero peor resultado. **Medido:
     2.864 generaciones** (contra 1.969) **y 89,46%** (contra 91,89%); nunca pasa el 90% en
     validación.
   - Qué enseña: con 100 dibujos el puntaje es ruidoso y gana la red que tuvo suerte en ese
     puñado, como elegir al mejor piloto por una sola curva. Más rápido no es mejor si la
     elección sale mal.

## Qué tocar si...
| Síntoma | Primera perilla |
|---|---|
| La evolución se queda en 10-50% | bajar `mutation_strength` (el empujón es demasiado grande) |
| La evolución sube muy lento, sin saltos | subir un poco `mutation_strength` o `mutation_rate` |
| Todas las redes iguales, nada mejora | más variedad: `tournament_size` más chico, menos `elite` |
| "No entra en la memoria de la GPU" | achicar `race_sizes`, `population` o `fitness_size` |
| Los números cambian un poco entre corridas | normal: el reloj real nunca da exactamente los mismos pasos |

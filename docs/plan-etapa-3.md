# Etapa 3: evolución contra corregir errores (plan de implementación)

> **Para agentes:** ejecución nativa tarea por tarea, como en las etapas 1 y 2.

**Objetivo:** la misma red simple (`MLP`) entrenada de dos formas, con el mismo tiempo de GPU:
**corrigiendo errores** (backprop, la de la etapa 2) y por **evolución** (la del Proyecto 1:
élite, torneo, cruce y mutación, reescrita en PyTorch con la población entera evaluada de una).
Se repite con redes de distinto tamaño para medir si, cuanto más grande la red, más se queda
atrás la evolución. Resultado: un gráfico de acierto contra segundos y
`docs/experiments/p02_evolucion.md`.

**Arquitectura:** `digits/evolution.py` (la población de redes y el criadero), `digits/race.py`
(el reloj de ajedrez y los dos corredores con la misma interfaz: `step()` y `champion()`) y el
gráfico en `digits/report.py`. El programa `evolve.py` los une.

**Stack:** el de la etapa 2 (PyTorch 2.15.0+cu132, matplotlib 3.11). Sin dependencias nuevas.

## Decisiones (medidas con un prototipo antes de escribir el código)
- **Mismo puntaje para los dos:** la evolución califica a cada red con el mismo error que corrige
  backprop (cross entropy) sobre una muestra de dibujos de entrenamiento. Es el "progreso fino"
  del Proyecto 1: no solo si acertó, sino cuán segura estaba de la respuesta correcta. Así lo
  único distinto es **cómo** se usa ese puntaje.
- **Mismo punto de partida:** cada red de la población nace con los mismos pesos al azar que
  PyTorch le da a la red simple (`nn.Linear`: entre ±1/√entradas).
- **Mismo reloj:** cuenta solo el tiempo de entrenar (se espera a la GPU antes de leerlo, la
  lección del synchronize); el simulacro (validación) se toma con el reloj parado.
- **Perillas de la evolución afinadas, las de backprop de fábrica:** barrido de 15 combinaciones
  (`mutation_rate` 0,01/0,1/1 × `mutation_strength` 0,003 a 0,3) con 32 neuronas. La mejor zona:
  `mutation_rate=0.1`, `mutation_strength=0.01`. El 0,3 del Proyecto 1 la rompe (47%): acá cada
  neurona escucha 784 píxeles y sus pesos nacen ~30 veces más chicos. Backprop usa las perillas
  de la etapa 2 sin tocar: si hay ventaja, es para la evolución.
- **Tamaños:** 8, 32, 128 y 512 neuronas (6.370 a 407.050 números). 512 con 200 redes es lo más
  grande que entra holgado en los 6 GB de la RTX 2060.
- **El campeón de la evolución es una red simple más:** el mejor individuo se copia a un `MLP` y
  rinde el mismo simulacro y el mismo examen que la red de backprop (mismo `evaluate`).

## Review Focus
1. Copias, la lección del `.copy()`: la élite y los hijos nunca comparten memoria con los padres;
   mutar un hijo no toca a nadie más. Test en la tarea 2.
2. Reloj justo: el simulacro no se cuenta y se espera a la GPU antes de leer la hora. Test en la
   tarea 3.
3. El campeón copiado a un `MLP` da exactamente lo mismo que dentro de la población (pesos en el
   lugar correcto: filas = neuronas). Test en la tarea 2.
4. Torneo y élite eligen por el puntaje correcto (menos error = mejor), no al revés. Test en la
   tarea 2.
5. Un tamaño que no entra en la GPU frena antes de empezar, con un mensaje en castellano, no con
   un "CUDA out of memory" a mitad de la carrera. Test en la tarea 1.

---

### Tarea 1: las perillas de la etapa 3
**Archivos:** `digits/config.py`; test `tests/test_p02_config.py`
- `population=200`, `elite=10`, `tournament_size=3`, `mutation_rate=0.1`,
  `mutation_strength=0.01`, `fitness_size=1000`, `race_seconds=20.0`, `check_every=1.0`,
  `race_sizes="8,32,128,512"`, y `Config.race_hidden_sizes()` que lo lee como números.
- Validación: `elite < population`, `0 <= mutation_rate <= 1`, `race_sizes` con números
  positivos, y redes × neuronas como mucho 102.400 (200 × 512: lo medido que entra).

### Tarea 2: la población y el criadero (`digits/evolution.py`)
- `Population` (pesos de las N redes en cuatro planillas, filas = neuronas como en `nn.Linear`):
  `random`, `select` (copia), `concat`, `logits` (todas las redes con los mismos dibujos, de
  una), `to_mlp(i)`.
- `fitness`, `tournament`, `crossover` (neuronas enteras, como los asesores del Proyecto 1),
  `mutate`, `next_generation`.
- Tests: forma y rango de los pesos al nacer, `to_mlp` igual a `logits`, menos error = más
  puntaje, el torneo elige al de mejor puntaje, cruce con neuronas enteras, la mutación no toca
  al padre, la élite pasa intacta y en orden.

### Tarea 3: la carrera (`digits/race.py`)
- `Stopwatch` (reloj de ajedrez), `BackpropRunner` y `EvolutionRunner` (`step()`,
  `champion()`), `run_race()` → `RaceResult` con los puntos (segundos, acierto en validación),
  el examen de test de la mejor foto y cuántos dibujos miró.
- Tests: el reloj no cuenta lo de afuera, la carrera respeta el tiempo, arranca en el segundo 0,
  los dos corredores mejoran con dígitos de mentira, el campeón es la mejor foto.

### Tarea 4: el gráfico y `evolve.py`
- `save_evolution_chart`: un panel por tamaño (acierto contra segundos, los dos métodos).
- `evolve.py --set ...`: imprime la tabla, guarda `runs/p02/evolucion/carrera.csv` y
  `carrera.png`. Botones en `.vscode/launch.json`.
- Tests: guarda todo, imprime la tabla, perilla mala sale limpio.

### Tarea 5: el experimento y el tour
- Correr `evolve.py` en la GPU, escribir `docs/experiments/p02_evolucion.md` y
  `docs/tour-etapa-3.md` con el gráfico.

# digit-lens

**Draw a digit and watch a convolutional neural network read it: the 28×28 image it actually
receives, how sure it is about each digit, and every filter that lights up.**

By **Lucas Arce** · [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [Live demo](https://lucas-arce6.github.io/digit-lens/) · [Resumen en español](#resumen-en-español)

- **99.15%** on MNIST's 10,000 test digits, with a network of 20,490 weights trained in 41 seconds.
- **88%** on 100 digits of my own handwriting, in a blind test. Its weak spot is the way I write
  my 1s.
- **What I found:** preparing the drawing matters more than the network. The same small digit in a
  corner is read right 99% of the time, or 7% if that step is skipped.

![Drawing a 9 in the app: with only the loop drawn, the network reads a 0; when the stem is added, it reads a 9. A frame follows the drawing, and two lines lead from it to where it lands in the 28×28 grid the network receives; next to them, the confidence bars](docs/media/draw-a-nine.gif)

*Drawing a 9. With only the loop, the network is sure it's a 0; the stem turns it into a 9. In
the middle, what the network really gets: the strokes redrawn, cropped, shrunk and centered
like the MNIST digits it learned from.*

**[▶ Try it in your browser](https://lucas-arce6.github.io/digit-lens/)**. The page loads
instantly; the network runs on a free server that sleeps after 15 minutes without visitors, so
the first answer can take 40 seconds to a minute (the page tells you).

PyTorch on a GPU (RTX 2060, fp16 mixed precision) · FastAPI · SQLite with plain SQL ·
Docker · plain JavaScript and Canvas.

## What it does

- **Guesses while you draw.** Mouse, pen or finger; a prediction at most every 150 ms, no
  button to press.
- **Shows what the network sees.** The browser sends the strokes, not a picture. The server
  redraws them and prepares them the way MNIST was built: cropped to the ink, shrunk to fit
  20×20 and centered by its center of mass in a 28×28 grid. That grid is what you see in the
  middle, and it's exactly what the network gets.
- **Opens up the network.** The 16 filters of the first layer (3×3 each, blue wants ink, orange
  wants background), where each one lights up on your digit, and the 32 maps of the second layer.
- **Tests your handwriting against MNIST** (when you run it on your computer). A blind exam
  asks for 100 digits in shuffled order and shows nothing until the end, so you can't adapt your
  strokes to the network. Every drawing goes to SQLite with the network version and settings
  that graded it, and the report is built with plain SQL, shown next to each block.
- **Re-grades without redrawing.** The raw strokes are stored, so a saved exam can be graded
  again with another network or other preprocessing.

![Inside the network for that 9: 16 first-layer filters, each beside the map of where it lights up, and the 32 maps of the second layer](docs/media/lenses.png)

## Results

All numbers come from the programs in this repo, run on my desktop (Intel i7-8700, RTX 2060
6 GB). MNIST's 60,000 training digits are split into 55,000 to train on and 5,000 for
validation: the saved model is the epoch with the best validation accuracy. The 10,000 test
digits never pick an epoch, but I did use them to compare the networks below, and I chose the
app's recipe after that comparison. So 99.15% is slightly optimistic: a test set seen only once,
at the very end, would likely score a little lower.

### The network: 99.15% on MNIST, trained in 41 seconds

| Network | Weights | Test accuracy | Test digits shifted 3 px | Training |
|---|---|---|---|---|
| MLP (one hidden layer of 128) | 101,770 | 97.83% | 52.25% | 10 epochs, 11.5 s |
| CNN (8 + 16 filters) | 9,098 | 98.69% | 79.16% | 10 epochs, 16.3 s |
| CNN (8 + 16 filters), trained on shifted and rotated digits | 9,098 | 98.55% | 93.84% | 10 epochs, 19.4 s |
| **CNN of the app** (16 + 32 filters, augmented, lr 0.003) | 20,490 | **99.15%** | **97.35%** | 20 epochs, 41 s |

The first three rows share every setting, so they compare fairly. The CNN has 11 times fewer
weights than the MLP and makes fewer mistakes; the difference shows when the digit moves: shift
it 3 pixels and the MLP gets half of them wrong.

### Preparing the drawing matters more than the network

People draw on a 280×280 canvas, at any size and anywhere. I took the 10,000 MNIST test digits,
pasted them on a 280×280 canvas in three ways and measured the app's network with and without
the preparation step:

| Digit on the canvas | Prepared like MNIST | Just shrunk to 28×28 |
|---|---|---|
| Large and centered (200 px) | 99.06% | 98.76% |
| Small, in a corner (50 px) | 98.98% | **7.07%** |
| Medium, shifted to the bottom right (110 px) | 99.02% | **9.52%** |

Without preparation, a small digit in a corner scores worse than guessing at random. The network
learned digits of a certain size in the middle of the frame; everything else is a foreign
language to it, even after training on shifted digits. Details:
[`docs/experiments/p02_preparado.md`](docs/experiments/p02_preparado.md) (in Spanish).

### Backpropagation vs. the genetic algorithm of my previous project

In [neuroevolution-cars](https://github.com/Lucas-Arce6/neuroevolution-cars) a genetic
algorithm taught 200 cars to drive. Here the same idea trains the MLP on MNIST, against
backpropagation: same network, same weight initialization, same score, same 20 seconds of GPU
each (the clock stops for validation), and the evolution's mutation rate and strength tuned with
a sweep first.

![Validation accuracy over 20 seconds of GPU for backpropagation and evolution, with networks of 8, 32, 128 and 512 hidden neurons: backpropagation stays on top and the gap grows with the network](docs/media/backprop-vs-evolution.png)

The bigger the network, the further evolution falls behind: on the test set it makes 1.2, 1.8,
3.8 and 6 times more errors, from 8 to 512 neurons. Backpropagation gets better with more
neurons; evolution peaks at 32 and then gets worse, because it has more numbers to guess and
each generation costs more. It also looked at 95 to 1,260 times more images and learned less:
each look gives evolution one number per network (how wrong it was), while backpropagation gets
a direction for every weight. Evolution still made sense for the cars: there was no right answer
to correct at each instant, and the brain had 74 numbers. Details and the knob sweeps:
[`docs/experiments/p02_evolucion.md`](docs/experiments/p02_evolucion.md).

### The GPU

Multiplying two 4096×4096 matrices: 343 ms on the CPU, 31.5 ms on the GPU (×11) and 7.7 ms on
the GPU in fp16 (×45). The RTX 2060 has no native bf16, so training uses fp16 mixed precision
with a gradient scaler.

### Your handwriting against MNIST

I took the blind test myself: 100 digits, 10 of each, without seeing what the network said.
It read **88%** of my handwriting, against 99.15% on MNIST. Its weak spot is my 1s (6 of 10): I
write them with a long flag on top, as is common in Argentina, and it read three of them as 7s,
one at 100% confidence. MNIST was written in the United States, where a 1 is mostly a single
straight stroke. Finding that kind of gap is what the test is for.

![The report: accuracy per digit with the MNIST reference, the most common confusions, the misread drawings, and the SQL query behind each block](docs/media/report.png)

*The report, from a test exam with synthetic strokes.*

## How it works

| Decision | Why |
|---|---|
| The network runs on the server (FastAPI), not in the browser | The preprocessing exists once, in Python, tested with pytest. The online demo pays for it with a cold start |
| The browser sends strokes, not an image | The server redraws them with a pen proportional to the digit's size (the ink of MNIST's 1s), so the canvas size doesn't matter, and the strokes can be stored and re-graded |
| The best epoch is picked on 5,000 validation digits, never on the test set | Picking it by its test score would leak the exam into the training |
| MNIST lives on the GPU as bytes, no DataLoader | All 70,000 digits are 55 MB; batches are sliced in place, so an epoch of the MLP takes about a second |
| A small CNN: 16 + 32 filters, 20,490 weights | Every filter fits on screen, and it already reaches 99.15% |
| Feature maps travel as base64 bytes | The 48 maps are about 25 KB, against about 65 KB as JSON lists of numbers |
| Every drawing is stored with a hash of the model file and the preprocessing settings | The report only compares drawings graded the same way; `rescore.py` re-grades an exam with another setup on an in-memory copy |
| The exam hides the answers until the end | If you saw the network misread your 7s, you'd start drawing them differently, and the exam would measure that |
| `query.py` opens the database read-only | A SQL console you can't break the data with (and `ATTACH` is disabled, which also blocks `VACUUM INTO`) |
| Docker with CPU-only PyTorch, a non-root user and a volume for the drawings | The image skips 3 GB of CUDA, and drawings survive rebuilding the container |
| Online: the page on GitHub Pages, the API on Render's free plan, no database | The page opens instantly and waits for the API to wake up; strangers' drawings aren't stored (the free disk is wiped anyway). Browsers only let that page call the API (CORS) |

## Run it

Python 3.13. Tested on Windows 11 with an RTX 2060 and on GitHub's Linux runners (CPU only).

```bash
git clone https://github.com/Lucas-Arce6/digit-lens.git
cd digit-lens
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux: source .venv/bin/activate
pip install -r requirements.txt # PyTorch with CUDA 13.2; without an NVIDIA GPU: requirements-ci.txt

python serve.py                 # the app, on http://127.0.0.1:8000 (drawings go to data/p02/)
python gpu_check.py             # CPU vs GPU, fp32 and fp16
python train.py                 # train the MLP: curves, mistakes gallery, what each neuron looks for
python train.py --set model=cnn --set conv1_channels=16 --set conv2_channels=32 --set augment=yes --set lr=0.003 --set epochs=20
python evolve.py                # backpropagation vs. evolution (about 3 minutes on the GPU)
python rescore.py               # re-grade your saved exam with other settings
python query.py                 # read-only SQL console on your drawings
python -m pytest -q             # the tests
```

Every setting lives in one `Config` dataclass and can be changed from the command line, for
example `python serve.py --set center_drawing=no` to watch the network fail without the
preparation step.

With Docker (CPU-only PyTorch; drawings are kept in a volume):

```bash
docker build -t digit-lens .
docker run --rm -p 127.0.0.1:8000:8000 -v digit-lens-data:/data digit-lens
```

The online demo is the same image on Render ([`render.yaml`](render.yaml)) and a copy of the
page built by [`build_page.py`](build_page.py) on GitHub Pages
([`.github/workflows/page.yml`](.github/workflows/page.yml)).

## Built with Claude Code

I built it with [Claude Code](https://claude.com/claude-code) as my pair programmer, one stage
at a time. I set the design and the decisions, ran the experiments and read the results;
Claude Code wrote the code test-first, and an independent review agent checked every stage
before it was merged. Each stage is a reviewed pull request:

1. [PyTorch on the GPU](https://github.com/Lucas-Arce6/digit-lens/pull/1): CPU vs GPU, fp32 and fp16
2. [Train an MLP and a CNN on MNIST](https://github.com/Lucas-Arce6/digit-lens/pull/2), with mixed precision
3. [Backpropagation vs. evolution](https://github.com/Lucas-Arce6/digit-lens/pull/3), same network and GPU time
4. [The app](https://github.com/Lucas-Arce6/digit-lens/pull/4): draw a digit and see what the network sees
5. [Your handwriting in SQLite](https://github.com/Lucas-Arce6/digit-lens/pull/5), a blind exam and Docker
6. [Publishing it](https://github.com/Lucas-Arce6/digit-lens/pull/6): the online demo, CI and this README

The code comments and docstrings are in Spanish, my language; names are in English.

## What I learned

- A model is only as good as the match between what it trained on and what it gets. The same
  network reads a small digit in a corner at 99% or at 7%, depending on one preparation step.
- Backpropagation gets a direction for every weight from each batch; evolution only gets a
  score per network. With a few dozen weights that's enough; with hundreds of thousands it isn't.
- The GPU is fast only if you give it big batches of work and wait for it before reading the
  clock.
- A free server sleeps. Measure the cold start and design the page around it, instead of
  hoping nobody notices.

## Author

Lucas Arce, from Argentina. [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [GitHub](https://github.com/Lucas-Arce6)

My other projects:

- [neuroevolution-cars](https://github.com/Lucas-Arce6/neuroevolution-cars): 200 cars learn to drive with a genetic algorithm, in plain NumPy
- [rl-vs-evolution-cars](https://github.com/Lucas-Arce6/rl-vs-evolution-cars): the same car trained by evolution and by reinforcement learning (PPO)
- [quixote-gpt](https://github.com/Lucas-Arce6/quixote-gpt): a small GPT written from scratch that learned to write from *Don Quixote*

## Resumen en español

**digit-lens** es una app donde dibujás un número y ves cómo lo lee una red neuronal
convolucional: la imagen de 28×28 que recibe de verdad, qué tan segura está de cada número y
dónde se enciende cada una de sus lupitas (filtros). La red, entrenada con PyTorch en una RTX
2060 en fp16, acierta el 99,15% de los 10.000 números de prueba de MNIST y se entrena en 41
segundos.

Lo más interesante que medí: **preparar el dibujo pesa más que la red**. Un número chico en una
esquina, recortado, achicado y centrado como los de MNIST, se lee al 99%; sin ese paso, al 7%,
peor que adivinar. Y comparé la evolución del proyecto anterior (los autos) con corregir errores
(backprop), con la misma red y el mismo tiempo de GPU: cuanto más grande la red, más se queda
atrás la evolución (6 veces más errores con 512 neuronas).

En tu compu, la app tiene además un examen de 100 números a ciegas que compara tu letra con
MNIST (con la mía acierta el 88%: mis 1, con la bandera arriba como se escriben acá, los lee como
7), con los dibujos guardados en SQLite y el boletín armado con consultas SQL, sin
ORM. Corre también en Docker. La demo online tiene la página en GitHub Pages y la API (FastAPI)
en Render gratis, que se duerme: la página avisa mientras despierta.

Lo construí con Claude Code, etapa por etapa, con tests y un pull request revisado en cada una.

## License

MIT, see [LICENSE](LICENSE). The page uses the [Archivo](https://github.com/Omnibus-Type/Archivo)
and [Recursive](https://www.recursive.design/) fonts (SIL Open Font License, in
`app/static/fonts/`).

# digit-lens

**Work in progress.** Draw a digit and watch what a convolutional neural network sees: the
28×28 image it receives, how sure it is about each digit, and the filters that light up. Then
take a 100-digit blind exam and compare the network's accuracy on *your* handwriting with its
accuracy on MNIST.

PyTorch on a GPU (RTX 2060, mixed precision), FastAPI, SQLite and Docker. Built stage by stage
with [Claude Code](https://claude.com/claude-code): each stage arrives as a reviewed pull request.

![The app: your drawing, what the network sees, and which digit it thinks it is](docs/etapa4-app.png)

Run the app (Python 3.13, from this folder):

```bash
pip install -r requirements.txt
python serve.py            # opens http://127.0.0.1:8000
```

Or with Docker (CPU-only PyTorch; drawings are kept in a volume):

```bash
docker build -t digit-lens .
docker run --rm -p 127.0.0.1:8000:8000 -v digit-lens-data:/data digit-lens
```

## Your handwriting against MNIST

Every drawing you confirm or correct is stored in SQLite, together with the network version
and preprocessing settings that graded it. The **exam** asks for 100 digits in shuffled order
and reveals nothing until the end, so you can't unconsciously adapt your strokes to the
network. The report is built with hand-written SQL (`GROUP BY`, `JOIN`), shown next to each
block.

![The report: accuracy per digit, MNIST reference ticks, confusions and the SQL behind them](docs/etapa5-tu-letra.png)

Because the raw strokes are stored, a saved exam can be re-graded with another model or other
preprocessing without drawing again (on an in-memory copy; the database is never modified):

```bash
python rescore.py --set center_drawing=no    # how much does preprocessing help?
python query.py                              # read-only SQL console
```

*En construcción: dibujás un número y ves lo que ve una red convolucional. Después, un examen
de 100 números a ciegas compara cómo lee tu letra con cómo lee MNIST, con los dibujos guardados
en SQLite y la app empaquetada en Docker.*

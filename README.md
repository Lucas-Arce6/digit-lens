# digit-lens

**Work in progress.** Draw a digit and watch what a convolutional neural network sees: the
28×28 image it receives, how sure it is about each digit, and the filters that light up.

PyTorch on a GPU (RTX 2060, mixed precision), FastAPI, SQLite and Docker. Built stage by stage
with [Claude Code](https://claude.com/claude-code): each stage arrives as a reviewed pull request.

![The app: your drawing, what the network sees, and which digit it thinks it is](docs/etapa4-app.png)

Run the app (Python 3.13, from this folder):

```bash
pip install -r requirements.txt
python serve.py            # opens http://127.0.0.1:8000
```

*En construcción: dibujás un número y ves lo que ve una red convolucional.*

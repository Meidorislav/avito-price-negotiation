# Price Negotiation on Avito

**[English](README.md)** | [Русский](i18n/README.ru.md)

Take-home assignment for a Data Science Engineer position at Avito.

A BiLSTM extracts the highest price a buyer offers, preserving the original wording and formatting. If the buyer makes no offer, the model returns `NONE`.

Macro-F1 across four categories on `val.csv` after filtering predictions is **0.8496**.

## How to run

Place `train.csv`, `val.csv`, and `test.csv` in `data/` and install the dependencies.

```bash
uv sync --locked
```

If `checkpoints/best.pt` is missing, run all cells in `02_train.ipynb` using the kernel from `.venv`. Preprocessing runs automatically.

Run this command from the project root to generate and validate `answer.csv`.

```bash
uv run --locked python predict.py
```

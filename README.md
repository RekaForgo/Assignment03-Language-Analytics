# Assignment 3 — n-gram Language Models

A generative n-gram language model trained on Project Gutenberg texts. Built for Assignment 3 in Language Analytics (Spring 2026).

## Project structure

```
.
├── in/
│   └── gutenberg/           
├── models/                   ← saved models (created automatically)
├── out/                      ← comparison CSV (created automatically)
├── src/
│   ├── ngrammodel.py         ← NgramModel class
│   ├── train.py              ← train a single model
│   ├── train_all.py          ← train the six variants used in the report
│   ├── generate.py           ← generate text from a saved model
│   └── compare.py            ← run the full comparison grid
├── requirements.txt
└── README.md
```

## Setup

All commands below should be run from the **project root**.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

The first run also downloads the NLTK resources it needs (`punkt_tab`, `stopwords`, `vader_lexicon`) automatically.

### 2. Add training data

Place one or more `.txt` files in `in/gutenberg/`. If the folder is empty, download a few plain-text books from <https://www.gutenberg.org/> and drop them in.

## Training

### Single model

```bash
python src/train.py
```

This trains a trigram (n = 3) with no smoothing on `in/gutenberg/` and saves it to `models/3gram.json`.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_dir` | `str` | `in/gutenberg` | Folder containing `.txt` files |
| `--n` | `int` | `3` | N-gram size (2 = bigram, 3 = trigram, …) |
| `--smoothing` | `float` | `0.0` | Laplace smoothing α (0 = no smoothing) |
| `--output` | `str` | `models/<n>gram.json` | Where to save the trained model |

Examples:

```bash
# Bigram
python src/train.py --n 2

# 4-gram with Laplace smoothing, custom output path
python src/train.py --n 4 --smoothing 1.0 --output models/4gram_smooth.json

# Train on a different corpus
python src/train.py --data_dir in/my_data --n 3
```

### All variants used in the report

```bash
python src/train_all.py
```

Trains six models — bigram, trigram, and 4-gram, each with and without Laplace smoothing — and writes them to `models/`. This is the set consumed by `compare.py`.

## Generating text

```bash
python src/generate.py
```

Loads `models/3gram.json` and generates 50 tokens from the seed `"the map"`.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model` | `str` | `models/3gram.json` | Path to a saved model JSON |
| `--seed_word` | `str` | `the map` | Seed word(s) to start generation |
| `--length` | `int` | `50` | Tokens to generate after the seed |
| `--top_k` | `int` | `0` | Keep only the k most likely next words (0 = disabled) |
| `--temperature` | `float` | `1.0` | Sampling temperature (< 1 = conservative, > 1 = creative) |
| `--num_samples` | `int` | `1` | Number of independent samples to generate |

Examples:

```bash
# Use a different model
python src/generate.py --model models/bigram.json --seed_word "death"

# Longer output, custom seed
python src/generate.py --seed_word "in the" --length 100

# Top-k sampling (draw only from the 5 most likely next words)
python src/generate.py --seed_word "once upon" --top_k 5

# Higher temperature (more creative)
python src/generate.py --seed_word "the king" --temperature 1.5

# Three independent samples for comparison
python src/generate.py --seed_word "war" --num_samples 3
```

## Running the comparison grid

```bash
python src/compare.py
```

Generates text from the same seed (`"the witch looked"`, length 50) across every combination of the six models, three top-k values (0, 5, 10), and three temperatures (0.5, 1.0, 1.5) — 54 samples in total. Results are written to `out/comparison.csv` and used to produce the examples in the report.

Requires `train_all.py` to have been run first.

## Notes

- Stupid backoff is used during generation, so the seed does **not** need to appear in the training data. That said, generation from a completely unseen seed collapses quickly. The backoff penalty compounds each time the context is shortened, and output becomes essentially random.
- Temperature and top-k combine: low temperature with moderate top-k is conservative, high temperature with a large top-k is most diverse.
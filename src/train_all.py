"""
train_all.py — Train all model variants for comparison.

Creates 6 models:
  bigram, bigram_smooth, trigram, trigram_smooth, 4gram, 4gram_smooth

Run from the project root:
    python src/train_all.py
"""

import os
import sys
import nltk

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ngrammodel import NgramModel

NLTK_RESOURCES = ("punkt_tab", "stopwords", "vader_lexicon")


def ensure_nltk():
    for resource in NLTK_RESOURCES:
        nltk.download(resource, quiet=True)


# all model configs: (name, n, smoothing)
MODELS = [
    ("bigram",         2, 0.0),
    ("bigram_smooth",  2, 1.0),
    ("trigram",        3, 0.0),
    ("trigram_smooth", 3, 1.0),
    ("4gram",          4, 0.0),
    ("4gram_smooth",   4, 1.0),
]

DATA_DIR = os.path.join("in", "gutenberg")
MODEL_DIR = "models"


def main():
    ensure_nltk()
    os.makedirs(MODEL_DIR, exist_ok=True)

    for name, n, smoothing in MODELS:
        print("\n" + "=" * 50)
        print(f"Training: {name}  (n={n}, smoothing={smoothing})")
        print("=" * 50)

        model = NgramModel(n=n, smoothing=smoothing)
        model.train_from_directory(DATA_DIR)
        model.save(os.path.join(MODEL_DIR, f"{name}.json"))

    print("\n" + "=" * 50)
    print("All models trained!")
    print("=" * 50)


if __name__ == "__main__":
    main()
"""
Train an n-gram language model on Gutenberg .txt files.
"""

import argparse
import os
import sys
import nltk

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ngrammodel import NgramModel

NLTK_RESOURCES = ("punkt_tab", "stopwords", "vader_lexicon")

def ensure_nltk():
    for resource in NLTK_RESOURCES:
        nltk.download(resource, quiet=True)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train an n-gram language model on .txt files."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join("in", "gutenberg"),
        help="Directory containing .txt training files "
             "(default: in/gutenberg).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=3,
        help="N-gram size: 2 = bigram, 3 = trigram, etc. (default: 3).",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.0,
        help="Laplace smoothing parameter (default: 0.0 = none).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for saved model. "
             "Defaults to models/<n>gram.json.",
    )
    return parser.parse_args()


def main():
    """Train and save the n-gram model."""
    args = parse_args()
    ensure_nltk()

    # Default output path
    if args.output is None:
        args.output = os.path.join("models", f"{args.n}gram.json")

    print("=" * 50)
    print("N-gram Language Model Training")
    print("=" * 50)
    print(f"  Data directory: {args.data_dir}")
    print(f"  N-gram size: {args.n}")
    print(f"  Smoothing: {args.smoothing}")
    print(f"  Output: {args.output}")
    print("-" * 50)

    # Train
    model = NgramModel(n=args.n, smoothing=args.smoothing)
    model.train_from_directory(args.data_dir)

    # Save
    model.save(args.output)
    print("\nDone:) Use generate.py to produce text from this model.")


if __name__ == "__main__":
    main()

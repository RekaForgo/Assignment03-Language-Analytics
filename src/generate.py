"""
generate.py — Load a trained n-gram model and generate text.

Run from the project root:
    python src/generate.py
    python src/generate.py --seed_word "the king" --length 80
    python src/generate.py --seed_word "once upon" --top_k 5 --temperature 0.7
    python src/generate.py --model models/bigram.json --seed_word "war"
    python src/generate.py --seed_word "in the" --num_samples 3
"""

import argparse
import os
import random
import sys
 
# Ensure we can import from the same directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ngrammodel import NgramModel
 
 
def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate text from a trained n-gram language model."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.path.join("models", "3gram.json"),
        help="Path to a saved model JSON (default: models/3gram.json).",
    )
    parser.add_argument(
        "--seed_word",
        type=str,
        default="the map",
        help="Seed word(s) to start generation (default: 'the map').",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=50,
        help="Number of tokens to generate (default: 50).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=0,
        help="Top-k sampling: keep only the k most likely next words. "
             "0 = disabled (default: 0).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature. <1 = conservative, >1 = creative "
             "(default: 1.0).",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of independent samples to generate (default: 1).",
    )
    return parser.parse_args()
 
 
def main():
    """Load model and generate text."""
    random.seed(42)
    args = parse_args()
 
    # Check model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found.")
        print("Run train.py first to create a model.")
        return
 
    # Load
    model = NgramModel.load(args.model)
 
 
    # Generate
    for i in range(args.num_samples):
        if args.num_samples > 1:
            print(f"\n--- Sample {i + 1} ---")
        text = model.generate(
            seed=args.seed_word,
            length=args.length,
            top_k=args.top_k,
            temperature=args.temperature,
        )
        print(f"\n{text}\n")
 
 
if __name__ == "__main__":
    main()
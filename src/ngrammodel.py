"""
NgramModel class for training and generating text with n-gram language models.

Supports:
    - Configurable n (bigram, trigram, etc.)
    - Top-k sampling
    - Temperature scaling
    - Laplace smoothing
    - Stupid backoff for generation
    - Model saving / loading via JSON
"""

import os
import re
import json
import math
import random
from glob import glob
from collections import Counter, defaultdict

from nltk import word_tokenize
from nltk import ngrams as nltk_ngrams
from tqdm import tqdm


def clean_text(text):
    """
    Lowercase and remove everything except word characters,
    whitespace and periods.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s.]", "", text)
    return text


class NgramModel:
    """A generative n-gram language model."""

    def __init__(self, n=3, smoothing=0.0):
        """
        Args:
            n (int): Size of the n-gram (2 = bigram, 3 = trigram, etc.)
            smoothing (float): Laplace smoothing parameter (0 = none)
        """
        self.n = n
        self.smoothing = smoothing

        # Raw counts: {history_tuple: Counter(continuation -> count)}
        self.ngram_counts = defaultdict(Counter)
        # Normalised probabilities: {history_tuple: {word: prob}}
        self.ngram_model = dict()
        self.vocabulary = set()
        self.total_tokens = 0

    def _process_text(self, text):
        """Clean, tokenise, and count n-grams for a single text."""
        cleaned = clean_text(text)
        tokens = word_tokenize(cleaned)
        self.total_tokens += len(tokens)
        self.vocabulary.update(tokens)

        for order in range(1, self.n + 1):
            for gram in nltk_ngrams(tokens, order):
                history = gram[:-1]
                continuation = gram[-1]
                self.ngram_counts[history][continuation] += 1

    def train_from_directory(self, directory):
        """Train on every .txt file in directory."""
        files = sorted(glob(os.path.join(directory, "*.txt")))
        if not files:
            raise FileNotFoundError(
                f"No .txt files found in '{directory}'."
            )
        for filepath in tqdm(files, desc="Training on files"):
            with open(filepath, "r", encoding="utf-8") as f:
                self._process_text(f.read())

        self._normalise()
        self._print_stats()

    def train_from_texts(self, texts):
        """Train on a list of text strings."""
        for text in tqdm(texts, desc="Training on texts"):
            self._process_text(text)

        self._normalise()
        self._print_stats()

    def _print_stats(self):
        print(f"\nTotal tokens: {self.total_tokens:,}")
        print(f"Distinct n-grams: "
              f"{sum(len(c) for c in self.ngram_counts.values()):,}")
        print(f"Distinct contexts: {len(self.ngram_counts):,}")
        print(f"Vocabulary size: {len(self.vocabulary):,}")

    def _normalise(self):
        """
        Convert raw counts to probability distributions.
        Applies Laplace smoothing when self.smoothing > 0.
        """
        vocab_size = len(self.vocabulary)

        for history, counter in self.ngram_counts.items():
            total = sum(counter.values())
            self.ngram_model[history] = {}

            if self.smoothing > 0:
                denom = total + self.smoothing * vocab_size
                for word, count in counter.items():
                    self.ngram_model[history][word] = (
                        (count + self.smoothing) / denom
                    )
            else:
                for word, count in counter.items():
                    self.ngram_model[history][word] = count / total

    def _stupid_backoff(self, context, backoff_weight=0.4):
        """
        Stupid backoff: if the full context is not found, shorten it
        by one word at a time, applying a penalty of 0.4 each time.

        Returns:
            dict: {word: score} or empty dict if nothing found.
        """
        penalty = 1.0
        for i in range(len(context) + 1):
            shorter = context[i:]
            prob_dict = self.ngram_model.get(shorter)
            if prob_dict:
                return {w: p * penalty for w, p in prob_dict.items()}
            penalty *= backoff_weight
        return {}

    def generate(self, seed, length=50, top_k=0, temperature=1.0):
        """
        Generate a sequence of tokens starting from *seed*.

        Args:
            seed (str): One or more seed words (space-separated)
            length (int): Tokens to generate after the seed
            top_k (int): If > 0, sample from the k most probable tokens
            temperature (float): < 1 = conservative, > 1 = creative

        Returns:
            str: The generated text including the seed.
        """
        tokens = word_tokenize(clean_text(seed))

        if len(tokens) < self.n - 1:
            print(f" NOTE: Seed '{seed}' shorter than required context "
                  f"({self.n - 1}). Generation might use shorter contexts.")

        for _ in range(length):
            context = tuple(tokens[-(self.n - 1):])
            prob_dict = self._stupid_backoff(context)

            if not prob_dict:
                break

            # temperature scaling
            if temperature != 1.0:
                items = list(prob_dict.items())
                log_probs = [math.log(p) / temperature for _, p in items]
                max_lp = max(log_probs)
                exp_probs = [math.exp(lp - max_lp) for lp in log_probs]
                total = sum(exp_probs)
                prob_dict = {w: ep / total
                             for (w, _), ep in zip(items, exp_probs)}

            # top-k filtering
            if top_k > 0:
                sorted_items = sorted(prob_dict.items(),
                                      key=lambda x: x[1],
                                      reverse=True)[:top_k]
                total = sum(p for _, p in sorted_items)
                prob_dict = {w: p / total for w, p in sorted_items}

            # weighted random sampling
            words = list(prob_dict.keys())
            weights = list(prob_dict.values())
            next_word = random.choices(words, weights=weights, k=1)[0]
            tokens.append(next_word)

        return self._detokenize(tokens)

    @staticmethod
    def _detokenize(tokens):
        """Join tokens back into readable text."""
        text = ""
        for tok in tokens:
            if tok == ".":
                text += tok
            else:
                text += " " + tok
        return text.strip()

    def save(self, filepath):
        """Save trained model to JSON."""
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

        data = {
            "n": self.n,
            "smoothing": self.smoothing,
            "total_tokens": self.total_tokens,
            "vocabulary": sorted(self.vocabulary),
            "ngram_counts": {
                " ".join(ctx): dict(counts)
                for ctx, counts in self.ngram_counts.items()
            },
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"Model saved: {filepath}")

    @classmethod
    def load(cls, filepath):
        """Load a previously saved model from JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = cls(n=data["n"], smoothing=data["smoothing"])
        model.total_tokens = data["total_tokens"]
        model.vocabulary = set(data["vocabulary"])

        for ctx_str, counts in data["ngram_counts"].items():
            ctx = tuple(ctx_str.split(" "))
            model.ngram_counts[ctx] = Counter(counts)

        model._normalise()

        print(f"Model loaded from {filepath}  "
              f"(n={model.n}, vocab={len(model.vocabulary):,})")
        return model
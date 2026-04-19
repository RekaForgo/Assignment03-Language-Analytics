"""
Run a matrix of generation settings across all models.

Generates text from the same seed across every combination of
model, top_k, and temperature, then saves results as a CSV table.

Run from the project root:
    python src/compare.py
"""

import os
import sys
import csv
import random
 
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ngrammodel import NgramModel
 
# fixed generation settings
SEED = "the witch looked"
LENGTH = 50
 
# model files to compare
MODEL_NAMES = [
    "bigram",
    "bigram_smooth",
    "trigram",
    "trigram_smooth",
    "4gram",
    "4gram_smooth",
]
 
# parameter grid
TOP_K_VALUES = [0, 5, 10]
TEMPERATURE_VALUES = [0.5, 1.0, 1.5]
 
MODEL_DIR = "models"
OUTPUT_DIR = "out"
 
 
def main():
    random.seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
 
    #load all models once
    models = {}
    for name in MODEL_NAMES:
        path = os.path.join(MODEL_DIR, f"{name}.json")
        if not os.path.exists(path):
            print(f"WARNING: {path} not found, skipping. Run train_all.py first.")
            continue
        models[name] = NgramModel.load(path)
 
    #run all combinations
    results = []
    total = len(models) * len(TOP_K_VALUES) * len(TEMPERATURE_VALUES)
    count = 0
 
    for model_name, model in models.items():
        for top_k in TOP_K_VALUES:
            for temp in TEMPERATURE_VALUES:
                count += 1
                print(f"[{count}/{total}] {model_name} | top_k={top_k} | temp={temp}")
 
                text = model.generate(
                    seed=SEED,
                    length=LENGTH,
                    top_k=top_k,
                    temperature=temp,
                )
 
                results.append({
                    "model": model_name,
                    "top_k": top_k,
                    "temperature": temp,
                    "generated_text": text,
                })
 
    #save to csv
    output_path = os.path.join(OUTPUT_DIR, "comparison.csv")
    fieldnames = ["model", "top_k", "temperature", "generated_text"]
 
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
 
    print(f"\nDone! {len(results)} samples saved to {output_path}")
 
 
if __name__ == "__main__":
    main()
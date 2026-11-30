"""
pinoybot.py

PinoyBot: Filipino Code-Switched Language Identifier

This module provides the main tagging function for the PinoyBot project, which identifies the language of each word in a code-switched Filipino-English text. The function is designed to be called with a list of tokens and returns a list of tags ("ENG", "FIL", or "OTH").

Model training and feature extraction should be implemented in a separate script. The trained model should be saved and loaded here for prediction.
"""

import os
import pickle
import csv
from collections import Counter
from pathlib import Path
from typing import List

from sklearn.pipeline import Pipeline

from train.features import get_features

def parse_csv(csv_path: str | Path = Path(__file__).with_name("final_dataset.csv")) -> List[List[str]]:
    """Return [word, majority label] pairs, skipping rows without a majority."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"word", "Group 1", "Group 2", "Group 3"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")

        for line, row in enumerate(reader, start=2):
            word = row["word"]
            votes = [row["Group 1"], row["Group 2"], row["Group 3"]]
            if not word or any(vote not in {"ENG", "FIL", "OTH", ""} for vote in votes):
                raise ValueError(f"Invalid word or label on CSV line {line}")

            counts = Counter(vote for vote in votes if vote)
            if counts:
                label, count = counts.most_common(1)[0]
                if count >= 2:
                    rows.append([word, label])
    return rows

# Main tagging function
def tag_language(tokens: List[str]) -> List[str]:
    """
    Tags each token in the input list with its predicted language.
    Args:
        tokens: List of word tokens (strings).
    Returns:
        tags: List of predicted tags ("ENG", "FIL", or "OTH"), one per token.
    """
    if not tokens:
        return []

    # 1. Load your trained model from disk (e.g., using pickle or joblib)
    #    Example: with open('trained_model.pkl', 'rb') as f: model = pickle.load(f)
    #    (Replace with your actual model loading code)

    model_path = Path(__file__).resolve().with_name("ngram_model.pkl")
    # For the n-gram decision tree, use "decision_tree_ngram_model.pkl" instead.
    with model_path.open("rb") as file:
        model = pickle.load(file)

    # 2. Extract features from the input tokens to create the feature matrix
    features = tokens if isinstance(model, Pipeline) else [get_features(tokens, i) for i in range(len(tokens))]

    # 3. Use the model to predict the tags for each token
    predicted = model.predict(features)

    # 4. Convert the predictions to a list of strings ("ENG", "FIL", or "OTH")
    tags = [str(tag) for tag in predicted]

    # 5. Return the list of tags
    return tags

if __name__ == "__main__":
    # Example usage
    example_tokens = ["Love", "kita", "."]
    print("Tokens:", example_tokens)
    tags = tag_language(example_tokens)
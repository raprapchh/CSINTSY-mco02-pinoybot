

import pickle
from collections import Counter
from pathlib import Path
from typing import List

from sklearn.pipeline import Pipeline

from train.features import get_features

# Main tagging function
def tag_language(tokens: List[str]) -> List[str]:

    # 1. Load your trained model from disk (e.g., using pickle or joblib)
    #    Example: with open('trained_model.pkl', 'rb') as f: model = pickle.load(f)
    #    (Replace with your actual model loading code)

    if not tokens:
        return []

    model_path = Path(__file__).resolve().with_name("pinoybot_model.pkl")
    with model_path.open("rb") as file:
        model = pickle.load(file)

    # For scikit-learn Pipeline objects (which include our custom transformers),
    # pass the tokens list directly—the pipeline handles feature extraction
    predicted = model.predict(tokens)

    # 4. Convert the predictions to a list of strings ("ENG", "FIL", or "OTH")
    tags = [str(tag) for tag in predicted]

    # 5. Return the list of tags
    return tags

if __name__ == "__main__":
    # Example usage
    example_tokens = ["Love", "kita", "."]
    print("Tokens:", example_tokens)
    tags = tag_language(example_tokens)
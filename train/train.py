
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from train.features import make_hybrid_model

SEED = 42

data = pd.read_csv("train/labeled_dataset.csv")


sentence_ids = data["sentence_id"].unique()
train_ids, rest_ids = train_test_split(sentence_ids, test_size=0.3, random_state=SEED)
val_ids, test_ids = train_test_split(rest_ids, test_size=0.5, random_state=SEED)


def build_dataset(ids):
    X = []
    y = []
    for sentence_id, sentence in data[data["sentence_id"].isin(ids)].groupby("sentence_id", sort=False):
        sentence = sentence.sort_values("word_id")
        tokens = sentence["word"].tolist()
        for i in range(len(tokens)):
            X.append(tokens[i])
            y.append(sentence.iloc[i]["label"])
    return X, y


X_train, y_train = build_dataset(train_ids)
X_val, y_val = build_dataset(val_ids)
X_test, y_test = build_dataset(test_ids)

print(f"Dataset split: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test sentences")
print(f"               {len(X_train)} train, {len(X_val)} val, {len(X_test)} test words\n")


model = make_hybrid_model()
model.fit(X_train, y_train)

# Validation
print("--- Validation ---")
y_pred = model.predict(X_val)
print(f"Accuracy: {accuracy_score(y_val, y_pred):.4f}\n")
print(classification_report(y_val, y_pred))

# Test
print("--- Test ---")
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred))

# Save model
model_path = "pinoybot_model.pkl"
with open(model_path, "wb") as f:
    pickle.dump(model, f)
print(f"Model saved to {model_path}")

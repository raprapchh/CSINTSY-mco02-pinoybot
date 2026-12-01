"""Feature extraction for PinoyBot language identifier.

This module provides linguistic feature extraction and ML pipeline definitions for
classifying words in code-switched Filipino-English text.

Models available:
  - make_ngram_model(): Character n-gram features only
  - make_feature_model(): Hand-crafted linguistic features only
  - make_hybrid_model(): Both combined via FeatureUnion (recommended)
"""

from typing import List, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.tree import DecisionTreeClassifier

VOWELS = set("aeiou")

FIL_PREFIXES = ("nag", "mag", "pag", "nak", "nam", "kan", "hin", "pin", "naka", "maka", "pina", "ipa")
FIL_BIGRAMS = ("ng", "na", "sa", "ka", "ma", "pa", "ga", "ya", "ag", "ay")
ENG_BIGRAMS = ("th", "er", "re", "ed", "ou", "ve", "nt", "he", "or", "en")
SUFFIXES = ("ng", "an", "in", "ed", "ty", "er", "al", "ly", "tion")


class LinguisticFeaturesTransformer(BaseEstimator, TransformerMixin):


    def fit(self, X, y=None):
        return self

    def transform(self, X):

        return np.array([get_features([word], 0) for word in X])


def make_ngram_model() :

    return make_pipeline(
        CountVectorizer(analyzer="char", ngram_range=(2, 3)),
        DecisionTreeClassifier(random_state=42),
    )


def make_feature_model():

    return make_pipeline(
        LinguisticFeaturesTransformer(),
        DecisionTreeClassifier(random_state=42),
    )


def make_hybrid_model():

    feature_union = FeatureUnion([
        ("linguistic", LinguisticFeaturesTransformer()),
        ("ngrams", CountVectorizer(analyzer="char", ngram_range=(2, 3))),
    ])

    return make_pipeline(
        feature_union,
        DecisionTreeClassifier(random_state=42),
    )


def bigram_counts(word):

    low = word.lower()
    bigrams = [low[k : k + 2] for k in range(len(word) - 1)]
    return (
        sum(b in FIL_BIGRAMS for b in bigrams),
        sum(b in ENG_BIGRAMS for b in bigrams),
    )


def get_features(tokens: List[str], i: int):

    word = tokens[i]
    low = word.lower()
    length = len(word)
    fil_count, eng_count = bigram_counts(word)

    return [
        length,
        int(word[:1].isupper()),
        int(word.isalpha()),
        sum(c in VOWELS for c in low) / max(length, 1),
        int(word[:1].isupper() and i > 0),
        int(length == 1),
        int(low[-1:] in VOWELS),
        int(low.startswith(FIL_PREFIXES)),
        int("-" in word),
        fil_count,
        eng_count,
        *[int(low.endswith(s)) for s in SUFFIXES],
    ]

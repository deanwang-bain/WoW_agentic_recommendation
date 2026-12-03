"""Intent and sentiment fallback classifier: TF-IDF + logistic regression, trained on the
hand-labelled utterance sample. The Claude path in genai/understand.py can replace it."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion


class IntentClassifier:
    def __init__(self, seed: int = 7) -> None:
        self.vec = FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                  max_features=40_000)),
        ])
        self.intent = LogisticRegression(C=4.0, max_iter=2000, random_state=seed)
        self.sentiment = LogisticRegression(C=4.0, max_iter=2000, random_state=seed)

    def fit(self, texts: list[str], intents: np.ndarray, sentiments: np.ndarray) -> IntentClassifier:
        X = self.vec.fit_transform(texts)
        self.intent.fit(X, intents)
        self.sentiment.fit(X, sentiments)
        return self

    def predict(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (intent, sentiment, P(negative))."""
        X = self.vec.transform(texts)
        p = self.sentiment.predict_proba(X)
        neg = p[:, list(self.sentiment.classes_).index("negative")]
        return self.intent.predict(X), self.sentiment.classes_[p.argmax(axis=1)], neg

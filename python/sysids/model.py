"""The trained model object. It lives in its own module so joblib files load
the same way whether training ran as a script or was imported."""
from __future__ import annotations

import numpy as np


class Trained:
    def __init__(self, vocab, feats, clf, size, stride):
        self.vocab, self.feats, self.clf = vocab, feats, clf
        self.size, self.stride = size, stride

    def score_docs(self, docs):
        if not docs:
            return np.zeros(0)
        return self.clf.decision_function(self.feats.transform(docs))

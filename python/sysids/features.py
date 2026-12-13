"""Windowing and n-gram TF-IDF features.

This is a small hand-written TF-IDF (not sklearn's) so the Rust daemon can
reproduce it exactly from the exported model:

    v_i   = (1 + ln count_i) * idf_i        for every known n-gram in the window
    score = intercept + sum_i coef_i * v_i / ||v||_2

Unknown n-grams are ignored. A window with no known n-gram scores `intercept`.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy import sparse

from .families import UNKNOWN


def windows(seq: list, size: int, stride: int) -> list[list]:
    """Windows exactly as the daemon scores them.

    A sequence of at least `size` calls gives windows ending at size, size+stride, ...
    A shorter sequence gives one window holding all of it (scored when the thread exits).
    """
    if len(seq) < size:
        return [seq]
    return [seq[end - size:end] for end in range(size, len(seq) + 1, stride)]


class Vocab:
    """Family name -> token id. Id 0 is reserved for unknown families."""

    def __init__(self, families: list[str]):
        self.tokens = [UNKNOWN] + sorted(f for f in set(families) if f != UNKNOWN)
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def encode(self, seq: list[str]) -> list[int]:
        return [self.index.get(t, 0) for t in seq]


def ngrams(seq: list[int], n_max: int):
    for n in range(1, n_max + 1):
        for i in range(len(seq) - n + 1):
            yield tuple(seq[i:i + n])


class NgramTfidf:
    def __init__(self, n_max: int = 3, min_df: int = 2):
        self.n_max = n_max
        self.min_df = min_df
        self.features: list[tuple[int, ...]] = []
        self.index: dict[tuple[int, ...], int] = {}
        self.idf = np.zeros(0)

    def fit(self, docs: list[list[int]]) -> "NgramTfidf":
        df: Counter = Counter()
        for d in docs:
            df.update(set(ngrams(d, self.n_max)))
        self.features = sorted(g for g, c in df.items() if c >= self.min_df)
        self.index = {g: i for i, g in enumerate(self.features)}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[g])) + 1.0 for g in self.features])
        return self

    def transform(self, docs: list[list[int]]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, d in enumerate(docs):
            counts = Counter(g for g in ngrams(d, self.n_max) if g in self.index)
            if not counts:
                continue
            idx = np.fromiter((self.index[g] for g in counts), dtype=np.int64)
            v = (1.0 + np.log(np.fromiter(counts.values(), dtype=np.float64))) * self.idf[idx]
            v /= np.linalg.norm(v)
            rows.extend([r] * len(idx))
            cols.extend(idx.tolist())
            vals.extend(v.tolist())
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.features)))

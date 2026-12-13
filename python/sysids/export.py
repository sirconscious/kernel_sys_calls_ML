"""Write the model as JSON for the Rust daemon, and save/convert joblib files.

Convert a model trained elsewhere (for example on Google Colab) with:

    python -m sysids.export model.joblib --out ../models/model.json

Only load joblib files you made yourself: joblib uses pickle, which can run code.

The file holds everything the daemon needs, so it carries no syscall tables or ML code:
- `x86_64_to_token`: token id for every x86_64 syscall number (0 = unknown)
- `features`: n-grams of token ids, each with its idf and weight
- `intercept`, alert `threshold`, `alert_k`, `alert_m`, `window`, `stride`
- `test_vectors`: windows with the score the daemon must reproduce (`sysids selfcheck`)
"""
from __future__ import annotations

import argparse
import json
import sys
import math
from collections import Counter
from pathlib import Path

from .families import family
from .features import ngrams, windows
from .tables import number_to_name

FORMAT_VERSION = 1
JOBLIB_FORMAT = "sysids-joblib-1"


def reference_score(window: list[int], features, idf, coef, intercept, n_max) -> float:
    """The scoring formula written out plainly, as the daemon implements it."""
    counts = Counter(g for g in ngrams(window, n_max) if g in features)
    vals = {features[g]: (1.0 + math.log(c)) * idf[features[g]] for g, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vals.values()))
    if norm == 0.0:
        return intercept
    return intercept + sum(coef[i] * v for i, v in vals.items()) / norm


def export_model(path, model, rule, sample_traces: list[list[int]]) -> None:
    vocab, feats, clf = model.vocab, model.feats, model.clf
    coef = clf.coef_[0].tolist()
    intercept = float(clf.intercept_[0])
    idf = feats.idf.tolist()

    x64 = number_to_name("x86_64")
    to_token = [0] * (max(x64) + 1)
    for nr, name in x64.items():
        to_token[nr] = vocab.index.get(family(name), 0)

    vectors = []
    for seq in sample_traces:
        for w in windows(seq, model.size, model.stride)[:3]:
            expected = reference_score(w, feats.index, idf, coef, intercept, feats.n_max)
            got = float(clf.decision_function(feats.transform([w]))[0])
            assert abs(expected - got) < 1e-6, (expected, got)
            vectors.append({"tokens": w, "score": expected})
    vectors.append({"tokens": [], "score": intercept})

    doc = {
        "format_version": FORMAT_VERSION,
        "model": "logreg_ngram_tfidf",
        "window": model.size,
        "stride": model.stride,
        "ngram_max": feats.n_max,
        "threshold": rule.threshold,
        "alert_k": rule.k,
        "alert_m": rule.m,
        "tokens": vocab.tokens,
        "x86_64_to_token": to_token,
        "intercept": intercept,
        "features": [{"ngram": list(g), "idf": idf[i], "weight": coef[i]}
                     for i, g in enumerate(feats.features)],
        "test_vectors": vectors,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, separators=(",", ":")))


def save_joblib(path, model, rule, test_windows: list[list[int]], report: dict | None = None) -> None:
    """Save everything `export_model` needs, so the JSON can be made later on another machine."""
    import joblib

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"format": JOBLIB_FORMAT, "model": model, "rule": rule,
                 "test_windows": test_windows, "report": report}, path, compress=3)


def load_joblib(path) -> dict:
    import joblib

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("format") != JOBLIB_FORMAT:
        raise ValueError(f"{path} is not a sysids joblib model ({JOBLIB_FORMAT})")
    return bundle


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Convert a joblib model to the daemon's model.json")
    ap.add_argument("joblib_file")
    ap.add_argument("--out", default="models/model.json")
    a = ap.parse_args(argv)
    b = load_joblib(a.joblib_file)
    export_model(a.out, b["model"], b["rule"], b["test_windows"])
    print(f"wrote {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

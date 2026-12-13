"""Train, evaluate and export the syscall intrusion detector.

    python -m sysids.train --adfa data/ADFA-LD.zip --out ../models/model.json

Splits are by attack run (each of the 60 attack folders is one run), never by file,
because traces from one run are near-duplicates.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .data import Trace, load_adfa, load_recorded
from .detector import AlertRule, stream_alerts
from .export import export_model, save_joblib
from .features import NgramTfidf, Vocab, windows
from .model import Trained


def split_traces(traces: list[Trace], test_runs: set[int], normal_test_frac: float,
                 calib_frac: float, seed: int):
    """Return (fit, calib, test). Attack runs in `test_runs` go to test; normal traces
    are split by group at random. Calib holds normal traces only (for the threshold)."""
    rng = random.Random(seed)
    fit, calib, test = [], [], []
    for t in traces:
        if t.label == 1:
            (test if t.run in test_runs else fit).append(t)
            continue
        r = rng.random()
        if r < normal_test_frac:
            test.append(t)
        elif r < normal_test_frac + calib_frac:
            calib.append(t)
        else:
            fit.append(t)
    return fit, calib, test


def _windowed(traces, vocab, size, stride):
    docs, labels, owner = [], [], []
    for ti, t in enumerate(traces):
        for w in windows(vocab.encode(t.tokens), size, stride):
            docs.append(w)
            labels.append(t.label)
            owner.append(ti)
    return docs, np.array(labels), np.array(owner)


def _make_clf(c: float) -> LogisticRegression:
    params = inspect.signature(LogisticRegression).parameters
    kw = dict(max_iter=3000, class_weight="balanced")
    if "alpha" in params:          # scikit-learn >= 1.10 renamed C to alpha = 1/C
        kw["alpha"] = 1.0 / c
    else:
        kw["C"] = c
    return LogisticRegression(**kw)


def train(fit: list[Trace], vocab: Vocab, size: int, stride: int, n_max: int,
          min_df: int, c: float) -> Trained:
    docs, y, _ = _windowed(fit, vocab, size, stride)
    feats = NgramTfidf(n_max=n_max, min_df=min_df).fit(docs)
    clf = _make_clf(c).fit(feats.transform(docs), y)
    return Trained(vocab, feats, clf, size, stride)


def trace_alerts(model: Trained, traces: list[Trace], rule: AlertRule) -> np.ndarray:
    docs, _, owner = _windowed(traces, model.vocab, model.size, model.stride)
    scores = model.score_docs(docs)
    per = defaultdict(list)
    for o, s in zip(owner, scores):
        per[o].append(float(s))
    return np.array([stream_alerts(per[i], rule, len(t.tokens) < model.size)
                     for i, t in enumerate(traces)])


def evaluate(model: Trained, test: list[Trace], rule: AlertRule) -> dict:
    docs, y, owner = _windowed(test, model.vocab, model.size, model.stride)
    s = model.score_docs(docs)
    flagged = s > rule.threshold
    alerts = trace_alerts(model, test, rule)
    labels = np.array([t.label for t in test])
    by_type = defaultdict(list)
    for t, a in zip(test, alerts):
        if t.label:
            by_type[t.attack_type].append(bool(a))
    return {
        "test_traces": {"normal": int((labels == 0).sum()), "attack": int(labels.sum())},
        "window_roc_auc": round(float(roc_auc_score(y, s)), 4),
        "window_detection_rate": round(float(flagged[y == 1].mean()), 4),
        "window_false_alarm_rate": round(float(flagged[y == 0].mean()), 4),
        "trace_detection_rate": round(float(alerts[labels == 1].mean()), 4),
        "trace_false_alarm_rate": round(float(alerts[labels == 0].mean()), 4),
        "trace_detection_by_attack_type": {k: round(float(np.mean(v)), 3)
                                           for k, v in sorted(by_type.items())},
    }


def calibrate(model: Trained, calib: list[Trace], target_fpr: float) -> float:
    docs, _, _ = _windowed(calib, model.vocab, model.size, model.stride)
    return float(np.quantile(model.score_docs(docs), 1.0 - target_fpr))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adfa", required=True, help="ADFA-LD.zip or the extracted ADFA-LD folder")
    ap.add_argument("--fedora-normal", action="append", default=[],
                    help="folder of normal traces recorded with `sysids record` (repeatable)")
    ap.add_argument("--out", default="models/model.json")
    ap.add_argument("--report", help="write the evaluation report as JSON here")
    ap.add_argument("--joblib", help="also save the trained model with joblib here "
                    "(convert later with `python -m sysids.export MODEL.joblib --out model.json`)")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--C", type=float, default=10.0, help="inverse regularisation strength")
    ap.add_argument("--target-fpr", type=float, default=0.01,
                    help="per-window false-alarm rate used to set the threshold on held-out normal data")
    ap.add_argument("--alert-k", type=int, default=2)
    ap.add_argument("--alert-m", type=int, default=4)
    ap.add_argument("--test-runs", default="8,9,10", help="attack runs (1-10) held out for testing")
    ap.add_argument("--leave-one-attack-out", action="store_true",
                    help="also retrain once per attack type without it and report detection of that type")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    t0 = time.time()
    traces = load_adfa(a.adfa)
    for d in a.fedora_normal:
        traces += load_recorded(d, label=0)
    vocab = Vocab([tok for t in traces for tok in t.tokens])
    fit, calib, test = split_traces(traces, {int(x) for x in a.test_runs.split(",")}, 0.25, 0.15, a.seed)
    print(f"loaded {len(traces)} traces, {len(vocab.tokens)} tokens; "
          f"fit={len(fit)} calib={len(calib)} test={len(test)}", file=sys.stderr)

    model = train(fit, vocab, a.window, a.stride, a.ngram, a.min_df, a.C)
    rule = AlertRule(calibrate(model, calib, a.target_fpr), a.alert_k, a.alert_m)
    config = {k: v for k, v in vars(a).items() if k not in ("out", "report")}
    config["adfa"] = Path(a.adfa).name
    config["fedora_normal"] = [Path(d).name for d in a.fedora_normal]
    report = {"config": config,
              "features": len(model.feats.features), "threshold": rule.threshold,
              "test": evaluate(model, test, rule)}

    if a.leave_one_attack_out:
        loao = {}
        for kind in sorted({t.attack_type for t in traces if t.label}):
            m2 = train([t for t in fit if t.attack_type != kind], vocab, a.window, a.stride,
                       a.ngram, a.min_df, a.C)
            r2 = AlertRule(calibrate(m2, calib, a.target_fpr), a.alert_k, a.alert_m)
            unseen = [t for t in traces if t.attack_type == kind]
            loao[kind] = round(float(trace_alerts(m2, unseen, r2).mean()), 3)
        report["unseen_attack_type_detection"] = loao

    test_windows = [model.vocab.encode(t.tokens) for t in test[:: max(1, len(test) // 12)]]
    export_model(a.out, model, rule, test_windows)
    report["seconds"] = round(time.time() - t0, 1)
    if a.joblib:
        save_joblib(a.joblib, model, rule, test_windows, report)
        print(f"saved {a.joblib}", file=sys.stderr)
    out = json.dumps(report, indent=2)
    print(out)
    if a.report:
        Path(a.report).write_text(out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

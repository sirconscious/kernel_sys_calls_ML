"""Turn held-out ADFA-LD traces into an event stream for `sysids replay`, and say
which threads the Python side expects to alert on. Used to check the Rust daemon
end to end without root or eBPF.

    python -m sysids.replay --adfa ADFA-LD.zip --model ../models/model.json \
        --events /tmp/events.txt --expected /tmp/expected.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys

from .data import load_adfa
from .detector import AlertRule, stream_alerts
from .export import reference_score
from .features import windows
from .train import split_traces


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adfa", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--test-runs", default="8,9,10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=64, help="threads interleaved at once")
    a = ap.parse_args(argv)

    m = json.load(open(a.model))
    tok_index = {t: i for i, t in enumerate(m["tokens"])}
    # One x86_64 number per token, so the daemon sees the same token sequence.
    rep: dict[int, int] = {}
    for nr, tok in enumerate(m["x86_64_to_token"]):
        rep.setdefault(tok, nr)
    feats = {tuple(f["ngram"]): i for i, f in enumerate(m["features"])}
    idf = [f["idf"] for f in m["features"]]
    coef = [f["weight"] for f in m["features"]]
    rule = AlertRule(m["threshold"], m["alert_k"], m["alert_m"])

    traces = load_adfa(a.adfa)
    _, _, test = split_traces(traces, {int(x) for x in a.test_runs.split(",")}, 0.25, 0.15, a.seed)

    streams, expected, unmapped = [], {}, 0
    for i, t in enumerate(test):
        tid = 10_000 + i
        toks = [tok_index.get(x, 0) for x in t.tokens]
        unmapped += sum(1 for x in toks if x not in rep)
        toks = [x if x in rep else 0 for x in toks]   # what the daemon will see
        scores = [reference_score(w, feats, idf, coef, m["intercept"], m["ngram_max"])
                  for w in windows(toks, m["window"], m["stride"])]
        expected[tid] = {"label": t.label, "attack_type": t.attack_type,
                         "alert": stream_alerts(scores, rule, len(toks) < m["window"])}
        comm = t.attack_type or "normal"
        streams.append([f"{tid} {tid} {comm} {rep[x]}" for x in toks] + [f"{tid} {tid} {comm} -1"])

    rng = random.Random(a.seed)
    rng.shuffle(streams)
    active, pos, out = [], 0, open(a.events, "w")
    while active or pos < len(streams):
        while len(active) < a.concurrency and pos < len(streams):
            active.append(iter(streams[pos])); pos += 1
        for it in list(active):
            for _ in range(rng.randint(1, 12)):
                line = next(it, None)
                if line is None:
                    active.remove(it)
                    break
                out.write(line + "\n")
    out.close()
    json.dump(expected, open(a.expected, "w"))
    n_alert = sum(v["alert"] for v in expected.values())
    print(f"{len(test)} threads, {n_alert} expected to alert, {unmapped} calls had no x86_64 equivalent",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

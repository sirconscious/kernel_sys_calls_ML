import math

import numpy as np

from sysids.detector import AlertRule, stream_alerts
from sysids.export import reference_score
from sysids.families import family, numbers_to_families
from sysids.features import NgramTfidf, Vocab, windows
from sysids.tables import number_to_name


def test_i386_table_matches_adfa_evidence():
    t = number_to_name("i386")
    assert t[3] == "read" and t[63] == "dup2" and t[102] == "socketcall"
    assert t[192] == "mmap2" and t[195] == "stat64" and t[340] == "prlimit64"


def test_x86_64_table():
    t = number_to_name("x86_64")
    assert t[0] == "read" and t[257] == "openat" and t[262] == "newfstatat"
    assert 512 not in t  # x32 entries are excluded


def test_families_bridge_both_architectures():
    assert numbers_to_families([195, 5, 102], "i386") == ["stat", "open", "socket_op"]
    assert numbers_to_families([262, 257, 42], "x86_64") == ["stat", "open", "socket_op"]
    assert family("getpid") == "getpid"
    assert numbers_to_families([99999], "x86_64") == ["<unk>"]


def test_windows():
    seq = list(range(10))
    assert windows(seq, 4, 3) == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    assert windows(seq[:3], 4, 3) == [[0, 1, 2]]


def test_vocab_reserves_unknown():
    v = Vocab(["b", "a", "a"])
    assert v.tokens == ["<unk>", "a", "b"]
    assert v.encode(["a", "zzz"]) == [1, 0]


def test_tfidf_matches_reference_formula():
    docs = [[1, 2, 3, 1, 2], [2, 3, 3, 1], [1, 1, 1, 2]]
    f = NgramTfidf(n_max=2, min_df=1).fit(docs)
    X = f.transform(docs).toarray()
    coef = np.linspace(-1, 1, len(f.features))
    for d, row in zip(docs, X):
        expected = reference_score(d, f.index, f.idf.tolist(), coef.tolist(), 0.5, 2)
        assert math.isclose(0.5 + row @ coef, expected, rel_tol=1e-12)
    assert reference_score([9, 9], f.index, f.idf.tolist(), coef.tolist(), 0.5, 2) == 0.5


def test_alert_rule():
    r = AlertRule(threshold=0.0, k=2, m=3)
    assert not stream_alerts([1, -1, -1, 1], r, partial=False)
    assert stream_alerts([1, -1, 1], r, partial=False)
    assert stream_alerts([1], r, partial=True)


def test_joblib_roundtrip_gives_same_model_json(tmp_path):
    import json

    from sysids.data import Trace
    from sysids.export import export_model, load_joblib, main as export_main, save_joblib
    from sysids.train import train

    normal = ["open", "read", "read", "close", "stat", "mmap"] * 20
    attack = ["socket_op", "dup", "dup", "exec", "setuid", "clone"] * 20
    traces = [Trace(normal[i:] + normal[:i], 0, "n", f"n{i}") for i in range(6)]
    traces += [Trace(attack[i:] + attack[:i], 1, "a", f"a{i}", "x", 1) for i in range(6)]
    vocab = Vocab([x for t in traces for x in t.tokens])
    model = train(traces, vocab, size=16, stride=8, n_max=2, min_df=1, c=1.0)
    rule = AlertRule(threshold=0.0)
    windows_ = [vocab.encode(traces[0].tokens), vocab.encode(traces[-1].tokens)]

    export_model(tmp_path / "direct.json", model, rule, windows_)
    save_joblib(tmp_path / "m.joblib", model, rule, windows_, {"note": "test"})
    assert load_joblib(tmp_path / "m.joblib")["report"] == {"note": "test"}
    export_main([str(tmp_path / "m.joblib"), "--out", str(tmp_path / "converted.json")])
    assert json.loads((tmp_path / "direct.json").read_text()) == json.loads((tmp_path / "converted.json").read_text())

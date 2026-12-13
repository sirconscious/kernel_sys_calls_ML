"""Load ADFA-LD (zip or extracted folder) and Fedora traces recorded by the daemon.

Every trace becomes a Trace with syscall *family* tokens, so ADFA-LD (i386 numbers)
and Fedora (x86_64 numbers) share one vocabulary.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .families import numbers_to_families

_SPLITS = {
    "Training_Data_Master": ("train_normal", 0),
    "Validation_Data_Master": ("validation_normal", 0),
    "Attack_Data_Master": ("attack", 1),
}
_RUN = re.compile(r"^(?P<type>.+)_(?P<run>\d+)$")


@dataclass
class Trace:
    tokens: list[str]
    label: int            # 0 normal, 1 attack
    source: str           # train_normal | validation_normal | attack | fedora_normal
    group: str            # traces sharing a group must stay on the same side of a split
    attack_type: str = ""
    run: int = 0


def _parse_numbers(text: str) -> list[int]:
    return [int(x) for x in text.split()]


def _adfa_entries(path: Path):
    """Yield (relative path parts, text) for every .txt trace in a zip or folder."""
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if name.endswith(".txt") and not name.startswith("__MACOSX"):
                    yield Path(name).parts, zf.read(name).decode("ascii", "replace")
    else:
        for f in sorted(path.rglob("*.txt")):
            yield f.relative_to(path).parts, f.read_text("ascii", "replace")


def load_adfa(path: str | Path) -> list[Trace]:
    traces: list[Trace] = []
    for parts, text in _adfa_entries(Path(path)):
        split = next((p for p in parts if p in _SPLITS), None)
        if split is None:
            continue
        source, label = _SPLITS[split]
        numbers = _parse_numbers(text)
        if not numbers:
            continue
        tokens = numbers_to_families(numbers, "i386")
        if label:
            run_dir = parts[parts.index(split) + 1]
            m = _RUN.match(run_dir)
            attack_type, run = (m["type"], int(m["run"])) if m else (run_dir, 0)
            traces.append(Trace(tokens, 1, source, f"attack:{run_dir}", attack_type, run))
        else:
            traces.append(Trace(tokens, 0, source, f"{source}:{parts[-1]}"))
    if not traces:
        raise ValueError(f"no ADFA-LD traces found in {path}")
    return traces


def load_recorded(path: str | Path, label: int = 0) -> list[Trace]:
    """Load traces written by `sysids record` (one file per thread, x86_64 numbers)."""
    traces = []
    for f in sorted(Path(path).rglob("*.txt")):
        numbers = _parse_numbers(f.read_text())
        if numbers:
            tokens = numbers_to_families(numbers, "x86_64")
            src = "fedora_normal" if label == 0 else "fedora_attack"
            traces.append(Trace(tokens, label, src, f"{src}:{f.name}"))
    return traces

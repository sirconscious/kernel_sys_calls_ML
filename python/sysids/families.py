"""Collapse syscall names into families shared by 2011 i386 and modern x86_64."""
from __future__ import annotations

import json
from functools import lru_cache

from . import SYSCALLS_DIR
from .tables import number_to_name

UNKNOWN = "<unk>"


@lru_cache(maxsize=None)
def name_to_family() -> dict[str, str]:
    raw = json.loads((SYSCALLS_DIR / "families.json").read_text())
    out: dict[str, str] = {}
    for family, names in raw.items():
        if family.startswith("_"):
            continue
        for name in names:
            out[name] = family
    return out


def family(name: str) -> str:
    return name_to_family().get(name, name)


def numbers_to_families(numbers: list[int], arch: str) -> list[str]:
    """Map raw syscall numbers to family names. Unknown numbers become '<unk>'."""
    table = number_to_name(arch)
    fam = name_to_family()
    out = []
    for nr in numbers:
        name = table.get(nr)
        out.append(fam.get(name, name) if name is not None else UNKNOWN)
    return out

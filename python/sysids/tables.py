"""Syscall number <-> name tables parsed from the kernel's syscall_*.tbl files."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from . import SYSCALLS_DIR

# Which ABI column values belong to each architecture.
_ARCH = {
    "i386": ("syscall_32.tbl", {"i386"}),
    "x86_64": ("syscall_64.tbl", {"common", "64"}),
}


def parse_tbl(path: Path, abis: set[str]) -> dict[int, str]:
    table: dict[int, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        nr, abi, name = int(parts[0]), parts[1], parts[2]
        if abi in abis:
            table[nr] = name
    return table


@lru_cache(maxsize=None)
def number_to_name(arch: str) -> dict[int, str]:
    """Return {syscall number: name} for 'i386' (ADFA-LD) or 'x86_64' (Fedora)."""
    fname, abis = _ARCH[arch]
    return parse_tbl(SYSCALLS_DIR / fname, abis)

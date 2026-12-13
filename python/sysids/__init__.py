"""Syscall-sequence intrusion detection: training side."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SYSCALLS_DIR = REPO_ROOT / "syscalls"

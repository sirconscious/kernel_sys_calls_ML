# Syscall tables

- `syscall_32.tbl`, `syscall_64.tbl`: copied unchanged from the Linux kernel
  (`arch/x86/entry/syscalls/`, torvalds/linux commit
  `09a36f3815fa2b8b490d085bd52abe1817fe9b25`). Syscall numbers are append-only,
  so the i386 table also matches the Ubuntu 11.04 (kernel 2.6.38) kernel that
  ADFA-LD was recorded on.
- `families.json`: groups syscall names that do the same job across the 2011
  i386 world of ADFA-LD and a modern x86_64 Fedora host (for example
  `stat64` and `newfstatat` both become `stat`). Names not listed map to
  themselves.

ADFA-LD uses **i386** numbers. Do not use the `ADFA-LD+Syscall+List.txt`
file shipped with the labelled mirror: it is the `asm-generic` table and gives
wrong names (it says 63 is `read`; on i386 63 is `dup2`).

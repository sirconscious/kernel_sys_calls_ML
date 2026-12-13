# kernel_sys_calls_ML

A real-time intrusion detector for a Fedora host. A model trained on the
[ADFA-LD](https://github.com/verazuo/a-labelled-version-of-the-ADFA-LD-dataset)
syscall dataset is exported to a small Rust daemon. The daemon watches every
syscall on the machine through eBPF and logs an alert when a thread's recent
syscalls look like an attack. It only logs; it never blocks or kills anything.

```
 kernel ──eBPF (raw_syscalls/sys_enter, sched_process_exit)──▶ ring buffer
   ──▶ x86_64 number → syscall family token          (table inside model.json)
   ──▶ per-thread window of 64 calls, scored every 16
   ──▶ n-gram TF-IDF + logistic regression            (weights inside model.json)
   ──▶ alert when 2 of the last 4 windows are over threshold ──▶ JSON lines log
```

## Layout

| Path | What |
| --- | --- |
| `syscalls/` | Kernel syscall tables (i386 for ADFA-LD, x86_64 for Fedora) and `families.json`, which merges names that do the same job (`stat64` and `newfstatat` both become `stat`) |
| `python/sysids/` | Training: load ADFA-LD and recorded Fedora traces, features, model, evaluation, export |
| `daemon/` | Rust daemon: eBPF capture (`src/bpf/capture.bpf.c`), windows and alert rule, `record` mode |
| `models/` | `model.json` (current model for the daemon) and `report.json` (its evaluation) |

### Why syscall families

ADFA-LD was recorded on 32-bit Ubuntu 11.04, so its numbers are **i386**
numbers (102 is `socketcall`, 195 is `stat64`). Fedora x86_64 uses a different
table, and modern glibc calls newer variants (`openat`, `newfstatat`). Both
sides are turned into names with the kernel's own tables, then into families,
so training and live data share one vocabulary. The
`ADFA-LD+Syscall+List.txt` in the mirror is the wrong (`asm-generic`) table;
it is not used.

## Setup on Fedora

```bash
sudo dnf install clang libbpf-devel elfutils-libelf-devel zlib-devel kernel-headers \
                 rust cargo python3-pip
# training side
python3 -m venv .venv && . .venv/bin/activate
pip install -e 'python[dev]'
# daemon
cargo build --release --manifest-path daemon/Cargo.toml
```

## Use

```bash
# 1. Check the daemon scores exactly like the trainer
daemon/target/release/sysids selfcheck --model models/model.json

# 2. Watch the whole host (root needed for eBPF); alerts go to the log as JSON lines
sudo daemon/target/release/sysids run --model models/model.json --log alerts.jsonl

# 3. Record your own normal activity (for example a few hours of normal use)
sudo daemon/target/release/sysids record --out traces/normal-$(date +%F) --seconds 7200

# 4. Retrain with ADFA-LD plus your Fedora traces as extra normal data
#    (or on Google Colab, see below)
./scripts/fetch_adfa.sh
cd python && python -m sysids.train --adfa ../data/ADFA-LD.zip \
    --fedora-normal ../traces/normal-2026-12-13 \
    --out ../models/model.json --report ../models/report.json --leave-one-attack-out
```

## Training on Google Colab

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Colab
(File → Open notebook → GitHub, or
[this link](https://colab.research.google.com/github/sirconscious/kernel_sys_calls_ML/blob/main/notebooks/train_colab.ipynb))
and run all cells. It installs the package, downloads ADFA-LD, optionally takes
a zip of your recorded Fedora traces, trains, and downloads three files:

- `model.joblib`: the trained model saved with joblib (`--joblib` option of `sysids.train`)
- `model.json`: the same model in the format the Rust daemon loads
- `report.json`: the evaluation

The daemon only reads `model.json`. To turn a joblib file into it on your own
machine (needs a scikit-learn version close to the one Colab used):

```bash
cd python && python -m sysids.export ../models/model.joblib --out ../models/model.json
cd .. && daemon/target/release/sysids selfcheck --model models/model.json
```

Only load joblib files you made yourself: joblib uses pickle, which can run
code. `*.joblib` files are git-ignored.

## Replay

`sysids replay --model ... --input events.txt` scores a saved event stream
(lines of `tid tgid comm nr`, `nr` -1 for thread exit) without root.
`python -m sysids.replay` builds such a stream from held-out ADFA-LD traces and
lists the threads Python expects to alert on, to check the daemon end to end.

Each alert looks like:

```json
{"ts":1797171656.45,"tid":10076,"tgid":10076,"comm":"sshd","score":3.93,
 "threshold":3.33,"flagged":2,"of":4,"window":["time","poll","read", "..."]}
```

## Current results (ADFA-LD only)

Held-out data: attack runs 8 to 10 of every type (241 traces) and 25% of normal
traces (1,261). The threshold is set so 1% of normal windows score above it.

| Measure | Value |
| --- | --- |
| Window ROC-AUC | 0.960 |
| Attack traces with an alert | 55.6% |
| Normal traces with an alert | 2.0% |
| Detection of an attack type left out of training | 31% to 51% |

These numbers are a first baseline. The false-alarm rate is too high for a
busy host until the model is retrained on your own normal traces (step 3 and 4
above), and detection needs a stronger model. Replay throughput is about 4.5
million syscalls per second on one core.

## Known limits

- 32-bit programs on x86_64 use i386 numbers; the daemon reads them as x86_64
  numbers. They are rare on Fedora.
- If the ring buffer fills, events are dropped and counted in the status line.
- Test attacks belong in a VM, not on your main machine.

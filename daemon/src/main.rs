//! sysids: real-time syscall intrusion detector.
//!
//!   sysids run --model model.json [--log alerts.jsonl]   watch the whole host (root)
//!   sysids record --out traces/ [--seconds N]           save normal traces for retraining (root)
//!   sysids replay --model model.json --input events.txt  score a recorded event stream (no root)
//!   sysids selfcheck --model model.json                  check scores match the Python trainer
mod capture;
mod detector;
mod model;
mod recorder;

use std::fs::OpenOptions;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use rustc_hash::FxHashMap;

use capture::{EV_EXIT, EV_SYSCALL};
use detector::{Alert, Detector};
use model::Model;
use recorder::Recorder;

#[derive(Parser)]
#[command(version, about = "Real-time syscall intrusion detector")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Capture every syscall on the host with eBPF and log alerts (needs root).
    Run {
        #[arg(long)]
        model: PathBuf,
        /// Append alerts as JSON lines here (default: stdout).
        #[arg(long)]
        log: Option<PathBuf>,
        /// Seconds between status lines on stderr (0 = never).
        #[arg(long, default_value_t = 10)]
        stats_every: u64,
        /// Stop after this many seconds (default: run until Ctrl-C).
        #[arg(long)]
        seconds: Option<u64>,
        /// Shortest thread (in syscalls) scored when it exits before filling a window.
        #[arg(long, default_value_t = 16)]
        min_partial: usize,
    },
    /// Record per-thread syscall traces of this host as training data (needs root).
    Record {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        seconds: Option<u64>,
        #[arg(long, default_value_t = 32)]
        min_len: usize,
        /// Long-running threads are split into files of this many calls.
        #[arg(long, default_value_t = 5000)]
        max_len: usize,
    },
    /// Score an event stream from a file: lines of `tid tgid comm nr` (nr -1 = thread exit).
    Replay {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        log: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        min_partial: usize,
    },
    /// Check that this build scores the model's test vectors exactly like the trainer.
    Selfcheck {
        #[arg(long)]
        model: PathBuf,
    },
}

fn alert_sink(log: Option<PathBuf>) -> Result<Box<dyn Write>> {
    Ok(match log {
        Some(p) => Box::new(BufWriter::new(
            OpenOptions::new().create(true).append(true).open(&p).with_context(|| format!("opening {}", p.display()))?,
        )),
        None => Box::new(io::stdout()),
    })
}

fn write_alert(out: &mut dyn Write, a: &Alert) {
    if let Ok(line) = serde_json::to_string(a) {
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

fn cmd_run(model: PathBuf, log: Option<PathBuf>, stats_every: u64, seconds: Option<u64>, min_partial: usize) -> Result<()> {
    let model = Model::load(&model)?;
    eprintln!(
        "model: window {} stride {} features {} threshold {:.3} alert {}/{}",
        model.window, model.stride, model.n_features(), model.threshold, model.alert_k, model.alert_m
    );
    let det = std::rc::Rc::new(std::cell::RefCell::new(Detector::new(model, min_partial)));
    let out = std::rc::Rc::new(std::cell::RefCell::new(alert_sink(log)?));
    let (d1, o1) = (det.clone(), out.clone());
    let mut secs = 0u64;
    let mut prev_events = 0u64;
    capture::run(
        seconds.map(Duration::from_secs),
        move |ev| {
            let mut d = d1.borrow_mut();
            let alert = match ev.kind {
                EV_SYSCALL => d.on_syscall(ev.tid, ev.tgid, &ev.comm, ev.nr),
                EV_EXIT => d.on_exit(ev.tid),
                _ => None,
            };
            if let Some(a) = alert {
                write_alert(&mut **o1.borrow_mut(), &a);
            }
        },
        |drops| {
            let mut d = det.borrow_mut();
            d.tick(300); // forget threads idle for 5 minutes
            secs += 1;
            if stats_every > 0 && secs % stats_every == 0 {
                let s = d.stats;
                eprintln!(
                    "events/s {:.0}  threads {}  windows {}  alerts {}  dropped {}",
                    (s.events - prev_events) as f64 / stats_every as f64,
                    d.tracked_threads(), s.windows, s.alerts, drops
                );
                prev_events = s.events;
            }
        },
    )?;
    let s = det.borrow().stats;
    eprintln!("stopped: {} events, {} windows, {} alerts", s.events, s.windows, s.alerts);
    Ok(())
}

fn cmd_record(out: PathBuf, seconds: Option<u64>, min_len: usize, max_len: usize) -> Result<()> {
    let rec = std::rc::Rc::new(std::cell::RefCell::new(Recorder::new(out.clone(), min_len, max_len)?));
    let r1 = rec.clone();
    let mut err: Option<anyhow::Error> = None;
    let mut secs = 0u64;
    capture::run(
        seconds.map(Duration::from_secs),
        move |ev| {
            let mut r = r1.borrow_mut();
            let res = match ev.kind {
                EV_SYSCALL => r.on_syscall(ev.tid, ev.tgid, &ev.comm, ev.nr),
                EV_EXIT => r.on_exit(ev.tid),
                _ => Ok(()),
            };
            if let (Err(e), None) = (res, &err) {
                eprintln!("write error: {e:#}");
                err = Some(e);
            }
        },
        |drops| {
            secs += 1;
            if secs % 10 == 0 {
                eprintln!("recording: {} files written, {} events dropped", rec.borrow().files, drops);
            }
        },
    )?;
    let mut r = rec.borrow_mut();
    r.finish()?;
    eprintln!("wrote {} trace files to {}", r.files, out.display());
    Ok(())
}

fn cmd_replay(model: PathBuf, input: PathBuf, log: Option<PathBuf>, min_partial: usize) -> Result<()> {
    let mut det = Detector::new(Model::load(&model)?, min_partial);
    let mut out = alert_sink(log)?;
    let file = std::fs::File::open(&input).with_context(|| format!("opening {}", input.display()))?;
    let mut comms: FxHashMap<String, [u8; 16]> = FxHashMap::default();
    let t0 = Instant::now();
    for (i, line) in io::BufReader::new(file).lines().enumerate() {
        let line = line?;
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() || f[0].starts_with('#') {
            continue;
        }
        if f.len() != 4 {
            bail!("line {}: expected `tid tgid comm nr`", i + 1);
        }
        let (tid, tgid, nr): (u32, u32, i32) = (f[0].parse()?, f[1].parse()?, f[3].parse()?);
        let comm = *comms.entry(f[2].to_string()).or_insert_with(|| {
            let mut c = [0u8; 16];
            let b = f[2].as_bytes();
            c[..b.len().min(15)].copy_from_slice(&b[..b.len().min(15)]);
            c
        });
        let alert = if nr < 0 { det.on_exit(tid) } else { det.on_syscall(tid, tgid, &comm, nr) };
        if let Some(a) = alert {
            write_alert(&mut *out, &a);
        }
    }
    for tid in det.thread_ids() {
        if let Some(a) = det.on_exit(tid) {
            write_alert(&mut *out, &a);
        }
    }
    let s = det.stats;
    let secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "replayed {} events in {:.2}s ({:.0} events/s): {} windows, {} alerts",
        s.events, secs, s.events as f64 / secs, s.windows, s.alerts
    );
    Ok(())
}

fn cmd_selfcheck(model: PathBuf) -> Result<()> {
    let m = Model::load(&model)?;
    if m.test_vectors.is_empty() {
        bail!("model has no test vectors");
    }
    let mut scratch = FxHashMap::default();
    let mut worst = 0.0f64;
    for (i, v) in m.test_vectors.iter().enumerate() {
        let got = m.score(&v.tokens, &mut scratch);
        let err = (got - v.score).abs() / v.score.abs().max(1.0);
        worst = worst.max(err);
        if err > 1e-9 {
            bail!("test vector {i}: expected {} got {got}", v.score);
        }
    }
    println!("ok: {} test vectors match (worst relative error {worst:.1e})", m.test_vectors.len());
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run { model, log, stats_every, seconds, min_partial } => cmd_run(model, log, stats_every, seconds, min_partial),
        Cmd::Record { out, seconds, min_len, max_len } => cmd_record(out, seconds, min_len, max_len),
        Cmd::Replay { model, input, log, min_partial } => cmd_replay(model, input, log, min_partial),
        Cmd::Selfcheck { model } => cmd_selfcheck(model),
    }
}

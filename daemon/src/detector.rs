//! Per-thread sliding windows and the alert rule (mirrors python/sysids/detector.py).
use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use rustc_hash::FxHashMap;
use serde::Serialize;

use crate::model::Model;

#[derive(Serialize)]
pub struct Alert {
    pub ts: f64,
    pub tid: u32,
    pub tgid: u32,
    pub comm: String,
    pub score: f64,
    pub threshold: f64,
    /// Windows over threshold among the last `of` (both 1 for a short-lived thread).
    pub flagged: u32,
    pub of: u32,
    /// Syscall families in the window that triggered the alert.
    pub window: Vec<String>,
}

struct Thread {
    tgid: u32,
    comm: [u8; 16],
    buf: VecDeque<u16>,
    since_score: usize,
    recent: u32,
    scored: bool,
    cooldown: u32,
    last_tick: u64,
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub events: u64,
    pub windows: u64,
    pub alerts: u64,
}

pub struct Detector {
    pub model: Model,
    pub min_partial: usize,
    pub stats: Stats,
    threads: FxHashMap<u32, Thread>,
    scratch: FxHashMap<u32, u32>,
    win: Vec<u16>,
    tick: u64,
}

pub fn comm_str(comm: &[u8; 16]) -> String {
    let end = comm.iter().position(|&b| b == 0).unwrap_or(comm.len());
    String::from_utf8_lossy(&comm[..end]).into_owned()
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl Detector {
    pub fn new(model: Model, min_partial: usize) -> Self {
        Detector {
            model,
            min_partial,
            stats: Stats::default(),
            threads: FxHashMap::default(),
            scratch: FxHashMap::default(),
            win: Vec::new(),
            tick: 0,
        }
    }

    pub fn tracked_threads(&self) -> usize {
        self.threads.len()
    }

    pub fn on_syscall(&mut self, tid: u32, tgid: u32, comm: &[u8; 16], nr: i32) -> Option<Alert> {
        self.stats.events += 1;
        let token = self.model.token(nr);
        let (w, stride, tick) = (self.model.window, self.model.stride, self.tick);
        let t = self.threads.entry(tid).or_insert_with(|| Thread {
            tgid,
            comm: *comm,
            buf: VecDeque::with_capacity(w + 1),
            since_score: 0,
            recent: 0,
            scored: false,
            cooldown: 0,
            last_tick: tick,
        });
        t.comm = *comm; // changes after exec
        t.last_tick = tick;
        t.buf.push_back(token);
        if t.buf.len() > w {
            t.buf.pop_front();
        }
        t.since_score += 1;
        if t.buf.len() < w || (t.scored && t.since_score < stride) {
            return None;
        }
        t.since_score = 0;
        t.scored = true;
        self.win.clear();
        self.win.extend(t.buf.iter().copied());
        let score = self.model.score(&self.win, &mut self.scratch);
        self.stats.windows += 1;

        let m = self.model.alert_m;
        let mask = if m >= 32 { u32::MAX } else { (1u32 << m) - 1 };
        t.recent = ((t.recent << 1) | (score > self.model.threshold) as u32) & mask;
        if t.cooldown > 0 {
            t.cooldown -= 1;
            return None;
        }
        let flagged = t.recent.count_ones();
        if flagged < self.model.alert_k {
            return None;
        }
        t.cooldown = m * 4; // at most one alert per 4*m windows per thread
        let (tgid, comm) = (t.tgid, t.comm);
        Some(self.alert(tid, tgid, &comm, score, flagged, m))
    }

    /// A thread exited. Short-lived threads that never filled a window are scored once here.
    pub fn on_exit(&mut self, tid: u32) -> Option<Alert> {
        let t = self.threads.remove(&tid)?;
        if t.scored || t.buf.len() < self.min_partial {
            return None;
        }
        self.win.clear();
        self.win.extend(t.buf.iter().copied());
        let score = self.model.score(&self.win, &mut self.scratch);
        self.stats.windows += 1;
        (score > self.model.threshold).then(|| self.alert(tid, t.tgid, &t.comm, score, 1, 1))
    }

    fn alert(&mut self, tid: u32, tgid: u32, comm: &[u8; 16], score: f64, flagged: u32, of: u32) -> Alert {
        self.stats.alerts += 1;
        Alert {
            ts: now(),
            tid,
            tgid,
            comm: comm_str(comm),
            score,
            threshold: self.model.threshold,
            flagged,
            of,
            window: self.model.token_names(&self.win).into_iter().map(String::from).collect(),
        }
    }

    /// Call periodically. Forgets threads not seen for `max_idle_ticks` ticks
    /// (their exit event can be lost if the ring buffer overflowed).
    pub fn tick(&mut self, max_idle_ticks: u64) {
        self.tick += 1;
        let cutoff = self.tick.saturating_sub(max_idle_ticks);
        if self.tick % 16 == 0 {
            self.threads.retain(|_, t| t.last_tick >= cutoff);
        }
    }

    /// Thread ids still tracked (used to flush at the end of a replay).
    pub fn thread_ids(&self) -> Vec<u32> {
        self.threads.keys().copied().collect()
    }
}

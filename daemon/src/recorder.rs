//! `record` mode: saves each thread's raw x86_64 syscall numbers to its own file,
//! so the training side can learn what normal looks like on this host.
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use anyhow::Result;
use rustc_hash::FxHashMap;

use crate::detector::comm_str;

struct Trace {
    tgid: u32,
    comm: [u8; 16],
    calls: Vec<i32>,
    chunk: u32,
}

pub struct Recorder {
    out: PathBuf,
    min_len: usize,
    max_len: usize,
    traces: FxHashMap<u32, Trace>,
    pub files: u64,
}

impl Recorder {
    pub fn new(out: PathBuf, min_len: usize, max_len: usize) -> Result<Self> {
        fs::create_dir_all(&out)?;
        Ok(Recorder { out, min_len, max_len, traces: FxHashMap::default(), files: 0 })
    }

    pub fn on_syscall(&mut self, tid: u32, tgid: u32, comm: &[u8; 16], nr: i32) -> Result<()> {
        let t = self.traces.entry(tid).or_insert_with(|| Trace { tgid, comm: *comm, calls: Vec::new(), chunk: 0 });
        t.comm = *comm;
        t.calls.push(nr);
        if t.calls.len() >= self.max_len {
            self.flush(tid)?;
        }
        Ok(())
    }

    pub fn on_exit(&mut self, tid: u32) -> Result<()> {
        self.flush(tid)?;
        self.traces.remove(&tid);
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        let tids: Vec<u32> = self.traces.keys().copied().collect();
        for tid in tids {
            self.on_exit(tid)?;
        }
        Ok(())
    }

    fn flush(&mut self, tid: u32) -> Result<()> {
        let Some(t) = self.traces.get_mut(&tid) else { return Ok(()) };
        if t.calls.len() >= self.min_len {
            let comm: String = comm_str(&t.comm)
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                .collect();
            let path = self.out.join(format!("{comm}_{}_{tid}_{}.txt", t.tgid, t.chunk));
            let mut f = std::io::BufWriter::new(fs::File::create(path)?);
            let line: Vec<String> = t.calls.iter().map(|n| n.to_string()).collect();
            writeln!(f, "{}", line.join(" "))?;
            self.files += 1;
        }
        t.calls.clear();
        t.chunk += 1;
        Ok(())
    }
}

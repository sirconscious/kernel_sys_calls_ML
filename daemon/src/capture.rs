//! eBPF capture: every syscall entry and thread exit on the host, through a ring buffer.
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use libbpf_rs::skel::{OpenSkel, Skel, SkelBuilder};
use libbpf_rs::{MapCore, MapFlags, RingBufferBuilder};

mod skel {
    include!(concat!(env!("OUT_DIR"), "/capture.skel.rs"));
}
use skel::CaptureSkelBuilder;

pub const EV_SYSCALL: u32 = 0;
pub const EV_EXIT: u32 = 1;

#[derive(Clone, Copy)]
pub struct Event {
    pub tid: u32,
    pub tgid: u32,
    pub nr: i32,
    pub kind: u32,
    pub comm: [u8; 16],
}

impl Event {
    /// Decodes `struct event` from capture.bpf.c (32 bytes, native endian).
    pub fn parse(d: &[u8]) -> Option<Event> {
        if d.len() < 32 {
            return None;
        }
        let u = |i: usize| u32::from_ne_bytes(d[i..i + 4].try_into().unwrap());
        let mut comm = [0u8; 16];
        comm.copy_from_slice(&d[16..32]);
        Some(Event { tid: u(0), tgid: u(4), nr: u(8) as i32, kind: u(12), comm })
    }
}

pub static RUNNING: AtomicBool = AtomicBool::new(true);

extern "C" fn on_signal(_: libc::c_int) {
    RUNNING.store(false, Ordering::SeqCst);
}

pub fn install_signal_handlers() {
    unsafe {
        libc::signal(libc::SIGINT, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
    }
}

/// Runs until SIGINT/SIGTERM or `duration` passes. `on_event` gets every event;
/// `every_second` runs about once per second with the ring-buffer drop count so far.
pub fn run(
    duration: Option<Duration>,
    mut on_event: impl FnMut(&Event),
    mut every_second: impl FnMut(u64),
) -> Result<()> {
    install_signal_handlers();
    let mut storage = MaybeUninit::uninit();
    let mut open = CaptureSkelBuilder::default()
        .open(&mut storage)
        .context("opening eBPF object")?;
    open.maps.rodata_data.as_deref_mut().context("rodata not mapped")?.self_tgid = std::process::id();
    let mut skel = open.load().context("loading eBPF programs (run as root)")?;
    skel.attach().context("attaching to tracepoints")?;

    let mut rb = RingBufferBuilder::new();
    rb.add(&skel.maps.events, move |data: &[u8]| {
        if let Some(ev) = Event::parse(data) {
            on_event(&ev);
        }
        0
    })?;
    let rb = rb.build()?;

    let start = Instant::now();
    let mut last = Instant::now();
    while RUNNING.load(Ordering::SeqCst) {
        match rb.poll(Duration::from_millis(100)) {
            Ok(()) => {}
            Err(e) if e.kind() == libbpf_rs::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
        if last.elapsed() >= Duration::from_secs(1) {
            last = Instant::now();
            every_second(read_drops(&skel.maps.drops));
        }
        if duration.is_some_and(|d| start.elapsed() >= d) {
            break;
        }
    }
    // Drain what is left in the buffer.
    let _ = rb.consume();
    Ok(())
}

fn read_drops(map: &impl MapCore) -> u64 {
    map.lookup_percpu(&0u32.to_ne_bytes(), MapFlags::ANY)
        .ok()
        .flatten()
        .map(|cpus| {
            cpus.iter()
                .filter_map(|v| v.get(..8).map(|b| u64::from_ne_bytes(b.try_into().unwrap())))
                .sum()
        })
        .unwrap_or(0)
}

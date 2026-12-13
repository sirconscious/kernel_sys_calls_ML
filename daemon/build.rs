use std::env;
use std::path::PathBuf;

use libbpf_cargo::SkeletonBuilder;

const SRC: &str = "src/bpf/capture.bpf.c";

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("capture.skel.rs");
    SkeletonBuilder::new()
        .source(SRC)
        .clang_args(["-O2", "-g", "-D__TARGET_ARCH_x86", "-I/usr/include/x86_64-linux-gnu"])
        .build_and_generate(&out)
        .expect("failed to build the eBPF program (is clang installed?)");
    println!("cargo:rerun-if-changed={SRC}");
}

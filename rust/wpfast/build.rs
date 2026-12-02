// Embed an FNV-1a 64 hash of src/lib.rs + Cargo.toml + Cargo.lock (in that
// order), so a test can tell whether an installed (e.g. committed) wheel was
// built from the source and the dependency versions in this repo. A
// dependency bump (e.g. a Dependabot PR that changes only Cargo.lock) makes
// the committed wheel stale and the test fails until tools/rebuild_wpfast.sh
// has been run.
use std::fs;

const FILES: [&str; 3] = ["src/lib.rs", "Cargo.toml", "Cargo.lock"];

fn main() {
    let mut h: u64 = 0xcbf29ce484222325;
    for f in FILES {
        println!("cargo:rerun-if-changed={}", f);
        for b in fs::read(f).expect(f) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=WPFAST_SRC_FNV={:016x}", h);
}

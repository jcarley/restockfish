// Records the rustc version for the `compiler` UCI command, and finds the default
// NNUE network for embedding in the binary.
use std::path::Path;
use std::process::Command;

/// Must match `nnue::network::EVAL_FILE_DEFAULT_NAME` (checked by a unit test).
const EVAL_FILE_DEFAULT_NAME: &str = "nn-1a298aa575a0.nnue";

fn main() {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let version = Command::new(rustc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "rustc (unknown version)".to_string());
    println!("cargo:rustc-env=RESTOCKFISH_RUSTC_VERSION={version}");
    println!("cargo:rerun-if-env-changed=RUSTC");

    // With the `embedded-net` feature (default), `main.rs` embeds the default
    // network from the crate root, like C++'s incbin. If the file is missing, the
    // binary loads it from disk at run time instead (cwd, then its own directory).
    println!("cargo::rustc-check-cfg=cfg(embedded_net)");
    if std::env::var_os("CARGO_FEATURE_EMBEDDED_NET").is_some() {
        let dir = std::env::var("CARGO_MANIFEST_DIR").expect("set by cargo");
        let net = Path::new(&dir).join(EVAL_FILE_DEFAULT_NAME);
        // Rerun when the file appears, changes or disappears.
        println!("cargo:rerun-if-changed={}", net.display());
        if net.is_file() {
            println!("cargo:rustc-cfg=embedded_net");
            println!("cargo:rustc-env=RESTOCKFISH_EMBEDDED_NET={}", net.display());
        } else {
            println!(
                "cargo:warning={EVAL_FILE_DEFAULT_NAME} not found in the crate root: building \
                 without an embedded network (download it with `make net`)"
            );
        }
    }
}

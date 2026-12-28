use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/bonsai_gfx1101.hip");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    let hip_path = env::var("HIP_PATH")
        .or_else(|_| env::var("ROCM_PATH"))
        .unwrap_or_else(|_| r"C:\Program Files\AMD\ROCm\7.2".to_string());
    let hip_root = Path::new(&hip_path);

    let clang_candidates = [
        hip_root.join("bin").join("clang++.exe"),
        hip_root.join("bin").join("amdclang++.exe"),
        PathBuf::from("clang++.exe"),
    ];
    let clang = clang_candidates
        .iter()
        .find(|p| p.exists())
        .cloned()
        .expect("Could not find ROCm clang++.exe; set HIP_PATH");

    let include_dir = hip_root.join("include");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let hsaco_path = out_dir.join("bonsai_gfx1101.hsaco");
    let src_path = Path::new("kernels").join("bonsai_gfx1101.hip");

    let status = Command::new(&clang)
        .args([
            "-x",
            "hip",
            "--cuda-device-only",
            "--offload-arch=gfx1101",
            "-O3",
            "-ffast-math",
            "-std=c++17",
            "-Wno-unused-result",
        ])
        .arg(format!("-I{}", include_dir.display()))
        .arg(&src_path)
        .arg("-o")
        .arg(&hsaco_path)
        .status()
        .expect("Failed to launch ROCm clang++");

    if !status.success() {
        panic!(
            "ROCm clang++ failed to compile {} for gfx1101 (exit {:?})",
            src_path.display(),
            status.code()
        );
    }
}

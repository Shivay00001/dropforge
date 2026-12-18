use serde::{Deserialize, Serialize};
use std::fs;

/// Live hardware capability profile used by `AutoConfigSolver` to prevent OOM
/// and tune batch size, thread parallelism, and precision automatically.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub simd_isa: String,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub gpu_detected: bool,
    pub gpu_name: Option<String>,
    pub gpu_vram_bytes: u64,
    pub recommended_precision: String,
    pub recommended_threads: usize,
}

impl HardwareProfile {
    /// Probes the host machine safely across Linux/Android/macOS/Windows without external tools.
    pub fn probe() -> Self {
        let os = std::env::consts::OS.to_string();
        let arch = std::env::consts::ARCH.to_string();
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);

        let simd_isa = detect_simd_isa(&arch);
        let (total_ram_bytes, available_ram_bytes) = read_meminfo();
        let (gpu_detected, gpu_name, gpu_vram_bytes) = detect_gpu();

        let recommended_precision = if gpu_detected {
            "bf16".to_string()
        } else {
            "fp32".to_string()
        };
        let recommended_threads = cpu_cores.clamp(1, 16);

        Self {
            os,
            arch,
            cpu_cores,
            simd_isa,
            total_ram_bytes,
            available_ram_bytes,
            gpu_detected,
            gpu_name,
            gpu_vram_bytes,
            recommended_precision,
            recommended_threads,
        }
    }
}

fn detect_simd_isa(arch: &str) -> String {
    match arch {
        "aarch64" => {
            if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
                let lower = cpuinfo.to_ascii_lowercase();
                if lower.contains("asimddp") || lower.contains("dotprod") {
                    return "ARM64-NEON+DotProd".to_string();
                }
                if lower.contains("asimd") || lower.contains("neon") {
                    return "ARM64-NEON".to_string();
                }
            }
            "ARM64-NEON".to_string()
        }
        "x86_64" => {
            if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
                let lower = cpuinfo.to_ascii_lowercase();
                if lower.contains("avx512f") {
                    return "x86_64-AVX512".to_string();
                }
                if lower.contains("avx2") {
                    return "x86_64-AVX2".to_string();
                }
            }
            "x86_64-SSE4.2".to_string()
        }
        other => format!("{other}-scalar"),
    }
}

fn read_meminfo() -> (u64, u64) {
    if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
        let mut total_kb: u64 = 0;
        let mut avail_kb: u64 = 0;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kb = parse_kb(rest);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = parse_kb(rest);
            }
        }
        if total_kb > 0 {
            let avail = if avail_kb > 0 { avail_kb } else { total_kb / 2 };
            return (total_kb * 1024, avail * 1024);
        }
    }
    // Safe fallback (4 GiB total, 2 GiB available) if /proc/meminfo is unavailable
    (4 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024)
}

fn parse_kb(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|num| num.parse::<u64>().ok())
        .unwrap_or(0)
}

fn detect_gpu() -> (bool, Option<String>, u64) {
    // Non-invasive detection via environment / sysfs without spawning failing binaries
    if let Ok(cuda_vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
        if !cuda_vis.trim().is_empty() && cuda_vis.trim() != "-1" {
            return (true, Some(format!("CUDA Device ({cuda_vis})")), 8 * 1024 * 1024 * 1024);
        }
    }
    (false, None, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_probe_returns_sane_values() {
        let hw = HardwareProfile::probe();
        assert!(hw.cpu_cores >= 1);
        assert!(hw.total_ram_bytes >= hw.available_ram_bytes);
        assert!(hw.available_ram_bytes > 0);
        assert!(!hw.simd_isa.is_empty());
    }
}

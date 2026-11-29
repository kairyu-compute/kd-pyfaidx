//! Automatic host and container (cgroup v1/v2) RAM detection, conservative RAM-tier
//! resource policies, and bounded-thread rayon pool helpers.
//!
//! Uses only Rust stdlib + `libc` (zero extra external crates).

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const KIB: u64 = 1024;
pub const MIB: u64 = 1024 * KIB;
pub const GIB: u64 = 1024 * MIB;

pub const MIN_BGZF_BLOCK_BYTES: usize = 65_536;
pub const MIN_POLICY_CACHE_BYTES: usize = 256 * 1024; // 256 KiB floor for derived budgets
pub const LOW_TIER_MAX_CACHE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB
pub const MODERATE_TIER_API_CACHE_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
pub const HIGH_TIER_API_CACHE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
pub const CLI_DEFAULT_MAX_CACHE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB

pub const LOW_EXPLICIT_BUDGET_THRESHOLD: u64 = 128 * MIB;
pub const MODERATE_EXPLICIT_BUDGET_THRESHOLD: u64 = 512 * MIB;
pub const LOW_TOTAL_RAM_THRESHOLD: u64 = 8 * GIB;
pub const LOW_AVAIL_RAM_THRESHOLD: u64 = 2 * GIB;
pub const MODERATE_TOTAL_RAM_THRESHOLD: u64 = 16 * GIB;
pub const MODERATE_AVAIL_RAM_THRESHOLD: u64 = 6 * GIB;

/// Detected host / cgroup memory snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub cgroup_limit_bytes: Option<u64>,
}

/// Active RAM tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamTier {
    Low,
    Moderate,
    High,
}

impl RamTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            RamTier::Low => "low",
            RamTier::Moderate => "moderate",
            RamTier::High => "high",
        }
    }
}

/// Source of the active budget decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetSource {
    Explicit,
    Env,
    Auto,
}

impl BudgetSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            BudgetSource::Explicit => "explicit",
            BudgetSource::Env => "env",
            BudgetSource::Auto => "auto",
        }
    }
}

/// Effective RAM-aware runtime policy governing BGZF caches, streaming chunks, and threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPolicy {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub cgroup_limit_bytes: Option<u64>,
    pub tier: RamTier,
    pub cache_bytes: usize,
    pub cli_cache_bytes: usize,
    pub cli_chunk_size: usize,
    pub iter_chunk_size: usize,
    pub bgzf_index_batch_blocks: usize,
    pub max_threads: usize,
    pub budget_source: BudgetSource,
    pub explicit_budget_bytes: Option<u64>,
}

/// Parse human-readable memory budget strings (e.g. `64M`, `256K`, `1GiB`, `8388608`).
pub fn parse_memory_budget_str(text: &str) -> Result<u64, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Empty memory budget string".to_string());
    }
    let split_idx = trimmed
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(trimmed.len());
    let (num_part, unit_part) = trimmed.split_at(split_idx);
    let num: f64 = num_part
        .parse()
        .map_err(|_| format!("Invalid memory budget specification: {:?}", text))?;
    if !num.is_finite() || num <= 0.0 {
        return Err(format!("Memory budget must be > 0, got {:?}", text));
    }
    let unit = unit_part.trim().to_ascii_lowercase();
    let mult: f64 = match unit.as_str() {
        "" | "b" => 1.0,
        "k" | "kb" | "kib" => KIB as f64,
        "m" | "mb" | "mib" => MIB as f64,
        "g" | "gb" | "gib" => GIB as f64,
        "t" | "tb" | "tib" => (1024 * GIB) as f64,
        _ => return Err(format!("Unknown memory budget unit in {:?}", text)),
    };
    let bytes = (num * mult) as u64;
    Ok(bytes.max(MIN_BGZF_BLOCK_BYTES as u64))
}

/// Parse `/proc/meminfo` content and return `(total_bytes, available_bytes)`.
pub fn parse_proc_meminfo(content: &str) -> Option<(u64, u64)> {
    let mut mem_total_kb: Option<u64> = None;
    let mut mem_avail_kb: Option<u64> = None;
    let mut mem_free_kb: Option<u64> = None;
    let mut buffers_kb: Option<u64> = None;
    let mut cached_kb: Option<u64> = None;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<u64>() else {
            continue;
        };
        match key {
            "MemTotal:" => mem_total_kb = Some(val),
            "MemAvailable:" => mem_avail_kb = Some(val),
            "MemFree:" => mem_free_kb = Some(val),
            "Buffers:" => buffers_kb = Some(val),
            "Cached:" => cached_kb = Some(val),
            _ => {}
        }
    }

    let total = mem_total_kb? * KIB;
    let avail_kb = mem_avail_kb
        .or_else(|| Some(mem_free_kb.unwrap_or(0) + buffers_kb.unwrap_or(0) + cached_kb.unwrap_or(0)))?;
    let avail = (avail_kb * KIB).min(total);
    Some((total, avail))
}

/// Parse a cgroup v2/v1 limit string (`"max"` -> `None`, huge v1 sentinels -> `None`).
pub fn parse_cgroup_limit_text(text: &str, host_total: u64) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    let val: u64 = trimmed.parse().ok()?;
    // Ignore kernel sentinel values (e.g., PAGE_COUNTER_MAX ~9e18) or limits >= host_total
    if val == 0 || val >= (1u64 << 60) || (host_total > 0 && val >= host_total) {
        return None;
    }
    Some(val)
}

/// Apply optional cgroup limit/current usage on top of host `(total, available)` bytes.
pub fn apply_cgroup_limits(
    host_total: u64,
    host_avail: u64,
    cgroup_limit: Option<u64>,
    cgroup_current: Option<u64>,
) -> HostMemory {
    if let Some(limit) = cgroup_limit {
        let eff_total = host_total.min(limit);
        let eff_avail = match cgroup_current {
            Some(used) => host_avail.min(limit.saturating_sub(used)).min(eff_total),
            None => host_avail.min(eff_total),
        };
        HostMemory {
            total_bytes: eff_total,
            available_bytes: eff_avail,
            cgroup_limit_bytes: Some(limit),
        }
    } else {
        HostMemory {
            total_bytes: host_total,
            available_bytes: host_avail.min(host_total),
            cgroup_limit_bytes: None,
        }
    }
}

/// Detect Linux memory from configurable `/proc/meminfo` and cgroup root directories
/// (separated for deterministic unit testing on all platforms).
pub fn detect_linux_memory_in(
    proc_meminfo: &Path,
    proc_self_cgroup: &Path,
    cgroup_root: &Path,
) -> Option<HostMemory> {
    let meminfo_text = std::fs::read_to_string(proc_meminfo).ok()?;
    let (host_total, host_avail) = parse_proc_meminfo(&meminfo_text)?;

    let mut tightest_limit: Option<u64> = None;
    let mut matching_current: Option<u64> = None;

    // 1. Check cgroup v2 hierarchy (from process cgroup path up to cgroup_root)
    let mut v2_dirs = Vec::new();
    if let Ok(cg_text) = std::fs::read_to_string(proc_self_cgroup) {
        for line in cg_text.lines() {
            if let Some(rel) = line.strip_prefix("0::") {
                let rel_clean = rel.trim().trim_start_matches('/');
                if !rel_clean.is_empty() {
                    let mut cur = cgroup_root.join(rel_clean);
                    loop {
                        v2_dirs.push(cur.clone());
                        if cur == cgroup_root {
                            break;
                        }
                        if !cur.pop() {
                            break;
                        }
                    }
                }
            }
        }
    }
    if !v2_dirs.iter().any(|p| p == cgroup_root) {
        v2_dirs.push(cgroup_root.to_path_buf());
    }

    for dir in &v2_dirs {
        let max_path = dir.join("memory.max");
        if let Ok(txt) = std::fs::read_to_string(&max_path) {
            if let Some(lim) = parse_cgroup_limit_text(&txt, host_total) {
                if tightest_limit.map_or(true, |prev| lim < prev) {
                    tightest_limit = Some(lim);
                    matching_current = std::fs::read_to_string(dir.join("memory.current"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok());
                }
            }
        }
    }

    // 2. Check cgroup v1 (`<cgroup_root>/memory/memory.limit_in_bytes`)
    let v1_dir = cgroup_root.join("memory");
    if let Ok(txt) = std::fs::read_to_string(v1_dir.join("memory.limit_in_bytes")) {
        if let Some(lim) = parse_cgroup_limit_text(&txt, host_total) {
            if tightest_limit.map_or(true, |prev| lim < prev) {
                tightest_limit = Some(lim);
                matching_current = std::fs::read_to_string(v1_dir.join("memory.usage_in_bytes"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
            }
        }
    }

    Some(apply_cgroup_limits(
        host_total,
        host_avail,
        tightest_limit,
        matching_current,
    ))
}

#[cfg(target_os = "macos")]
fn detect_host_memory_os() -> HostMemory {
    let mut total_bytes: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let name = b"hw.memsize\0";
    // SAFETY: Standard read-only sysctlbyname query for `hw.memsize` into aligned `u64`.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr() as *const libc::c_char,
            (&mut total_bytes as *mut u64).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || total_bytes == 0 {
        total_bytes = 8 * GIB;
    }

    // Query Mach vm_statistics64 for free + inactive + speculative pages.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_bytes: u64 = if page_size > 0 {
        page_size as u64
    } else {
        16_384
    };

    #[repr(C)]
    #[derive(Default)]
    struct VmStat64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    const HOST_VM_INFO64: i32 = 4;
    let mut vm_info = VmStat64::default();
    let mut count: u32 = (std::mem::size_of::<VmStat64>() / std::mem::size_of::<u32>()) as u32;

    extern "C" {
        fn mach_host_self() -> u32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info_out: *mut i32,
            host_info_out_cnt: *mut u32,
        ) -> i32;
    }

    // SAFETY: Standard Mach read-only host_statistics64(HOST_VM_INFO64) query.
    let kr = unsafe {
        host_statistics64(
            mach_host_self(),
            HOST_VM_INFO64,
            (&mut vm_info as *mut VmStat64).cast::<i32>(),
            &mut count,
        )
    };

    let available_bytes = if kr == 0 {
        let avail_pages = (vm_info.free_count as u64)
            + (vm_info.inactive_count as u64)
            + (vm_info.speculative_count as u64);
        (avail_pages.saturating_mul(page_bytes)).min(total_bytes)
    } else {
        total_bytes / 2
    };

    HostMemory {
        total_bytes,
        available_bytes,
        cgroup_limit_bytes: None,
    }
}

#[cfg(target_os = "linux")]
fn detect_host_memory_os() -> HostMemory {
    detect_linux_memory_in(
        Path::new("/proc/meminfo"),
        Path::new("/proc/self/cgroup"),
        Path::new("/sys/fs/cgroup"),
    )
    .unwrap_or(HostMemory {
        total_bytes: 8 * GIB,
        available_bytes: 2 * GIB,
        cgroup_limit_bytes: None,
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn detect_host_memory_os() -> HostMemory {
    HostMemory {
        total_bytes: 8 * GIB,
        available_bytes: 2 * GIB,
        cgroup_limit_bytes: None,
    }
}

/// Detect current host/cgroup memory.
pub fn detect_host_memory() -> HostMemory {
    detect_host_memory_os()
}

fn available_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .max(1)
}

/// Compute `MemoryPolicy` from a `HostMemory` reading, optional explicit/env budget,
/// budget source, and logical CPU count. Pure function for deterministic testing.
pub fn compute_memory_policy(
    host: HostMemory,
    explicit_budget_bytes: Option<u64>,
    budget_source: BudgetSource,
    cpus: usize,
) -> MemoryPolicy {
    let cpus = cpus.max(1);

    let host_tier = if host.total_bytes <= LOW_TOTAL_RAM_THRESHOLD
        || host.available_bytes <= LOW_AVAIL_RAM_THRESHOLD
    {
        RamTier::Low
    } else if host.total_bytes <= MODERATE_TOTAL_RAM_THRESHOLD
        || host.available_bytes <= MODERATE_AVAIL_RAM_THRESHOLD
    {
        RamTier::Moderate
    } else {
        RamTier::High
    };

    let tier = match explicit_budget_bytes {
        Some(b) if b <= LOW_EXPLICIT_BUDGET_THRESHOLD => RamTier::Low,
        Some(b) if b <= MODERATE_EXPLICIT_BUDGET_THRESHOLD => match host_tier {
            RamTier::Low => RamTier::Low,
            _ => RamTier::Moderate,
        },
        Some(_) => host_tier,
        None => host_tier,
    };

    let (cache_bytes, cli_cache_bytes, cli_chunk_size, iter_chunk_size, bgzf_batch, max_threads) =
        match tier {
            RamTier::Low => {
                let derived_cache = match explicit_budget_bytes {
                    Some(b) => {
                        let quarter = (b / 4) as usize;
                        if (b as usize) < MIN_POLICY_CACHE_BYTES {
                            (b as usize).max(MIN_BGZF_BLOCK_BYTES)
                        } else {
                            quarter
                                .clamp(MIN_POLICY_CACHE_BYTES, LOW_TIER_MAX_CACHE_BYTES)
                        }
                    }
                    None => {
                        let eighth = (host.available_bytes / 8) as usize;
                        eighth.clamp(MIN_POLICY_CACHE_BYTES, LOW_TIER_MAX_CACHE_BYTES)
                    }
                };
                let cli_cache = derived_cache.min(2 * 1024 * 1024).max(
                    derived_cache.min(MIN_POLICY_CACHE_BYTES),
                );
                let batch = (derived_cache / MIN_BGZF_BLOCK_BYTES).clamp(4, 32);
                let threads = match explicit_budget_bytes {
                    Some(b) if b <= 4 * MIB => cpus.min(2),
                    _ => cpus.min(4),
                };
                (derived_cache, cli_cache, 256, 256, batch, threads)
            }
            RamTier::Moderate => {
                let derived_cache = match explicit_budget_bytes {
                    Some(b) => ((b / 4) as usize)
                        .clamp(MIN_POLICY_CACHE_BYTES, MODERATE_TIER_API_CACHE_BYTES),
                    None => MODERATE_TIER_API_CACHE_BYTES,
                };
                let cli_cache = derived_cache.min(CLI_DEFAULT_MAX_CACHE_BYTES);
                (derived_cache, cli_cache, 512, 512, 48, cpus.min(6))
            }
            RamTier::High => {
                let derived_cache = match explicit_budget_bytes {
                    Some(b) => ((b / 4) as usize)
                        .clamp(MIN_POLICY_CACHE_BYTES, HIGH_TIER_API_CACHE_BYTES),
                    None => HIGH_TIER_API_CACHE_BYTES,
                };
                let cli_cache = derived_cache.min(CLI_DEFAULT_MAX_CACHE_BYTES);
                (derived_cache, cli_cache, 512, 1024, 64, cpus.min(8))
            }
        };

    MemoryPolicy {
        total_bytes: host.total_bytes,
        available_bytes: host.available_bytes,
        cgroup_limit_bytes: host.cgroup_limit_bytes,
        tier,
        cache_bytes,
        cli_cache_bytes,
        cli_chunk_size,
        iter_chunk_size,
        bgzf_index_batch_blocks: bgzf_batch,
        max_threads,
        budget_source,
        explicit_budget_bytes,
    }
}

/// Resolve the active `MemoryPolicy` using priority:
/// explicit `budget_bytes` > `KAIINDEX_MEMORY_BUDGET` env var > automatic host/cgroup detection.
pub fn resolve_memory_policy(explicit_budget_bytes: Option<u64>) -> Result<MemoryPolicy, String> {
    let host = detect_host_memory();
    let cpus = available_cpus();

    if let Some(b) = explicit_budget_bytes {
        return Ok(compute_memory_policy(
            host,
            Some(b.max(MIN_BGZF_BLOCK_BYTES as u64)),
            BudgetSource::Explicit,
            cpus,
        ));
    }

    if let Ok(env_val) = std::env::var("KAIINDEX_MEMORY_BUDGET") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let parsed = parse_memory_budget_str(trimmed)?;
            return Ok(compute_memory_policy(
                host,
                Some(parsed),
                BudgetSource::Env,
                cpus,
            ));
        }
    }

    Ok(compute_memory_policy(host, None, BudgetSource::Auto, cpus))
}

// ---------------------------------------------------------------------------
// Bounded Rayon ThreadPool registry (never spawns default 15-thread global pool)
// ---------------------------------------------------------------------------

static BOUNDED_POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

fn get_bounded_pool(num_threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    let n = num_threads.clamp(2, 8);
    let map_lock = BOUNDED_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map_lock.lock().unwrap();
    if let Some(pool) = guard.get(&n) {
        return Some(pool.clone());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .stack_size(1024 * 1024) // 1 MiB stack avoids 8 MiB per-thread virtual bloat
        .thread_name(move |idx| format!("kaiindex-w{}-{}", n, idx))
        .build()
        .ok()?;
    let arc = Arc::new(pool);
    guard.insert(n, arc.clone());
    Some(arc)
}

/// Execute `op` using at most `max_threads` worker threads, capped dynamically by `work_items`.
///
/// When `effective_threads <= 1`, executes directly on the calling thread without allocating
/// any worker threads or thread stacks.
pub fn run_bounded<F, R>(max_threads: usize, work_items: usize, op: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let effective = max_threads.min(work_items).min(8);
    if effective <= 1 {
        return op();
    }
    if let Some(pool) = get_bounded_pool(effective) {
        pool.install(op)
    } else {
        op()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_memory_budget_str() {
        assert_eq!(parse_memory_budget_str("512K").unwrap(), 512 * KIB);
        assert_eq!(parse_memory_budget_str("4M").unwrap(), 4 * MIB);
        assert_eq!(parse_memory_budget_str("16MiB").unwrap(), 16 * MIB);
        assert_eq!(parse_memory_budget_str("8G").unwrap(), 8 * GIB);
        assert_eq!(parse_memory_budget_str("1048576").unwrap(), 1_048_576);
        assert!(parse_memory_budget_str("0").is_err());
        assert!(parse_memory_budget_str("abc").is_err());
    }

    #[test]
    fn test_linux_meminfo_and_cgroup_v2_v1_detection() {
        let dir = std::env::temp_dir().join(format!("kaiindex_mem_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cg_root = dir.join("cgroup");
        let cg_sub = cg_root.join("kubepods/pod1");
        std::fs::create_dir_all(&cg_sub).unwrap();
        std::fs::create_dir_all(cg_root.join("memory")).unwrap();

        let meminfo = dir.join("meminfo");
        std::fs::write(
            &meminfo,
            "MemTotal:       33554432 kB\nMemFree:        1000000 kB\nMemAvailable:   16777216 kB\n",
        )
        .unwrap();
        let self_cg = dir.join("self_cgroup");
        std::fs::write(&self_cg, "0::/kubepods/pod1\n").unwrap();

        // cgroup v2 limit of 2 GiB with 1.5 GiB currently used -> 512 MiB available!
        std::fs::write(cg_sub.join("memory.max"), format!("{}\n", 2 * GIB)).unwrap();
        std::fs::write(cg_sub.join("memory.current"), format!("{}\n", 1536 * MIB)).unwrap();

        let detected = detect_linux_memory_in(&meminfo, &self_cg, &cg_root).unwrap();
        assert_eq!(detected.total_bytes, 2 * GIB);
        assert_eq!(detected.available_bytes, 512 * MIB);
        assert_eq!(detected.cgroup_limit_bytes, Some(2 * GIB));

        let pol = compute_memory_policy(detected, None, BudgetSource::Auto, 16);
        assert_eq!(pol.tier, RamTier::Low);
        assert!(pol.cache_bytes <= LOW_TIER_MAX_CACHE_BYTES);
        assert_eq!(pol.cli_chunk_size, 256);
        assert_eq!(pol.iter_chunk_size, 256);
        assert!(pol.bgzf_index_batch_blocks <= 32);
        assert!(pol.max_threads <= 4);

        // cgroup v1 tighter limit (1 GiB) overrides v2
        std::fs::write(cg_root.join("memory/memory.limit_in_bytes"), format!("{}\n", GIB)).unwrap();
        std::fs::write(cg_root.join("memory/memory.usage_in_bytes"), format!("{}\n", 256 * MIB)).unwrap();
        let detected_v1 = detect_linux_memory_in(&meminfo, &self_cg, &cg_root).unwrap();
        assert_eq!(detected_v1.total_bytes, GIB);
        assert_eq!(detected_v1.available_bytes, 768 * MIB);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ram_tier_classification_and_overrides() {
        let high_host = HostMemory {
            total_bytes: 48 * GIB,
            available_bytes: 24 * GIB,
            cgroup_limit_bytes: None,
        };
        let p_high = compute_memory_policy(high_host, None, BudgetSource::Auto, 16);
        assert_eq!(p_high.tier, RamTier::High);
        assert_eq!(p_high.cache_bytes, 16 * 1024 * 1024);
        assert_eq!(p_high.cli_cache_bytes, 4 * 1024 * 1024);
        assert_eq!(p_high.cli_chunk_size, 512);
        assert_eq!(p_high.iter_chunk_size, 1024);
        assert_eq!(p_high.max_threads, 8);

        let mod_host = HostMemory {
            total_bytes: 16 * GIB,
            available_bytes: 4 * GIB,
            cgroup_limit_bytes: None,
        };
        let p_mod = compute_memory_policy(mod_host, None, BudgetSource::Auto, 12);
        assert_eq!(p_mod.tier, RamTier::Moderate);
        assert_eq!(p_mod.cache_bytes, 8 * 1024 * 1024);
        assert_eq!(p_mod.cli_cache_bytes, 4 * 1024 * 1024);
        assert_eq!(p_mod.cli_chunk_size, 512);
        assert_eq!(p_mod.iter_chunk_size, 512);
        assert_eq!(p_mod.max_threads, 6);

        // Explicit 8 MiB budget on a 48 GiB host forces low-RAM tier with <= 25% cache (2 MiB)
        let p_low_override = compute_memory_policy(high_host, Some(8 * MIB), BudgetSource::Explicit, 16);
        assert_eq!(p_low_override.tier, RamTier::Low);
        assert_eq!(p_low_override.cache_bytes, 2 * 1024 * 1024);
        assert!(p_low_override.cli_cache_bytes <= 2 * 1024 * 1024);
        assert_eq!(p_low_override.cli_chunk_size, 256);
        assert_eq!(p_low_override.iter_chunk_size, 256);
        assert!(p_low_override.bgzf_index_batch_blocks <= 32);
        assert!(p_low_override.max_threads <= 4);

        // Explicit 512 KiB budget clamps derived cache to 256 KiB floor
        let p_tiny = compute_memory_policy(high_host, Some(512 * KIB), BudgetSource::Env, 16);
        assert_eq!(p_tiny.tier, RamTier::Low);
        assert_eq!(p_tiny.cache_bytes, MIN_POLICY_CACHE_BYTES);
        assert!(p_tiny.max_threads <= 2);
    }

    #[test]
    fn test_live_host_detection_sane() {
        let host = detect_host_memory();
        assert!(host.total_bytes >= 64 * MIB);
        assert!(host.available_bytes <= host.total_bytes);
    }
}

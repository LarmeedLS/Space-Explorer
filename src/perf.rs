//! Lightweight Performance & Hardware Resource Telemetry (`src/perf.rs`).
//!
//! Writes live FPS (Current / Avg / Min / Max / 1% Low), frame times (ms), game CPU %,
//! process RAM (RSS / Peak), GPU utilization %, and VRAM usage to `/tmp/space-perf.txt`
//! (with `./tmp/space-perf.txt` fallback) at 1 Hz, plus a compact `[PERF]` log line every 5 s.
//!
//! All OS/GPU polling runs on a dedicated 1 Hz background thread so the main render loop
//! pays effectively zero overhead (~10 ns/frame scalar tracking).

use bevy::prelude::*;
use bevy::window::{PresentMode, PrimaryWindow};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
#[cfg(not(test))]
use std::time::Duration;
use std::time::Instant;

use crate::camera::{CameraViewMode, SpaceCamera};
use crate::celestial::TextureQualityConfig;
use crate::navigation::NavigationComputer;
use crate::relativity::RelativisticState;
use crate::ui::{HudDisplayState, StartupLoadingTracker};

/// Snapshot of process & GPU hardware resource usage collected on a 1 Hz background thread.
#[derive(Clone, Debug, Default)]
pub struct HardwareResourceSnapshot {
    /// Process resident RAM in MiB (`VmRSS`)
    pub ram_mib: Option<f64>,
    /// Process peak resident RAM in MiB (`VmHWM`)
    pub ram_peak_mib: Option<f64>,
    /// Process CPU usage across cores (100% = 1 full core)
    pub cpu_core_pct: Option<f64>,
    /// Process CPU usage normalized by total logical cores (0..100%)
    pub cpu_total_pct: Option<f64>,
    /// Logical CPU core count
    pub cpu_cores: usize,
    /// GPU name (if available)
    pub gpu_name: Option<String>,
    /// GPU busy / compute+graphics utilization (0..100%)
    pub gpu_util_pct: Option<f64>,
    /// Process-specific VRAM usage in MiB (when reported by NVIDIA pmon or DRM fdinfo)
    pub game_vram_mib: Option<f64>,
    /// Total system GPU VRAM used in MiB
    pub total_vram_used_mib: Option<f64>,
    /// Total GPU VRAM capacity in MiB
    pub total_vram_cap_mib: Option<f64>,
}

/// Classifies the primary frame-time bottleneck from 1 Hz hardware telemetry counters.
pub fn classify_bottleneck(
    gpu_util_pct: Option<f64>,
    cpu_core_pct: Option<f64>,
    cpu_total_pct: Option<f64>,
) -> &'static str {
    let gpu_high = gpu_util_pct.map_or(false, |g| g >= 90.0);
    let cpu_high =
        cpu_core_pct.map_or(false, |c| c >= 90.0) || cpu_total_pct.map_or(false, |c| c >= 80.0);
    match (gpu_high, cpu_high) {
        (true, true) => "GPU+CPU-bound",
        (true, false) => "GPU-bound",
        (false, true) => "CPU-bound",
        (false, false) => {
            if gpu_util_pct.is_some() || cpu_core_pct.is_some() || cpu_total_pct.is_some() {
                "Stall/Sync"
            } else {
                "Unknown"
            }
        }
    }
}

/// Live rendering and simulation snapshot populated each frame by core systems with zero per-frame
/// allocations, consumed by `[PerfAlert]` hitch alerts and 5-second `[PERF]` summaries so any frame
/// drop immediately identifies the active pass, shadow mode, star-bucket density, plumes, and cause.
#[derive(Resource, Debug, Clone)]
pub struct RenderPerfDiagnostics {
    pub sky_curved: bool,
    pub curved_body_name: String,
    pub curved_dist_rs: f32,
    pub curved_fg_stars: u8,
    pub star_entries: usize,
    pub star_max_cell: u32,
    pub star_sgra_cluster: bool,
    pub shadows_rt: bool,
    pub active_dir_lights: u8,
    pub local_shadow_occluders: u8,
    pub recent_star_rebucket: Option<(String, Instant)>,
    pub last_hitch_log: Option<Instant>,
    pub suppressed_hitches: u32,
    pub worst_suppressed_ms: f64,
}

impl Default for RenderPerfDiagnostics {
    fn default() -> Self {
        Self {
            sky_curved: false,
            curved_body_name: String::new(),
            curved_dist_rs: 0.0,
            curved_fg_stars: 0,
            star_entries: 0,
            star_max_cell: 0,
            star_sgra_cluster: false,
            shadows_rt: false,
            active_dir_lights: 0,
            local_shadow_occluders: 0,
            recent_star_rebucket: None,
            last_hitch_log: None,
            suppressed_hitches: 0,
            worst_suppressed_ms: 0.0,
        }
    }
}

impl RenderPerfDiagnostics {
    /// Updates `curved_body_name` without reallocating when unchanged.
    pub fn set_curved_body_name(&mut self, name: &str) {
        if self.curved_body_name != name {
            self.curved_body_name.clear();
            self.curved_body_name.push_str(name);
        }
    }

    /// Records a completed star-catalog re-bucket for `[PerfAlert]` correlation.
    pub fn record_star_rebucket(&mut self, description: String) {
        self.recent_star_rebucket = Some((description, Instant::now()));
    }
}

/// Frame-rate and frame-time statistics tracker + 1 Hz file reporter resource.
/// Enabled automatically when `SPACE_PERF=1` (set by `./run.sh`) or `--perf` CLI flag is passed;
/// completely inactive (zero file writes, zero background threads) in public release binaries.
#[derive(Resource)]
pub struct PerfTelemetryState {
    enabled: bool,
    output_path: PathBuf,
    shared_hw: Arc<Mutex<HardwareResourceSnapshot>>,
    warmup_timer_s: f64,
    report_accum_s: f64,
    log_accum_s: f64,
    window_frames: u64,
    window_secs: f64,
    total_frames: u64,
    total_secs: f64,
    min_fps: f64,
    max_fps: f64,
    min_ms: f64,
    max_ms: f64,
    recent_frame_ms: VecDeque<f64>,
    history_lines: VecDeque<String>,
    session_start: Instant,
    last_vsync: Option<bool>,
}

impl Default for PerfTelemetryState {
    fn default() -> Self {
        let enabled = is_perf_telemetry_enabled();
        let output_path = if enabled {
            resolve_perf_output_path()
        } else {
            PathBuf::new()
        };
        let shared_hw = Arc::new(Mutex::new(HardwareResourceSnapshot {
            cpu_cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            ..Default::default()
        }));

        // Spawn 1 Hz background resource sampler ONLY when explicitly enabled (never in public releases)
        #[cfg(not(test))]
        if enabled {
            spawn_resource_monitor_thread(Arc::clone(&shared_hw));
        }

        Self {
            enabled,
            output_path,
            shared_hw,
            warmup_timer_s: 0.0,
            report_accum_s: 0.0,
            log_accum_s: 0.0,
            window_frames: 0,
            window_secs: 0.0,
            total_frames: 0,
            total_secs: 0.0,
            min_fps: f64::INFINITY,
            max_fps: 0.0,
            min_ms: f64::INFINITY,
            max_ms: 0.0,
            recent_frame_ms: VecDeque::with_capacity(600),
            history_lines: VecDeque::with_capacity(300),
            session_start: Instant::now(),
            last_vsync: None,
        }
    }
}

impl PerfTelemetryState {
    /// Resets FPS min/max/avg/1%-low accumulators (e.g. automatically when VSync is toggled).
    pub fn reset_fps_stats(&mut self) {
        self.total_frames = 0;
        self.total_secs = 0.0;
        self.min_fps = f64::INFINITY;
        self.max_fps = 0.0;
        self.min_ms = f64::INFINITY;
        self.max_ms = 0.0;
        self.recent_frame_ms.clear();
        self.window_frames = 0;
        self.window_secs = 0.0;
    }

    /// Computes `(one_percent_low_fps, p99_ms)` from the rolling frame-time buffer.
    pub fn compute_tail_metrics(&self) -> (f64, f64) {
        if self.recent_frame_ms.is_empty() {
            return (0.0, 0.0);
        }
        let mut sorted: Vec<f64> = self.recent_frame_ms.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let p99_idx = ((n as f64) * 0.99).floor() as usize;
        let p99_ms = sorted[p99_idx.min(n - 1)].max(1e-4);

        // 1% low = average of the slowest 1% of frames (at least 1 frame)
        let tail_count = (n / 100).max(1);
        let tail_sum: f64 = sorted[n - tail_count..].iter().sum();
        let tail_avg_ms = (tail_sum / tail_count as f64).max(1e-4);
        (1000.0 / tail_avg_ms, p99_ms)
    }

    /// Records a single completed gameplay frame duration in seconds.
    pub fn record_frame(&mut self, dt_s: f64) {
        if !dt_s.is_finite() || dt_s <= 1e-6 || dt_s > 2.0 {
            return;
        }
        let frame_ms = dt_s * 1000.0;
        let inst_fps = 1.0 / dt_s;

        self.window_frames += 1;
        self.window_secs += dt_s;
        self.total_frames += 1;
        self.total_secs += dt_s;

        if inst_fps < self.min_fps {
            self.min_fps = inst_fps;
        }
        if inst_fps > self.max_fps {
            self.max_fps = inst_fps;
        }
        if frame_ms < self.min_ms {
            self.min_ms = frame_ms;
        }
        if frame_ms > self.max_ms {
            self.max_ms = frame_ms;
        }

        if self.recent_frame_ms.len() >= 600 {
            self.recent_frame_ms.pop_front();
        }
        self.recent_frame_ms.push_back(frame_ms);
    }

    pub fn hardware_snapshot(&self) -> HardwareResourceSnapshot {
        self.shared_hw
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

fn is_perf_telemetry_enabled() -> bool {
    if let Ok(val) = std::env::var("SPACE_PERF") {
        let v = val.trim();
        if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") {
            return true;
        }
    }
    std::env::args().any(|arg| arg == "--perf")
}

fn resolve_perf_output_path() -> PathBuf {
    let tmp_path = PathBuf::from("/tmp/space-perf.txt");
    if std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .open(&tmp_path)
        .is_ok()
    {
        return tmp_path;
    }
    let local_tmp = PathBuf::from("tmp");
    let _ = std::fs::create_dir_all(&local_tmp);
    local_tmp.join("space-perf.txt")
}

/// Bevy system collecting per-frame FPS metrics and flushing `/tmp/space-perf.txt` at 1 Hz.
#[allow(clippy::too_many_arguments)]
pub fn perf_telemetry_system(
    time: Res<Time>,
    mut perf: ResMut<PerfTelemetryState>,
    loading_tracker: Option<Res<StartupLoadingTracker>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    camera_query: Query<&SpaceCamera>,
    shuttle_query: Query<&RelativisticState, With<crate::flight::Shuttle>>,
    nav: Option<Res<NavigationComputer>>,
    hud: Option<Res<HudDisplayState>>,
    tex_quality: Option<Res<TextureQualityConfig>>,
    diag: Option<Res<RenderPerfDiagnostics>>,
) {
    if !perf.enabled {
        return;
    }
    // Wait until startup asset loading completes + 1.0 s GPU pipeline warmup
    if loading_tracker.as_ref().map_or(false, |t| !t.is_loaded) {
        return;
    }
    let dt = time.delta_secs_f64();
    if perf.warmup_timer_s < 1.0 {
        perf.warmup_timer_s += dt;
        return;
    }

    let vsync_on = windows
        .get_single()
        .map(|w| matches!(w.present_mode, PresentMode::AutoVsync | PresentMode::Fifo | PresentMode::FifoRelaxed))
        .unwrap_or(false);
    if perf.last_vsync.map_or(false, |prev| prev != vsync_on) {
        perf.reset_fps_stats();
        perf.history_lines.push_back(format!(
            "--- [VSync toggled -> {} — FPS stats reset] ---",
            if vsync_on { "ON" } else { "OFF" }
        ));
    }
    perf.last_vsync = Some(vsync_on);

    perf.record_frame(dt);
    perf.report_accum_s += dt;
    perf.log_accum_s += dt;

    if perf.report_accum_s < 1.0 || perf.window_secs <= 1e-4 {
        return;
    }

    let cur_fps = perf.window_frames as f64 / perf.window_secs;
    let avg_fps = if perf.total_secs > 1e-4 {
        perf.total_frames as f64 / perf.total_secs
    } else {
        cur_fps
    };
    let avg_ms = if avg_fps > 1e-4 { 1000.0 / avg_fps } else { 0.0 };
    let min_fps = if perf.min_fps.is_finite() { perf.min_fps } else { cur_fps };
    let max_fps = perf.max_fps.max(cur_fps);
    let min_ms = if perf.min_ms.is_finite() { perf.min_ms } else { avg_ms };
    let max_ms = perf.max_ms.max(avg_ms);
    let (low1_fps, p99_ms) = perf.compute_tail_metrics();

    perf.window_frames = 0;
    perf.window_secs = 0.0;
    perf.report_accum_s = 0.0;

    let hw = perf
        .shared_hw
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();

    let cam_str = camera_query
        .get_single()
        .map(|c| match c.mode {
            CameraViewMode::Cockpit => "Cockpit",
            CameraViewMode::Chase => "Chase",
        })
        .unwrap_or("Unknown");
    let hud_str = hud
        .as_ref()
        .map(|h| format!("{:?}", h.mode))
        .unwrap_or_else(|| "Unknown".to_string());
    let tex_str = tex_quality
        .as_ref()
        .map(|t| t.quality_label)
        .unwrap_or("Auto");
    let (beta, gamma) = shuttle_query
        .get_single()
        .map(|r| (r.beta, r.gamma))
        .unwrap_or((0.0, 1.0));
    let scene_str = nav
        .as_ref()
        .map(|n| {
            let body = n
                .closest_body_name
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(n.target_name.as_str());
            let alt = n
                .closest_altitude_m
                .or(n.altitude_m)
                .map(crate::navigation::format_nav_distance)
                .unwrap_or_else(|| "N/A".to_string());
            format!("{} ({})", body, alt)
        })
        .unwrap_or_else(|| "Space".to_string());

    let elapsed_s = perf.session_start.elapsed().as_secs();
    let ram_str = hw
        .ram_mib
        .map(|r| format!("{:.0} MiB", r))
        .unwrap_or_else(|| "N/A".to_string());
    let ram_peak_str = hw
        .ram_peak_mib
        .map(|r| format!("{:.0} MiB", r))
        .unwrap_or_else(|| "N/A".to_string());
    let cpu_str = match (hw.cpu_core_pct, hw.cpu_total_pct) {
        (Some(core), Some(tot)) => format!("{:.1}% ({:.1}% of {}c)", core, tot, hw.cpu_cores),
        _ => "N/A".to_string(),
    };
    let gpu_str = hw
        .gpu_util_pct
        .map(|g| format!("{:.0}%", g))
        .unwrap_or_else(|| "N/A".to_string());
    let vram_str = match (hw.game_vram_mib, hw.total_vram_used_mib, hw.total_vram_cap_mib) {
        (Some(game), Some(used), Some(cap)) => {
            format!("Game {:.0} MiB | GPU {:.0}/{:.0} MiB", game, used, cap)
        }
        (None, Some(used), Some(cap)) => format!("GPU {:.0}/{:.0} MiB", used, cap),
        (Some(game), _, _) => format!("Game {:.0} MiB", game),
        _ => "N/A".to_string(),
    };

    let row = format!(
        "t={:>4}s | FPS cur={:>5.1} avg={:>5.1} min={:>5.1} max={:>5.1} 1%low={:>5.1} | ms avg={:>4.2} p99={:>5.2} | CPU {} | RAM {} | GPU {} | VRAM {} | VSync={} {} {} {} β={:.4} γ={:.2}",
        elapsed_s,
        cur_fps,
        avg_fps,
        min_fps,
        max_fps,
        low1_fps,
        avg_ms,
        p99_ms,
        cpu_str,
        ram_str,
        gpu_str,
        vram_str,
        if vsync_on { "ON" } else { "OFF" },
        cam_str,
        hud_str,
        scene_str,
        beta,
        gamma,
    );
    if perf.history_lines.len() >= 300 {
        perf.history_lines.pop_front();
    }
    perf.history_lines.push_back(row);

    // Log compact summary to main Bevy log (`/tmp/test-space.txt`) every 5 seconds
    if perf.log_accum_s >= 5.0 {
        perf.log_accum_s = 0.0;
        let sky_tag = diag
            .as_deref()
            .map(|d| {
                if d.sky_curved {
                    format!("Curved(max_cell={})", d.star_max_cell)
                } else {
                    format!("Flat(max_cell={})", d.star_max_cell)
                }
            })
            .unwrap_or_else(|| "Unknown".to_string());
        let shd_tag = diag
            .as_deref()
            .map(|d| if d.shadows_rt { "RT" } else { "Raster" })
            .unwrap_or("Unknown");
        info!(
            "[PERF] FPS: cur={:.1} avg={:.1} min={:.1} max={:.1} 1%low={:.1} ({:.2} ms) | CPU={} | RAM={} (peak {}) | GPU={} | VRAM={} | VSync={} | Sky={} | Shd={} | γ={:.2} | {}",
            cur_fps,
            avg_fps,
            min_fps,
            max_fps,
            low1_fps,
            avg_ms,
            cpu_str,
            ram_str,
            ram_peak_str,
            gpu_str,
            vram_str,
            if vsync_on { "ON" } else { "OFF" },
            sky_tag,
            shd_tag,
            gamma,
            scene_str,
        );
    }

    // Write structured summary + rolling 1s history to `/tmp/space-perf.txt`
    let mut report = String::with_capacity(2048 + perf.history_lines.len() * 160);
    report.push_str("=== SPACE-EXPLORER PERFORMANCE & RESOURCE BENCHMARK ===\n");
    report.push_str(&format!(
        "Version: v{} | Uptime: {}s | Frames: {} | VSync: {} | HUD: {} | View: {} | Tex: {}\n",
        env!("CARGO_PKG_VERSION"),
        elapsed_s,
        perf.total_frames,
        if vsync_on { "ON" } else { "OFF" },
        hud_str,
        cam_str,
        tex_str,
    ));
    if let Some(ref gpu_name) = hw.gpu_name {
        report.push_str(&format!("GPU: {}\n", gpu_name));
    }
    report.push_str(&format!(
        "FPS:        Cur: {:>6.1} | Avg: {:>6.1} | Min: {:>6.1} | Max: {:>6.1} | 1% Low: {:>6.1}\n",
        cur_fps, avg_fps, min_fps, max_fps, low1_fps
    ));
    report.push_str(&format!(
        "Frame Time: Avg: {:>5.2} ms | Min: {:>5.2} ms | Max: {:>5.2} ms | p99: {:>5.2} ms\n",
        avg_ms, min_ms, max_ms, p99_ms
    ));
    report.push_str(&format!("Game CPU:   {}\n", cpu_str));
    report.push_str(&format!("Game RAM:   {} (Peak: {})\n", ram_str, ram_peak_str));
    report.push_str(&format!("GPU Usage:  {}\n", gpu_str));
    report.push_str(&format!("GPU VRAM:   {}\n", vram_str));
    report.push_str(&format!("Scene:      {} | β={:.6} | γ={:.2}\n", scene_str, beta, gamma));
    report.push_str("-------------------------------------------------------\n");
    report.push_str("1-SECOND HISTORY (newest at bottom):\n");
    for line in &perf.history_lines {
        report.push_str(line);
        report.push('\n');
    }

    let _ = std::fs::write(&perf.output_path, report);
}

#[cfg(not(test))]
fn spawn_resource_monitor_thread(shared: Arc<Mutex<HardwareResourceSnapshot>>) {
    let _ = std::thread::Builder::new()
        .name("perf-monitor".to_string())
        .spawn(move || {
            let pid = std::process::id();
            let cpu_cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            let mut prev_cpu_ticks = read_proc_cpu_ticks();
            let mut prev_wall = Instant::now();

            loop {
                std::thread::sleep(Duration::from_secs(1));

                let now_wall = Instant::now();
                let wall_s = now_wall.duration_since(prev_wall).as_secs_f64().max(1e-3);
                let cur_ticks = read_proc_cpu_ticks();

                let (cpu_core_pct, cpu_total_pct) = match (prev_cpu_ticks, cur_ticks) {
                    (Some((prev_t, hz)), Some((cur_t, _))) if cur_t >= prev_t && hz > 0.0 => {
                        let cpu_s = (cur_t - prev_t) as f64 / hz;
                        let core_pct = (cpu_s / wall_s) * 100.0;
                        let total_pct = core_pct / (cpu_cores as f64);
                        (Some(core_pct), Some(total_pct))
                    }
                    _ => (None, None),
                };
                prev_cpu_ticks = cur_ticks;
                prev_wall = now_wall;

                let (ram_mib, ram_peak_mib) = read_proc_ram_mib();
                let (gpu_name, gpu_util_pct, game_vram_mib, total_vram_used_mib, total_vram_cap_mib) =
                    sample_gpu_metrics(pid);

                if let Ok(mut guard) = shared.lock() {
                    guard.ram_mib = ram_mib;
                    guard.ram_peak_mib = ram_peak_mib;
                    guard.cpu_core_pct = cpu_core_pct;
                    guard.cpu_total_pct = cpu_total_pct;
                    guard.cpu_cores = cpu_cores;
                    guard.gpu_name = gpu_name;
                    guard.gpu_util_pct = gpu_util_pct;
                    guard.game_vram_mib = game_vram_mib;
                    guard.total_vram_used_mib = total_vram_used_mib;
                    guard.total_vram_cap_mib = total_vram_cap_mib;
                }
            }
        });
}

#[cfg(all(not(test), target_os = "linux"))]
fn read_proc_ram_mib() -> (Option<f64>, Option<f64>) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut rss_kib = None;
    let mut hwm_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<f64>().ok());
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<f64>().ok());
        }
    }
    (rss_kib.map(|k| k / 1024.0), hwm_kib.map(|k| k / 1024.0))
}

#[cfg(all(not(test), not(target_os = "linux")))]
fn read_proc_ram_mib() -> (Option<f64>, Option<f64>) {
    (None, None)
}

#[cfg(all(not(test), target_os = "linux"))]
fn read_proc_cpu_ticks() -> Option<(u64, f64)> {
    let text = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rparen = text.rfind(')')?;
    let fields: Vec<&str> = text[rparen + 2..].split_whitespace().collect();
    // After `comm`, field index 11 is utime (field 14 overall), 12 is stime (field 15 overall)
    let utime = fields.get(11)?.parse::<u64>().ok()?;
    let stime = fields.get(12)?.parse::<u64>().ok()?;
    // Linux USER_HZ is 100 on x86_64/arm64
    Some((utime + stime, 100.0))
}

#[cfg(all(not(test), not(target_os = "linux")))]
fn read_proc_cpu_ticks() -> Option<(u64, f64)> {
    None
}

/// Samples GPU utilization %, per-process VRAM, and total GPU VRAM (NVIDIA via `nvidia-smi`,
/// with AMD/Intel fallback via Linux DRM sysfs + `/proc/self/fdinfo`).
#[cfg(all(not(test), target_os = "linux"))]
fn sample_gpu_metrics(
    pid: u32,
) -> (Option<String>, Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    // 1. Try NVIDIA SMI (fast single query + lightweight pmon for per-PID graphics VRAM)
    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = stdout.lines().next() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 4 {
                    let name = Some(parts[0].to_string());
                    let util = parts[1].parse::<f64>().ok();
                    let used = parts[2].parse::<f64>().ok();
                    let cap = parts[3].parse::<f64>().ok();
                    let game_vram = query_nvidia_pid_vram_mib(pid);
                    return (name, util, game_vram, used, cap);
                }
            }
        }
    }

    // 2. Fallback: AMD / Intel DRM sysfs + per-process fdinfo
    let mut gpu_util = None;
    let mut vram_used = None;
    let mut vram_cap = None;
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let s = fname.to_string_lossy();
            if !s.starts_with("card") || s.contains('-') {
                continue;
            }
            let dev = entry.path().join("device");
            if gpu_util.is_none() {
                gpu_util = std::fs::read_to_string(dev.join("gpu_busy_percent"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok());
            }
            if vram_used.is_none() {
                vram_used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .map(|b| b / (1024.0 * 1024.0));
            }
            if vram_cap.is_none() {
                vram_cap = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .map(|b| b / (1024.0 * 1024.0));
            }
        }
    }
    let game_vram = read_drm_fdinfo_vram_mib();
    (None, gpu_util, game_vram, vram_used, vram_cap)
}

#[cfg(all(not(test), target_os = "linux"))]
fn query_nvidia_pid_vram_mib(pid: u32) -> Option<f64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["pmon", "-c", "1", "-s", "m"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let pid_str = pid.to_string();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut total_mib = 0.0_f64;
    let mut found = false;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        // Format: gpu pid type fb ccpm command
        if cols.len() >= 4 && cols[1] == pid_str {
            if let Ok(fb_mib) = cols[3].parse::<f64>() {
                total_mib += fb_mib;
                found = true;
            }
        }
    }
    if found {
        Some(total_mib)
    } else {
        None
    }
}

#[cfg(all(not(test), target_os = "linux"))]
fn read_drm_fdinfo_vram_mib() -> Option<f64> {
    let entries = std::fs::read_dir("/proc/self/fdinfo").ok()?;
    let mut max_kib = 0.0_f64;
    let mut found = false;
    for entry in entries.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("drm-memory-vram:") {
                let mut parts = rest.split_whitespace();
                if let Some(val) = parts.next().and_then(|s| s.parse::<f64>().ok()) {
                    let unit = parts.next().unwrap_or("KiB");
                    let kib = match unit {
                        "MiB" => val * 1024.0,
                        "GiB" => val * 1024.0 * 1024.0,
                        "B" => val / 1024.0,
                        _ => val,
                    };
                    if kib > max_kib {
                        max_kib = kib;
                        found = true;
                    }
                }
            }
        }
    }
    if found {
        Some(max_kib / 1024.0)
    } else {
        None
    }
}

#[cfg(all(not(test), not(target_os = "linux")))]
fn sample_gpu_metrics(
    _pid: u32,
) -> (Option<String>, Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    (None, None, None, None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_perf_telemetry_fps_and_one_percent_low_math() {
        let mut perf = PerfTelemetryState::default();
        // 99 frames at 300 FPS (3.333 ms) + 1 hitch frame at 50 FPS (20.0 ms)
        for _ in 0..99 {
            perf.record_frame(1.0 / 300.0);
        }
        perf.record_frame(1.0 / 50.0);

        assert_eq!(perf.total_frames, 100);
        assert!((perf.max_fps - 300.0).abs() < 0.1);
        assert!((perf.min_fps - 50.0).abs() < 0.1);

        let (low1_fps, p99_ms) = perf.compute_tail_metrics();
        assert!(
            (low1_fps - 50.0).abs() < 0.5,
            "1% low of 99x300fps + 1x50fps must be ~50 FPS, got {:.1}",
            low1_fps
        );
        assert!(
            (p99_ms - 20.0).abs() < 0.5,
            "p99 frame time must be ~20 ms, got {:.2}",
            p99_ms
        );

        perf.reset_fps_stats();
        assert_eq!(perf.total_frames, 0);
        assert_eq!(perf.compute_tail_metrics(), (0.0, 0.0));
    }

    #[test]
    fn test_classify_bottleneck_categories() {
        assert_eq!(classify_bottleneck(Some(100.0), Some(32.0), Some(2.0)), "GPU-bound");
        assert_eq!(classify_bottleneck(Some(45.0), Some(98.0), Some(6.2)), "CPU-bound");
        assert_eq!(classify_bottleneck(Some(95.0), Some(96.0), Some(50.0)), "GPU+CPU-bound");
        assert_eq!(classify_bottleneck(Some(40.0), Some(25.0), Some(1.5)), "Stall/Sync");
        assert_eq!(classify_bottleneck(None, None, None), "Unknown");
    }
}

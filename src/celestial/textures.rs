use bevy::prelude::*;
use bevy::render::renderer::RenderAdapterInfo;
use crate::coords::UniversalPosition;
use crate::flight::Shuttle;

use super::NavTarget;

/// Planet texture paths relative to assets folder
pub const PLANET_TEXTURE_PATHS: [&str; 43] = [
    "textures/planets/sun.jpg",
    "textures/planets/earth_day.jpg",
    "textures/planets/earth_night.jpg",
    "textures/planets/earth_clouds.jpg",
    "textures/planets/earth_surface.jpg",
    "textures/planets/moon.jpg",
    "textures/planets/mars.jpg",
    "textures/planets/jupiter.jpg",
    "textures/planets/saturn.jpg",
    "textures/planets/saturn_ring_alpha.png",
    "textures/planets/mercury.jpg",
    "textures/planets/venus.jpg",
    "textures/planets/uranus.jpg",
    "textures/planets/neptune.jpg",
    "textures/planets/io.jpg",
    "textures/planets/europa.jpg",
    "textures/planets/ganymede.jpg",
    "textures/planets/callisto.jpg",
    "textures/planets/mimas.jpg",
    "textures/planets/methone.jpg",
    "textures/planets/enceladus.jpg",
    "textures/planets/dione.jpg",
    "textures/planets/rhea.jpg",
    "textures/planets/titan.jpg",
    "textures/planets/iapetus.jpg",
    "textures/planets/miranda.jpg",
    "textures/planets/ariel.jpg",
    "textures/planets/umbriel.jpg",
    "textures/planets/titania.jpg",
    "textures/planets/oberon.jpg",
    "textures/planets/proteus.jpg",
    "textures/planets/triton.jpg",
    "textures/planets/nereid.jpg",
    // Dwarf Planets & Asteroid Belt
    "textures/planets/ceres.jpg",
    "textures/planets/pluto.jpg",
    "textures/planets/charon.jpg",
    "textures/planets/haumea.jpg",
    "textures/planets/makemake.jpg",
    "textures/planets/eris.jpg",
    "textures/planets/gonggong.jpg",
    "textures/planets/sedna.jpg",
    "textures/planets/farfarout.jpg",
    "textures/planets/planet9.jpg",
];

/// Level of detail tier for celestial body surface textures
#[derive(Debug, Clone, Copy, PartialEq, Eq, Reflect)]
pub enum PlanetLodTier {
    HighRes,
    LowRes,
}

/// Component marking a celestial body whose surface texture can be dynamically streamed
/// between high-resolution (8K/4K) and lightweight distance LOD (2K).
#[derive(Component, Debug, Clone)]
pub struct BodyTextureStreamable {
    pub texture_path: std::borrow::Cow<'static, str>,
    pub current_tier: PlanetLodTier,
}

/// Resource managing dynamic distance-based planetary texture streaming / LOD.
/// Keeps distant bodies at lightweight 2K resolution (~11MB in VRAM instead of 179MB),
/// and automatically promotes nearby or targeted bodies to 8K/4K in the background without frame stutters.
#[derive(Resource, Debug, Clone)]
pub struct DynamicTextureStreamingConfig {
    pub enabled: bool,
    pub reload_pending: Option<std::borrow::Cow<'static, str>>,
    pub pending_timer: f32,
    pub check_timer: Timer,
    pub low_res_dimension: u32,
    /// Staggered queue of auxiliary high-res maps (e.g. Terra night/surface/clouds) restored 1 per tick
    /// from CPU RAM cache to avoid uploading ~580 MB to Vulkan in a single hitch frame.
    pub pending_ram_aux: std::collections::VecDeque<std::borrow::Cow<'static, str>>,
    pub aux_restore_timer: Timer,
}

impl Default for DynamicTextureStreamingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            reload_pending: None,
            pending_timer: 0.0,
            check_timer: Timer::from_seconds(0.5, TimerMode::Repeating),
            low_res_dimension: 2048,
            pending_ram_aux: std::collections::VecDeque::new(),
            aux_restore_timer: Timer::from_seconds(0.10, TimerMode::Repeating),
        }
    }
}

/// Dynamic GPU-driven texture quality and resolution cap configuration.
/// Probes GPU adapter, hardware `max_texture_dimension_2d`, and VRAM at startup BEFORE textures hit the GPU:
/// - High-VRAM Discrete GPUs (>=8GB VRAM, >=16384px limit): unlocks 16K Extreme skins (16384px cap).
/// - Standard Discrete GPUs (4-6GB VRAM or 8192px limit): runs 8K Ultra skins (8192px cap).
/// - Low-VRAM (<4GB) or Integrated GPUs: automatically downscales to 4K (4096px) or 2K (2048px) safely.
/// - Switchable at runtime via hotkey [F12] (never exceeding hardware `max_texture_dimension_2d`).
#[derive(Resource, Debug, Clone)]
pub struct TextureQualityConfig {
    pub gpu_name: String,
    pub is_discrete_gpu: bool,
    pub hardware_max_texture_dimension: u32,
    pub detected_vram_gb: Option<f32>,
    pub max_texture_dimension: u32,
    pub quality_label: &'static str,
    pub detected: bool,
}

impl Default for TextureQualityConfig {
    fn default() -> Self {
        Self {
            gpu_name: "Detecting Hardware...".to_string(),
            is_discrete_gpu: true,
            hardware_max_texture_dimension: 8192,
            detected_vram_gb: None,
            max_texture_dimension: 8192,
            quality_label: "8K Ultra (Native Resolution)",
            detected: false,
        }
    }
}

impl TextureQualityConfig {
    pub fn cycle_quality(&mut self) -> &'static str {
        match self.max_texture_dimension {
            16384 => {
                self.max_texture_dimension = 8192;
                self.quality_label = "8K Ultra (Native Resolution)";
            }
            8192 => {
                self.max_texture_dimension = 4096;
                self.quality_label = "4K High (~600MB VRAM Profile)";
            }
            4096 => {
                self.max_texture_dimension = 2048;
                self.quality_label = "2K Performance (~350MB VRAM Profile)";
            }
            _ => {
                if self.hardware_max_texture_dimension >= 16384 {
                    self.max_texture_dimension = 16384;
                    self.quality_label = "16K Extreme (Ultra-HD Terrain & City Lights)";
                } else {
                    self.max_texture_dimension = 8192;
                    self.quality_label = "8K Ultra (Native Resolution)";
                }
            }
        }
        self.quality_label
    }
}

/// Detects dedicated GPU VRAM in GiB where exposed by the OS/driver (zero extra crate dependencies).
/// - Linux NVIDIA discrete: queries `nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits`.
/// - Linux AMD/Intel DRM: reads `/sys/class/drm/card*/device/mem_info_vram_total`.
/// - Other platforms/drivers: returns `None` so `choose_initial_texture_cap` applies safe heuristics.
pub fn detect_gpu_vram_gb(adapter_name: &str, is_discrete: bool) -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let lower = adapter_name.to_ascii_lowercase();
        if is_discrete && lower.contains("nvidia") {
            if let Ok(output) = std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
                .output()
            {
                if output.status.success() {
                    if let Ok(text) = String::from_utf8(output.stdout) {
                        let max_mib = text
                            .lines()
                            .filter_map(|line| line.trim().parse::<f32>().ok())
                            .fold(0.0_f32, f32::max);
                        if max_mib > 0.0 {
                            return Some(max_mib / 1024.0);
                        }
                    }
                }
            }
        }

        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            let mut best_bytes: u64 = 0;
            for entry in entries.flatten() {
                let p = entry.path().join("device/mem_info_vram_total");
                if let Ok(raw) = std::fs::read_to_string(p) {
                    if let Ok(bytes) = raw.trim().parse::<u64>() {
                        if bytes > best_bytes {
                            best_bytes = bytes;
                        }
                    }
                }
            }
            if best_bytes > 0 {
                let gb = (best_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) as f32;
                // Avoid reporting an iGPU's 512 MB carve-out as a discrete GPU's VRAM on hybrid laptops
                if !is_discrete || gb >= 1.5 {
                    return Some(gb);
                }
            }
        }
    }
    let _ = (adapter_name, is_discrete);
    None
}

/// Returns true if a discrete GPU model name is a known <=4GB VRAM card that should not auto-enable 16K.
fn is_low_vram_discrete_name(gpu_name: &str) -> bool {
    let lower = gpu_name.to_ascii_lowercase();
    for needle in [
        "gt 1030", "gtx 1050", "gtx 1650", "gtx 950", "gtx 960", "mx1", "mx2", "mx3", "mx4",
        "mx5", "rtx 2050", "rx 550", "rx 560", "rx 6400", "rx 6500", "arc a3",
    ] {
        if lower.contains(needle) {
            return true;
        }
    }
    false
}

/// Selects the safest maximum initial texture resolution given GPU capabilities, VRAM, and system RAM.
/// Guarantees the returned dimension NEVER exceeds `hw_max_dim` (preventing wgpu texture limit panics).
pub fn choose_initial_texture_cap(
    is_discrete: bool,
    hw_max_dim: u32,
    vram_gb: Option<f32>,
    ram_gb: f32,
    gpu_name: &str,
) -> (u32, &'static str) {
    let safe_hw = hw_max_dim.max(2048);

    if !is_discrete {
        if ram_gb < 10.0 || vram_gb.is_some_and(|v| v < 1.5) {
            return (2048_u32.min(safe_hw), "2K Performance (Low-Memory Integrated GPU)");
        }
        return (4096_u32.min(safe_hw), "4K Optimized (Integrated GPU / Power-Saver Detected)");
    }

    if let Some(vram) = vram_gb {
        if vram >= 7.5 && safe_hw >= 16384 && ram_gb >= 14.0 {
            (16384, "16K Extreme (Discrete GPU >=8GB VRAM)")
        } else if vram >= 3.8 && safe_hw >= 8192 {
            (8192, "8K Ultra (Discrete GPU Detected)")
        } else {
            (4096_u32.min(safe_hw), "4K High (<4GB VRAM Safe Profile)")
        }
    } else if safe_hw >= 16384 && ram_gb >= 15.0 && !is_low_vram_discrete_name(gpu_name) {
        (16384, "16K Extreme (High-Tier Discrete GPU)")
    } else if safe_hw >= 8192 {
        (8192, "8K Ultra (Discrete GPU Detected)")
    } else {
        (4096_u32.min(safe_hw), "4K High (Hardware Texture Limit)")
    }
}

/// Detects total system physical memory in Gigabytes.
/// Uses `/proc/meminfo` on Linux, and `GlobalMemoryStatusEx` on Windows (zero extra dependencies).
pub fn detect_system_ram_gb() -> f32 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if line.starts_with("MemTotal:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<f32>() {
                            return kb / (1024.0 * 1024.0);
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(stat: *mut MemoryStatusEx) -> i32;
        }
        let mut stat = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut stat) } != 0 {
            return (stat.total_phys as f32) / (1024.0 * 1024.0 * 1024.0);
        }
    }

    16.0 // Conservative default fallback
}

/// High-performance in-memory CPU texture pyramid cache.
/// Automatically enabled on systems with ample RAM (>= 24 GB) to eliminate disk I/O and CPU mip generation
/// when re-approaching celestial bodies. Automatically disabled on lower-spec hardware (< 24 GB RAM)
/// to strictly protect system memory.
#[derive(Resource, Debug, Clone)]
pub struct PlanetTextureRamCache {
    pub enabled: bool,
    pub total_ram_gb: f32,
    pub cached_pyramids: std::collections::HashMap<String, (Vec<u8>, u32, u32, u32)>,
}

impl Default for PlanetTextureRamCache {
    fn default() -> Self {
        let total_ram_gb = detect_system_ram_gb();
        let enabled = total_ram_gb >= 24.0;
        Self {
            enabled,
            total_ram_gb,
            cached_pyramids: std::collections::HashMap::new(),
        }
    }
}

/// Calculates the physical radius-dependent promotion and demotion distances (in meters)
/// based on the celestial body's physical radius.
/// Objects promote when approaching within 300x physical radius and demote past 600x physical radius.
pub fn calculate_streaming_distances(radius_m: f64) -> (f64, f64) {
    let r = radius_m.max(1_000.0);
    (r * 300.0, r * 600.0)
}

/// Resolves the optimal texture path for a celestial body.
/// Automatically detects if a modern GPU block-compressed texture (`.ktx2` with BC7)
/// exists in `assets/textures/planets/`. If so, loads the ultra-fast ~44MB BC7 file;
/// otherwise, transparently falls back to `.jpg` or `.png`.
pub fn resolve_planet_texture_path(stem: &str) -> std::borrow::Cow<'static, str> {
    let ktx2_rel = format!("textures/planets/{}.ktx2", stem);
    let ktx2_full = format!("assets/{}", ktx2_rel);
    if std::path::Path::new(&ktx2_full).exists() {
        ktx2_rel.into()
    } else if stem.contains("ring") {
        format!("textures/planets/{}.png", stem).into()
    } else {
        format!("textures/planets/{}.jpg", stem).into()
    }
}

/// Downscales an uncompressed 2D image buffer by 2x in both dimensions using box-filter averaging.
/// Preserves color fidelity, alpha channels, and adjusts texture_descriptor dimensions.
pub fn downscale_image_half(image: &mut Image) -> bool {
    let old_w = image.texture_descriptor.size.width as usize;
    let old_h = image.texture_descriptor.size.height as usize;
    if old_w < 2 || old_h < 2 {
        return false;
    }
    let total_pixels = old_w * old_h;
    if total_pixels == 0 {
        return false;
    }

    // If mipmaps were previously generated and appended, truncate image buffer to base mip level
    if image.texture_descriptor.mip_level_count > 1 || image.data.len() > total_pixels * 4 {
        image.data.truncate(total_pixels * 4);
        image.texture_descriptor.mip_level_count = 1;
    }

    if image.data.len() % total_pixels != 0 {
        return false;
    }
    let bpp = image.data.len() / total_pixels;
    if bpp == 0 {
        return false;
    }

    let new_w = old_w / 2;
    let new_h = old_h / 2;
    let new_len = new_w * new_h * bpp;
    let mut new_data = vec![0u8; new_len];

    let row_stride = old_w * bpp;
    let new_stride = new_w * bpp;

    let task_pool = bevy::tasks::ComputeTaskPool::try_get();
    if new_h >= 512 && task_pool.is_some() {
        let pool = task_pool.unwrap();
        let rows_per_chunk = 64;
        let bytes_per_chunk = rows_per_chunk * new_stride;
        let src_data = &image.data[..];

        pool.scope(|scope| {
            for (chunk_idx, dst_chunk) in new_data.chunks_mut(bytes_per_chunk).enumerate() {
                let y_start = chunk_idx * rows_per_chunk;
                let chunk_h = dst_chunk.len() / new_stride;

                scope.spawn(async move {
                    for cy in 0..chunk_h {
                        let y = y_start + cy;
                        let y0 = y * 2;
                        let y1 = y0 + 1;
                        let row0_start = y0 * row_stride;
                        let row1_start = y1 * row_stride;
                        let new_row_start = cy * new_stride;

                        for x in 0..new_w {
                            let x0 = x * 2;
                            let x1 = x0 + 1;

                            let idx00 = row0_start + x0 * bpp;
                            let idx01 = row0_start + x1 * bpp;
                            let idx10 = row1_start + x0 * bpp;
                            let idx11 = row1_start + x1 * bpp;
                            let dst_idx = new_row_start + x * bpp;

                            for c in 0..bpp {
                                let s00 = src_data[idx00 + c] as u32;
                                let s01 = src_data[idx01 + c] as u32;
                                let s10 = src_data[idx10 + c] as u32;
                                let s11 = src_data[idx11 + c] as u32;
                                dst_chunk[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                            }
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..new_h {
            let y0 = y * 2;
            let y1 = y0 + 1;
            let row0_start = y0 * row_stride;
            let row1_start = y1 * row_stride;
            let new_row_start = y * new_stride;

            for x in 0..new_w {
                let x0 = x * 2;
                let x1 = x0 + 1;

                let idx00 = row0_start + x0 * bpp;
                let idx01 = row0_start + x1 * bpp;
                let idx10 = row1_start + x0 * bpp;
                let idx11 = row1_start + x1 * bpp;
                let dst_idx = new_row_start + x * bpp;

                for c in 0..bpp {
                    let s00 = image.data[idx00 + c] as u32;
                    let s01 = image.data[idx01 + c] as u32;
                    let s10 = image.data[idx10 + c] as u32;
                    let s11 = image.data[idx11 + c] as u32;
                    new_data[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                }
            }
        }
    }

    image.texture_descriptor.size.width = new_w as u32;
    image.texture_descriptor.size.height = new_h as u32;
    image.data = new_data;
    true
}

/// Demotes an image buffer down to a specified maximum dimension cap (e.g. 4096, 2048, 1024).
/// Directly slices the pre-computed mip levels from the existing mip pyramid in ~0.05 ms.
/// Supports both native GPU block-compressed BC7 (`TextureFormat::Bc7RgbaUnorm` / `Bc7RgbaUnormSrgb`)
/// and uncompressed RGBA8 textures with zero CPU re-compression overhead.
pub fn demote_image_to_cap(image: &mut Image, target_dim: u32) -> bool {
    let w = image.texture_descriptor.size.width;
    let h = image.texture_descriptor.size.height;
    let mips = image.texture_descriptor.mip_level_count;

    let target_w = target_dim;
    let target_h = (target_dim / 2).max(1);

    if w <= target_w && h <= target_h {
        return true;
    }

    // Fast-path: Slicing pre-computed mip level directly from the existing mip pyramid
    if mips > 1 {
        let is_bc7 = matches!(
            image.texture_descriptor.format,
            bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
            | bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
        );

        let mut skip_bytes = 0usize;
        let mut levels_skipped = 0u32;
        let mut cur_w = w;
        let mut cur_h = h;

        while (cur_w > target_w || cur_h > target_h) && levels_skipped < mips {
            let next_w = (cur_w / 2).max(1);
            let next_h = (cur_h / 2).max(1);

            // In GPU block compression (BC7), base mip level dimensions MUST be multiples of 4 (block size)
            if is_bc7 && (next_w % 4 != 0 || next_h % 4 != 0) {
                break;
            }

            let level_bytes = if is_bc7 {
                // In BC7, each 4x4 texel block is 16 bytes (1 byte per texel)
                let blocks_x = ((cur_w + 3) / 4) as usize;
                let blocks_y = ((cur_h + 3) / 4) as usize;
                blocks_x * blocks_y * 16
            } else {
                (cur_w * cur_h * 4) as usize
            };
            skip_bytes += level_bytes;
            levels_skipped += 1;
            cur_w = next_w;
            cur_h = next_h;
        }

        if levels_skipped > 0 && levels_skipped < mips && image.data.len() > skip_bytes {
            image.data.drain(..skip_bytes);
            image.data.shrink_to_fit();
            image.texture_descriptor.size.width = cur_w;
            image.texture_descriptor.size.height = cur_h;
            image.texture_descriptor.mip_level_count = mips - levels_skipped;
            return true;
        }
    }

    // Fallback if mips were not yet generated: box-filter downscale
    let mut scaled = false;
    while image.texture_descriptor.size.width > target_w || image.texture_descriptor.size.height > target_h {
        if !downscale_image_half(image) {
            break;
        }
        scaled = true;
    }
    if scaled {
        image.texture_descriptor.mip_level_count = 1;
        generate_planet_mipmaps_and_sampler(image, false);
    }
    scaled
}

/// Slices an existing 8K or 4K mip pyramid directly down to 2K LOD (~2.8MB VRAM for BC7, ~11MB for RGBA8).
/// Avoids all CPU downscaling and all mipmap generation.
pub fn demote_image_to_2k(image: &mut Image) -> bool {
    demote_image_to_cap(image, 2048)
}

/// Returns true if an asset corresponds to one of the authentic high-resolution planetary texture maps.
pub fn is_planet_texture_asset(asset_server: &AssetServer, id: AssetId<Image>) -> bool {
    if let Some(path) = asset_server.get_path(id) {
        if let Some(path_str) = path.path().to_str() {
            return PLANET_TEXTURE_PATHS.iter().any(|p| {
                let stem = p.trim_end_matches(".jpg").trim_end_matches(".png");
                path_str.contains(stem)
            });
        }
    }
    false
}

/// Generates a full mipmap pyramid down to 1x1 for a planet texture (RGBA8 format),
/// and configures its sampler with 16x anisotropic filtering, repeat/clamp addressing, and linear trilinear filtering.
pub fn generate_planet_mipmaps_and_sampler(image: &mut Image, is_ring: bool) -> bool {
    // If mipmaps were already generated and configured, do not redo CPU computation
    if image.texture_descriptor.mip_level_count > 1 {
        return false;
    }

    let base_w = image.texture_descriptor.size.width as usize;
    let base_h = image.texture_descriptor.size.height as usize;
    if base_w < 2 || base_h < 2 {
        return false;
    }
    let base_pixels = base_w * base_h;
    if base_pixels == 0 {
        return false;
    }

    let bpp = 4;
    let base_len = base_pixels * bpp;
    if image.data.len() < base_len {
        return false;
    }

    // Truncate to base level data in case mipmaps were previously generated
    image.data.truncate(base_len);

    let max_dim = base_w.max(base_h);
    let num_levels = (32 - (max_dim as u32).leading_zeros()) as u32;

    // Calculate total buffer size needed for base level + all mip levels
    let mut total_bytes = base_len;
    let mut mw = base_w;
    let mut mh = base_h;
    for _ in 1..num_levels {
        mw = (mw / 2).max(1);
        mh = (mh / 2).max(1);
        total_bytes += mw * mh * 4;
    }

    // Single pre-allocation: eliminates repeated heap reallocations and memcpys
    image.data.resize(total_bytes, 0);

    let mut prev_offset = 0;
    let mut prev_w = base_w;
    let mut prev_h = base_h;
    let mut cur_offset = base_len;

    let task_pool = bevy::tasks::ComputeTaskPool::try_get();

    for _level in 1..num_levels {
        let cur_w = (prev_w / 2).max(1);
        let cur_h = (prev_h / 2).max(1);
        let prev_stride = prev_w * 4;
        let cur_stride = cur_w * 4;
        let cur_len = cur_w * cur_h * 4;

        let (prev_slice, rest) = image.data.split_at_mut(cur_offset);
        let prev_data = &prev_slice[prev_offset..prev_offset + prev_h * prev_stride];
        let cur_data = &mut rest[..cur_len];

        if cur_h >= 512 && task_pool.is_some() {
            let pool = task_pool.unwrap();
            let rows_per_chunk = 64;
            let bytes_per_chunk = rows_per_chunk * cur_stride;

            pool.scope(|scope| {
                for (chunk_idx, dst_chunk) in cur_data.chunks_mut(bytes_per_chunk).enumerate() {
                    let y_start = chunk_idx * rows_per_chunk;
                    let chunk_h = dst_chunk.len() / cur_stride;

                    scope.spawn(async move {
                        for cy in 0..chunk_h {
                            let y = y_start + cy;
                            let y0 = y * 2;
                            let y1 = if prev_h > 1 { (y0 + 1).min(prev_h - 1) } else { 0 };
                            let prev_row0 = y0 * prev_stride;
                            let prev_row1 = y1 * prev_stride;
                            let cur_row = cy * cur_stride;

                            for x in 0..cur_w {
                                let x0 = x * 2;
                                let x1 = if prev_w > 1 { (x0 + 1).min(prev_w - 1) } else { 0 };

                                let idx00 = prev_row0 + x0 * 4;
                                let idx01 = prev_row0 + x1 * 4;
                                let idx10 = prev_row1 + x0 * 4;
                                let idx11 = prev_row1 + x1 * 4;
                                let dst_idx = cur_row + x * 4;

                                for c in 0..4 {
                                    let s00 = prev_data[idx00 + c] as u32;
                                    let s01 = prev_data[idx01 + c] as u32;
                                    let s10 = prev_data[idx10 + c] as u32;
                                    let s11 = prev_data[idx11 + c] as u32;
                                    dst_chunk[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                                }
                            }
                        }
                    });
                }
            });
        } else {
            for y in 0..cur_h {
                let y0 = y * 2;
                let y1 = if prev_h > 1 { (y0 + 1).min(prev_h - 1) } else { 0 };
                let prev_row0 = y0 * prev_stride;
                let prev_row1 = y1 * prev_stride;
                let cur_row = y * cur_stride;

                for x in 0..cur_w {
                    let x0 = x * 2;
                    let x1 = if prev_w > 1 { (x0 + 1).min(prev_w - 1) } else { 0 };

                    let idx00 = prev_row0 + x0 * 4;
                    let idx01 = prev_row0 + x1 * 4;
                    let idx10 = prev_row1 + x0 * 4;
                    let idx11 = prev_row1 + x1 * 4;
                    let dst_idx = cur_row + x * 4;

                    for c in 0..4 {
                        let s00 = prev_data[idx00 + c] as u32;
                        let s01 = prev_data[idx01 + c] as u32;
                        let s10 = prev_data[idx10 + c] as u32;
                        let s11 = prev_data[idx11 + c] as u32;
                        cur_data[dst_idx + c] = ((s00 + s01 + s10 + s11 + 2) / 4) as u8;
                    }
                }
            }
        }

        prev_offset = cur_offset;
        cur_offset += cur_len;
        prev_w = cur_w;
        prev_h = cur_h;
    }

    image.texture_descriptor.mip_level_count = num_levels;

    // Configure 16x anisotropic trilinear filtering and proper texture addressing
    use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: f32::MAX,
        anisotropy_clamp: 16,
        address_mode_u: if is_ring { ImageAddressMode::ClampToEdge } else { ImageAddressMode::Repeat },
        address_mode_v: ImageAddressMode::ClampToEdge,
        ..default()
    });

    true
}

/// Selects an optimal `Bloom::max_mip_dimension` for the detected GPU hardware:
/// - Discrete GPUs with >= 4 GiB VRAM (or unknown discrete VRAM): `1024` (~half-res mip 0 on
///   1080p/1200p/1440p displays so bright aberrated pinpoint stars produce smooth circular halos
///   instead of coarse square tent-filter blocks).
/// - Integrated GPUs, software adapters, or low-VRAM (< 4 GiB) cards: `512` (~1.5 MB VRAM, 4x
///   lower HDR bloom bandwidth while avoiding 24px blocky star squares).
#[inline]
pub fn choose_bloom_max_mip_dimension(is_discrete: bool, vram_gb: Option<f32>) -> u32 {
    if !is_discrete || vram_gb.is_some_and(|v| v < 4.0) {
        512
    } else {
        1024
    }
}

/// Selects an optimal `DirectionalLightShadowMap::size` for the detected GPU hardware:
/// - High-VRAM Discrete GPUs (`>= 6 GiB` VRAM and `>= 4096px` texture limit): `4096` (crisp
///   millimeter-scale self-shadows across the 168 m Federal Corvette even under optical zoom).
/// - Standard Discrete GPUs (`< 6 GiB`), Integrated GPUs, or software adapters: `2048` (4x lower
///   shadow-map VRAM & fillrate cost for smooth playability on low-VRAM systems).
#[inline]
pub fn choose_directional_shadow_map_size(
    is_discrete: bool,
    vram_gb: Option<f32>,
    hw_max_dim: u32,
) -> usize {
    if is_discrete && hw_max_dim >= 4096 && vram_gb.is_some_and(|v| v >= 6.0) {
        4096
    } else {
        2048
    }
}

/// Queries the rendering backend for the primary GPU adapter, hardware `max_texture_dimension_2d`,
/// and dedicated VRAM BEFORE planet textures are uploaded to the GPU:
/// - High-VRAM Discrete GPUs (>=8GB VRAM, >=16384px limit): unlocks 16K Extreme (`16384px`).
/// - Standard Discrete GPUs (4-6GB VRAM or 8192px limit): runs 8K Ultra (`8192px`).
/// - Low-VRAM (<4GB) or Integrated GPUs: safely caps to 4K (`4096px`) or 2K (`2048px`) and lowers
///   `Bloom::max_mip_dimension` to `256` to reduce HDR post-processing memory bandwidth.
pub fn gpu_texture_quality_init_system(
    adapter_info: Option<Res<RenderAdapterInfo>>,
    render_device: Option<Res<bevy::render::renderer::RenderDevice>>,
    mut config: ResMut<TextureQualityConfig>,
    ram_cache: Res<PlanetTextureRamCache>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut bloom_query: Query<&mut bevy::core_pipeline::bloom::Bloom>,
    mut shadow_map: Option<ResMut<bevy::pbr::DirectionalLightShadowMap>>,
    mut ship_shadows: Option<ResMut<crate::world::ShipShadowSettings>>,
) {
    if config.detected {
        return;
    }

    if let Some(adapter) = adapter_info {
        let name = adapter.0.name.clone();
        let device_type_str = format!("{:?}", adapter.0.device_type);
        let is_discrete = device_type_str == "DiscreteGpu";
        let hw_max_dim = render_device
            .as_ref()
            .map(|rd| rd.limits().max_texture_dimension_2d)
            .unwrap_or(8192);
        let vram_gb = detect_gpu_vram_gb(&name, is_discrete);
        let (max_dim, label) = choose_initial_texture_cap(
            is_discrete,
            hw_max_dim,
            vram_gb,
            ram_cache.total_ram_gb,
            &name,
        );

        config.gpu_name = name;
        config.is_discrete_gpu = is_discrete;
        config.hardware_max_texture_dimension = hw_max_dim;
        config.detected_vram_gb = vram_gb;
        config.max_texture_dimension = max_dim;
        config.quality_label = label;
        config.detected = true;

        let bloom_mip = choose_bloom_max_mip_dimension(is_discrete, vram_gb);
        for mut bloom in bloom_query.iter_mut() {
            if bloom.max_mip_dimension != bloom_mip {
                bloom.max_mip_dimension = bloom_mip;
            }
        }

        let shadow_size = choose_directional_shadow_map_size(is_discrete, vram_gb, hw_max_dim);
        if let Some(ref mut sm) = shadow_map {
            if sm.size != shadow_size {
                sm.size = shadow_size;
            }
        }
        // Auto-enable per-pixel software-BVH Ray-Traced Ship Self-Shadows on discrete GPUs
        // (~13.7 MB VRAM, zero sawtooth at any zoom); integrated / low-VRAM GPUs default to
        // lightweight 2048px raster shadow cascades (user-toggleable anytime in [F9] Settings).
        let rt_ship_default = is_discrete;
        if let Some(ref mut ss) = ship_shadows {
            if !ss.auto_configured {
                ss.raytraced_shadows = rt_ship_default;
                ss.auto_configured = true;
            }
        }

        let vram_desc = match vram_gb {
            Some(v) => format!("{:.1} GiB", v),
            None => "Unknown (using safe heuristic)".to_string(),
        };

        info!(
            "[TextureQuality] Adapter: '{}' ({}) | HW Max Tex: {}px | VRAM: {} -> Texture Cap: {}px ({}) | Ship Shadows: {} | Shadow Map: {}px | Bloom Mip: {}px | System RAM: {:.1} GiB -> In-Memory CPU Cache: {}",
            config.gpu_name,
            device_type_str,
            config.hardware_max_texture_dimension,
            vram_desc,
            config.max_texture_dimension,
            config.quality_label,
            if rt_ship_default { "Ray-Traced BVH" } else { "Raster Cascades" },
            shadow_size,
            bloom_mip,
            ram_cache.total_ram_gb,
            if ram_cache.enabled {
                "ENABLED (>=24GB Profile: Zero Disk I/O & Zero CPU MipsGen on re-approach)"
            } else {
                "DISABLED (<24GB Profile: Conserving RAM for lightweight systems)"
            }
        );

        // Downscale any already-loaded planet textures that exceed the detected hardware/VRAM cap
        for (id, image) in images.iter_mut() {
            if !is_planet_texture_asset(&asset_server, id) {
                continue;
            }
            let w = image.texture_descriptor.size.width;
            let h = image.texture_descriptor.size.height;
            if w > config.max_texture_dimension || h > config.max_texture_dimension {
                let is_bc7 = matches!(
                    image.texture_descriptor.format,
                    bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
                    | bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
                );
                if is_bc7 {
                    demote_image_to_cap(image, config.max_texture_dimension);
                } else {
                    while image.texture_descriptor.size.width > config.max_texture_dimension
                        || image.texture_descriptor.size.height > config.max_texture_dimension
                    {
                        if !downscale_image_half(image) {
                            break;
                        }
                    }
                    let path_str = asset_server.get_path(id).map(|p| p.path().to_string_lossy().to_string()).unwrap_or_default();
                    let is_ring = path_str.contains("ring");
                    generate_planet_mipmaps_and_sampler(image, is_ring);
                }
                info!(
                    "[TextureQuality] Post-probe downscaled asset {:?} to {}x{} (Mips: {})",
                    id, image.texture_descriptor.size.width, image.texture_descriptor.size.height, image.texture_descriptor.mip_level_count
                );
            }
        }
    }
}

/// Forces non-color data textures (such as `earth_surface.ktx2`, which packs linear normal XY + ocean mask)
/// to use linear `Unorm` GPU formats instead of `UnormSrgb`.
/// Without this, Bevy 0.15's default `is_srgb: true` KTX2 transcoding decodes flat normal `(0.5, 0.5)` as
/// `(0.21, 0.21)`, tilting every flat continent by 56° toward the North-West and darkening sunlit land.
pub(crate) fn ensure_linear_data_texture_format(path_str: &str, image: &mut Image) {
    if !path_str.contains("earth_surface") {
        return;
    }
    use bevy::render::render_resource::TextureFormat;
    image.texture_descriptor.format = match image.texture_descriptor.format {
        TextureFormat::Bc7RgbaUnormSrgb => TextureFormat::Bc7RgbaUnorm,
        TextureFormat::Rgba8UnormSrgb => TextureFormat::Rgba8Unorm,
        other => other,
    };
}

/// Returns auxiliary texture stems that share proximity streaming LOD with a primary planet map.
/// Terra's 16K night city lights, 16K terrain normal/ocean map, and 8K cloud deck stream in lockstep
/// with `earth_day`, reclaiming ~400 MB VRAM when leaving Terra and restoring cleanly on approach.
fn auxiliary_texture_stems_for(primary_path: &str) -> &'static [&'static str] {
    if primary_path.contains("earth_day") {
        &["earth_night", "earth_clouds", "earth_surface"]
    } else {
        &[]
    }
}

/// Listens for newly loaded texture images and downscales them if they exceed the hardware cap or distance LOD,
/// then generates the full mipmap pyramid and 16x anisotropic trilinear sampler.
pub fn texture_quality_scaling_system(
    config: Res<TextureQualityConfig>,
    mut streaming: ResMut<DynamicTextureStreamingConfig>,
    mut ram_cache: ResMut<PlanetTextureRamCache>,
    mut events: EventReader<AssetEvent<Image>>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut streamable_query: Query<&mut BodyTextureStreamable>,
    mut fps_tracker: Option<ResMut<crate::flight::FpsTracker>>,
) {
    for event in events.read() {
        let image_id = match event {
            AssetEvent::LoadedWithDependencies { id } => *id,
            _ => continue,
        };

        if !is_planet_texture_asset(&asset_server, image_id) {
            continue;
        }

        let path_str = asset_server
            .get_path(image_id)
            .map(|p| p.path().to_string_lossy().to_string())
            .unwrap_or_default();

        if let Some(image) = images.get_mut(image_id) {
            ensure_linear_data_texture_format(&path_str, image);
            let is_bc7 = matches!(
                image.texture_descriptor.format,
                bevy::render::render_resource::TextureFormat::Bc7RgbaUnorm
                | bevy::render::render_resource::TextureFormat::Bc7RgbaUnormSrgb
            );

            // If this asset was pending promotion, clear the pending state
            // and update its streamable component tier to HighRes
            let was_pending = streaming
                .reload_pending
                .as_ref()
                .map(|p| path_str.ends_with(p.as_ref()))
                .unwrap_or(false);

            let is_terra_aux = path_str.contains("earth_night")
                || path_str.contains("earth_clouds")
                || path_str.contains("earth_surface");
            let terra_reload_pending = is_terra_aux
                && streaming
                    .reload_pending
                    .as_ref()
                    .map(|p| p.contains("earth_day"))
                    .unwrap_or(false);

            if was_pending {
                streaming.reload_pending = None;
                streaming.pending_timer = 0.0;
                for mut streamable in streamable_query.iter_mut() {
                    if path_str.ends_with(streamable.texture_path.as_ref()) {
                        streamable.current_tier = PlanetLodTier::HighRes;
                    }
                }
            }

            // For pre-compressed BC7 KTX2 textures (which already have full mips pre-generated by toktx):
            if is_bc7 {
                let is_ring = path_str.contains("ring");
                use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
                image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                    mag_filter: ImageFilterMode::Linear,
                    min_filter: ImageFilterMode::Linear,
                    mipmap_filter: ImageFilterMode::Linear,
                    lod_min_clamp: 0.0,
                    lod_max_clamp: f32::MAX,
                    anisotropy_clamp: 16,
                    address_mode_u: if is_ring { ImageAddressMode::ClampToEdge } else { ImageAddressMode::Repeat },
                    address_mode_v: ImageAddressMode::ClampToEdge,
                    ..default()
                });

                // Never exceed the GPU's hardware max texture dimension even in CPU RAM cache,
                // so 8K-max GPUs neither upload nor waste RAM storing 16K base mip levels.
                if !is_ring
                    && (image.texture_descriptor.size.width > config.hardware_max_texture_dimension
                        || image.texture_descriptor.size.height > config.hardware_max_texture_dimension)
                {
                    demote_image_to_cap(image, config.hardware_max_texture_dimension);
                }

                if ram_cache.enabled {
                    ram_cache.cached_pyramids.insert(
                        path_str.clone(),
                        (
                            image.data.clone(),
                            image.texture_descriptor.size.width,
                            image.texture_descriptor.size.height,
                            image.texture_descriptor.mip_level_count,
                        ),
                    );
                }

                if is_ring {
                    info!(
                        "[TextureQuality] Prepared BC7 GPU-compressed planet texture '{}' -> {}x{} (Mips: {}, 16x Anisotropic) [SATURN RING ALPHA RIBBON (~4MB VRAM)]",
                        path_str,
                        image.texture_descriptor.size.width,
                        image.texture_descriptor.size.height,
                        image.texture_descriptor.mip_level_count
                    );
                    if let Some(ref mut tracker) = fps_tracker {
                        tracker.record_texture_op(format!("Prepared BC7 '{}'", path_str));
                    }
                    continue;
                }

                // Enforce quality profile cap and streaming initial distance LOD for BC7 textures
                let is_high_res = if !streaming.enabled || is_ring || path_str.contains("sun") || was_pending || terra_reload_pending {
                    true
                } else {
                    let mut found = false;
                    let mut high = false;
                    for streamable in streamable_query.iter() {
                        let matches_body = path_str.ends_with(streamable.texture_path.as_ref())
                            || (is_terra_aux && streamable.texture_path.contains("earth_day"));
                        if matches_body {
                            found = true;
                            if streamable.current_tier == PlanetLodTier::HighRes {
                                high = true;
                                break;
                            }
                        }
                    }
                    if found {
                        high
                    } else {
                        // Fallback at initial startup: Earth and Moon are HighRes, others LowRes
                        path_str.contains("earth") || path_str.contains("moon")
                    }
                };

                let target_dim = if is_high_res {
                    config.max_texture_dimension
                } else {
                    streaming.low_res_dimension
                };

                let scaled = demote_image_to_cap(image, target_dim);

                info!(
                    "[TextureQuality] Prepared BC7 GPU-compressed planet texture '{}' -> {}x{} (Mips: {}, 16x Anisotropic) [{}]",
                    path_str,
                    image.texture_descriptor.size.width,
                    image.texture_descriptor.size.height,
                    image.texture_descriptor.mip_level_count,
                    if is_high_res {
                        if scaled {
                            "HIGH-RES (capped to profile)"
                        } else if image.texture_descriptor.size.width >= 16384 {
                            "HIGH-RES 16K EXTREME NATIVE"
                        } else {
                            "HIGH-RES NATIVE"
                        }
                    } else {
                        "DYNAMIC DISTANCE 2K LOD (~2.8MB VRAM)"
                    }
                );
                if let Some(ref mut tracker) = fps_tracker {
                    tracker.record_texture_op(format!("Prepared BC7 '{}'", path_str));
                }
                continue;
            }

            if image.texture_descriptor.mip_level_count > 1 {
                continue;
            }

            // Determine if this body is currently HighRes or LowRes:
            let is_sun_or_ring = path_str.contains("sun") || path_str.contains("ring");
            let is_high_res = if !streaming.enabled || is_sun_or_ring || was_pending {
                true
            } else {
                let mut found = false;
                let mut high = false;
                for streamable in streamable_query.iter() {
                    if path_str.ends_with(streamable.texture_path.as_ref()) {
                        found = true;
                        if streamable.current_tier == PlanetLodTier::HighRes {
                            high = true;
                            break;
                        }
                    }
                }
                if found {
                    high
                } else {
                    // Fallback at initial startup: Earth and Moon are HighRes, others LowRes
                    path_str.contains("earth") || path_str.contains("moon")
                }
            };

            let prep_start = std::time::Instant::now();
            let target_dim = if is_high_res {
                config.max_texture_dimension
            } else {
                streaming.low_res_dimension
            };

            let t_down = std::time::Instant::now();
            let mut scaled = false;
            while image.texture_descriptor.size.width > target_dim
                || image.texture_descriptor.size.height > target_dim
            {
                if !downscale_image_half(image) {
                    break;
                }
                scaled = true;
            }
            let downscale_ms = t_down.elapsed().as_secs_f64() * 1000.0;

            let is_ring = path_str.contains("ring");
            let t_mips = std::time::Instant::now();
            let mips_ok = generate_planet_mipmaps_and_sampler(image, is_ring);
            let mips_ms = t_mips.elapsed().as_secs_f64() * 1000.0;
            let total_prep_ms = prep_start.elapsed().as_secs_f64() * 1000.0;

            if mips_ok {
                // If high-res and RAM cache is enabled, store full pyramid in CPU RAM for instant re-promotion
                if is_high_res && ram_cache.enabled {
                    ram_cache.cached_pyramids.insert(
                        path_str.clone(),
                        (
                            image.data.clone(),
                            image.texture_descriptor.size.width,
                            image.texture_descriptor.size.height,
                            image.texture_descriptor.mip_level_count,
                        ),
                    );
                }

                info!(
                    "[TextureQuality] Prepared planet texture '{}' -> {}x{} in {:.2} ms (Downscale: {:.2}ms, MipsGen: {:.2}ms, Mips: {}, 16x Anisotropic) [{}]",
                    path_str,
                    image.texture_descriptor.size.width,
                    image.texture_descriptor.size.height,
                    total_prep_ms,
                    downscale_ms,
                    mips_ms,
                    image.texture_descriptor.mip_level_count,
                    if is_high_res {
                        if scaled {
                            "HIGH-RES (capped to hardware)"
                        } else {
                            "HIGH-RES 8K NATIVE"
                        }
                    } else {
                        "DYNAMIC DISTANCE 2K LOD (~11MB VRAM)"
                    }
                );
                if let Some(ref mut tracker) = fps_tracker {
                    tracker.record_texture_op(format!("Prepared '{}' (CPU: {:.2}ms)", path_str, total_prep_ms));
                }
            }
        }
    }
}

/// Listens for hotkeys:
/// - [F12]: Cycles Master Texture Resolution Profile (8K Ultra ↔ 4K High ↔ 2K Low).
/// - [Shift + F12]: Toggles Dynamic Proximity Texture Streaming (Dynamic LOD ↔ Static All-Resident).
pub fn texture_quality_input_system(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<TextureQualityConfig>,
    mut streaming: ResMut<DynamicTextureStreamingConfig>,
    mut ram_cache: ResMut<PlanetTextureRamCache>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut streamable_query: Query<&mut BodyTextureStreamable>,
) {
    let is_shift = keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);

    if keyboard.just_pressed(KeyCode::F12) && is_shift {
        streaming.enabled = !streaming.enabled;
        info!(
            "[TextureStreaming] Dynamic Proximity Texture Streaming: {}",
            if streaming.enabled {
                "ENABLED (Proximity 8K/4K ↔ Distant 2K LOD)"
            } else {
                "DISABLED (Static All-Resident Mode)"
            }
        );

        if !streaming.enabled {
            // Disabled: restore all textures to master cap from disk and mark all HighRes
            for path in PLANET_TEXTURE_PATHS {
                let stem = path
                    .trim_start_matches("textures/planets/")
                    .trim_end_matches(".jpg")
                    .trim_end_matches(".png");
                let resolved = resolve_planet_texture_path(stem);
                asset_server.reload(resolved.as_ref());
            }
            for mut streamable in streamable_query.iter_mut() {
                streamable.current_tier = PlanetLodTier::HighRes;
            }
        } else {
            // Enabled: force check_timer to elapse immediately so streaming system processes all planets on next frame
            streaming.check_timer.set_elapsed(std::time::Duration::from_secs(1));
        }
    } else if keyboard.just_pressed(KeyCode::F12) {
        ram_cache.cached_pyramids.clear();
        streaming.pending_ram_aux.clear();
        let old_cap = config.max_texture_dimension;
        let new_label = config.cycle_quality();
        info!(
            "[TextureQuality] Cycled texture profile: {} (Cap: {}px)",
            new_label, config.max_texture_dimension
        );

        if config.max_texture_dimension > old_cap {
            // Unlocked higher resolution: reload assets from disk so the higher resolution is restored
            for path in PLANET_TEXTURE_PATHS {
                let stem = path
                    .trim_start_matches("textures/planets/")
                    .trim_end_matches(".jpg")
                    .trim_end_matches(".png");
                let resolved = resolve_planet_texture_path(stem);
                asset_server.reload(resolved.as_ref());
            }
        } else {
            // Lowered cap: downscale planet textures that exceed new cap directly in ~0.05ms
            for (id, image) in images.iter_mut() {
                if !is_planet_texture_asset(&asset_server, id) {
                    continue;
                }
                let path_str = asset_server
                    .get_path(id)
                    .map(|p| p.path().to_string_lossy().to_string())
                    .unwrap_or_default();
                if path_str.contains("ring") {
                    continue;
                }
                demote_image_to_cap(image, config.max_texture_dimension);
            }
        }
    }
}

/// Computes the effective texture-streaming distance for a celestial body, accounting for
/// physical proximity plus apparent angular magnification from Special Relativistic
/// aberration or optical telephoto zoom (`Shift + Scroll`) ONLY when the body's apparent
/// disk actually intersects the camera's active field-of-view cone.
///
/// - Physically close bodies always use `raw_dist` so looking away while in orbit never thrashes VRAM.
/// - Distant bodies magnified by aberration or `500x` telephoto zoom promote ONLY if visible in view,
///   preventing off-screen planets (e.g. Terra behind the ship while zooming into Mars) from loading.
pub fn effective_streaming_distance(
    raw_dist: f64,
    dir_to_body: bevy::math::DVec3,
    radius_m: f64,
    rel_rapidity: bevy::math::DVec3,
    aberration_enabled: bool,
    optical_zoom: f64,
    cam_fwd: Option<bevy::math::DVec3>,
    cam_fov_y_rad: f64,
) -> f64 {
    if raw_dist <= radius_m || radius_m <= 0.0 {
        return raw_dist;
    }
    let (apparent_dir, apparent_alpha) = if aberration_enabled && rel_rapidity.length_squared() > 1e-18 {
        crate::relativity::exact_penrose_bounding_cone(
            radius_m,
            raw_dist,
            dir_to_body,
            rel_rapidity,
        )
    } else {
        (dir_to_body, (radius_m / raw_dist).min(1.0).asin())
    };

    // Gate optical-zoom and far-field aberration magnification strictly to bodies intersecting
    // the camera's current viewport cone (widescreen diagonal + small pan buffer).
    if let Some(fwd) = cam_fwd {
        let half_v = (0.5 * cam_fov_y_rad).clamp(1e-4, std::f64::consts::FRAC_PI_2);
        let view_half_cone = (half_v * 1.45 + (half_v * 0.5).min(0.04))
            .min(std::f64::consts::FRAC_PI_2);
        let angle_from_cam = fwd.dot(apparent_dir).clamp(-1.0, 1.0).acos();
        if angle_from_cam > view_half_cone + apparent_alpha {
            return raw_dist;
        }
    }

    let magnified_alpha = (apparent_alpha * optical_zoom.max(1.0))
        .min(std::f64::consts::FRAC_PI_2);
    if magnified_alpha > 1e-7 {
        let apparent_dist = radius_m / magnified_alpha.sin();
        raw_dist.min(apparent_dist)
    } else {
        raw_dist
    }
}

/// Periodic background streaming system:
/// Evaluates physical and in-view apparent (aberration + optical zoom) distance from shuttle to
/// celestial bodies with high-resolution textures. Promotes close or visible magnified bodies up
/// to the GPU's active texture profile (instant ~2 ms RAM restore if RAM cache is enabled, or
/// background disk reload), and demotes truly distant or off-screen bodies to 2K to conserve VRAM.
pub fn planet_distance_texture_streaming_system(
    time: Res<Time>,
    mut streaming: ResMut<DynamicTextureStreamingConfig>,
    quality_config: Res<TextureQualityConfig>,
    ram_cache: Res<PlanetTextureRamCache>,
    shuttle_query: Query<
        (&UniversalPosition, Option<&crate::relativity::RelativisticState>),
        With<Shuttle>,
    >,
    camera_query: Query<(
        &crate::camera::SpaceCamera,
        Option<&Transform>,
        Option<&Projection>,
    )>,
    optics_cfg: Option<Res<crate::relativity::RelativisticOpticsConfig>>,
    rel_cfg: Option<Res<crate::relativity::RelativisticConfig>>,
    mut streamables: Query<(
        Entity,
        &UniversalPosition,
        Option<&super::BodyVelocity>,
        &mut BodyTextureStreamable,
        &NavTarget,
    )>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut fps_tracker: Option<ResMut<crate::flight::FpsTracker>>,
) {
    if !streaming.enabled {
        return;
    }

    // Tick pending reload timeout (clear after 3 seconds if not already fulfilled)
    if streaming.reload_pending.is_some() {
        streaming.pending_timer += time.delta_secs();
        if streaming.pending_timer > 3.0 {
            streaming.reload_pending = None;
            streaming.pending_timer = 0.0;
        }
    }

    // Drain at most ONE staggered auxiliary RAM texture restore per 100 ms tick (e.g. Terra 16K night/surface/clouds)
    if !streaming.pending_ram_aux.is_empty() {
        streaming.aux_restore_timer.tick(time.delta());
        if streaming.aux_restore_timer.just_finished() {
            if let Some(aux_path) = streaming.pending_ram_aux.pop_front() {
                if ram_cache.enabled {
                    if let Some((aux_data, aw, ah, amips)) = ram_cache.cached_pyramids.get(aux_path.as_ref()) {
                        let aux_id = images.iter().find_map(|(aid, _)| {
                            let p = asset_server.get_path(aid)?;
                            if p.path().to_string_lossy().ends_with(aux_path.as_ref()) {
                                Some(aid)
                            } else {
                                None
                            }
                        });
                        if let Some(aid) = aux_id {
                            if let Some(aux_img) = images.get_mut(aid) {
                                let t_aux = std::time::Instant::now();
                                aux_img.data.clone_from(aux_data);
                                aux_img.texture_descriptor.size.width = *aw;
                                aux_img.texture_descriptor.size.height = *ah;
                                aux_img.texture_descriptor.mip_level_count = *amips;
                                if aux_img.texture_descriptor.size.width > quality_config.max_texture_dimension {
                                    demote_image_to_cap(aux_img, quality_config.max_texture_dimension);
                                }
                                let elapsed_ms = t_aux.elapsed().as_secs_f64() * 1000.0;
                                info!(
                                    "[TextureStreaming] Staggered RAM restore for '{}' in {:.2} ms",
                                    aux_path, elapsed_ms
                                );
                            }
                        }
                    } else {
                        asset_server.reload(aux_path.as_ref());
                    }
                }
            }
            return;
        }
    }

    streaming.check_timer.tick(time.delta());
    if !streaming.check_timer.finished() {
        return;
    }

    let Ok((shuttle_pos, shuttle_rel_opt)) = shuttle_query.get_single() else {
        return;
    };
    let (optical_zoom, cam_fwd, cam_fov_y_rad) = camera_query
        .get_single()
        .map(|(cam, tf_opt, proj_opt)| {
            let zoom = (cam.optical_zoom as f64).max(1.0);
            let fwd = tf_opt.map(|tf| tf.forward().as_dvec3());
            let fov_y = match proj_opt {
                Some(Projection::Perspective(p)) => p.fov as f64,
                _ => (45.0_f64.to_radians()) / zoom,
            };
            (zoom, fwd, fov_y)
        })
        .unwrap_or((1.0, None, 45.0_f64.to_radians()));
    let aber_on = optics_cfg.as_ref().map_or(true, |o| o.aberration_enabled);
    let c = rel_cfg.as_ref().map_or(crate::relativity::REAL_C, |cfg| cfg.c);
    let ship_rapidity = shuttle_rel_opt
        .map(|r| r.rapidity)
        .unwrap_or(bevy::math::DVec3::ZERO);

    for (_entity, body_pos, body_vel_opt, mut streamable, nav_target) in streamables.iter_mut() {
        let rel_vec = body_pos.0 - shuttle_pos.0;
        let raw_dist = rel_vec.length();
        let dir_to_body = if raw_dist > 1e-6 {
            rel_vec / raw_dist
        } else {
            bevy::math::DVec3::NEG_Z
        };
        let rel_rapidity = if aber_on && ship_rapidity.length_squared() > 1e-18 {
            let body_vel = body_vel_opt
                .map(|v| v.0)
                .unwrap_or(bevy::math::DVec3::ZERO);
            let body_vel_sub = crate::relativity::subluminal_body_velocity(body_vel, c);
            let body_rap = crate::relativity::rapidity_from_velocity(body_vel_sub, c);
            crate::relativity::compose_relative_lorentz_frame(ship_rapidity, body_rap)
                .rel_rapidity_obs
        } else {
            bevy::math::DVec3::ZERO
        };

        let dist = effective_streaming_distance(
            raw_dist,
            dir_to_body,
            nav_target.radius_m,
            rel_rapidity,
            aber_on,
            optical_zoom,
            cam_fwd,
            cam_fov_y_rad,
        );
        let (promote_dist, demote_dist) = calculate_streaming_distances(nav_target.radius_m);

        // Desired Tier Calculation with Physical/Apparent Radius Hysteresis:
        // HUD targeting lock intentionally does NOT reload textures to avoid stutter when cycling targets.
        let desired_tier = if dist < promote_dist {
            PlanetLodTier::HighRes
        } else if dist > demote_dist {
            PlanetLodTier::LowRes
        } else {
            // In hysteresis deadband: maintain current state
            streamable.current_tier
        };

        match (streamable.current_tier, desired_tier) {
            (PlanetLodTier::LowRes, PlanetLodTier::HighRes) => {
                // Needs promotion.
                let aux_stems = auxiliary_texture_stems_for(streamable.texture_path.as_ref());
                // Fast-Path: If full pyramid is resident in CPU RAM cache, promote immediately in ~2ms (zero disk I/O, zero decode, zero MipsGen)
                if ram_cache.enabled {
                    if let Some((cached_data, w, h, mips)) = ram_cache.cached_pyramids.get(streamable.texture_path.as_ref()) {
                        let target_id = images.iter().find_map(|(id, _)| {
                            let path = asset_server.get_path(id)?;
                            if path.path().to_string_lossy().ends_with(streamable.texture_path.as_ref()) {
                                Some(id)
                            } else {
                                None
                            }
                        });

                        if let Some(id) = target_id {
                            if let Some(image) = images.get_mut(id) {
                                let t_promo = std::time::Instant::now();
                                image.data.clone_from(cached_data);
                                image.texture_descriptor.size.width = *w;
                                image.texture_descriptor.size.height = *h;
                                image.texture_descriptor.mip_level_count = *mips;
                                if image.texture_descriptor.size.width > quality_config.max_texture_dimension {
                                    demote_image_to_cap(image, quality_config.max_texture_dimension);
                                }
                                // Queue auxiliary high-res maps (e.g. Terra's 16K night/surface + 8K clouds) for staggered
                                // 1-per-100ms RAM restoration so Vulkan doesn't stall uploading ~580 MB in one frame.
                                for aux_stem in aux_stems {
                                    let aux_path = resolve_planet_texture_path(aux_stem);
                                    if !streaming.pending_ram_aux.iter().any(|p| p == &aux_path) {
                                        streaming.pending_ram_aux.push_back(aux_path);
                                    }
                                }
                                if !aux_stems.is_empty() {
                                    streaming.aux_restore_timer.reset();
                                }
                                streamable.current_tier = PlanetLodTier::HighRes;
                                let elapsed_ms = t_promo.elapsed().as_secs_f64() * 1000.0;
                                info!(
                                    "[TextureStreaming] Instant RAM promotion for '{}' (Proximity: {:.1}M km) in {:.2} ms (Bypassed SSD decode) -> Restored up to {}px",
                                    nav_target.name,
                                    dist / 1e9,
                                    elapsed_ms,
                                    quality_config.max_texture_dimension
                                );
                                if let Some(ref mut tracker) = fps_tracker {
                                    tracker.record_texture_op(format!("RAM restore for '{}' (CPU: {:.2}ms)", nav_target.name, elapsed_ms));
                                }
                                break;
                            }
                        }
                    }
                }

                // Standard fallback for systems with <24GB RAM or first-time load: background reload via AssetServer
                if streaming.reload_pending.is_none() {
                    streaming.reload_pending = Some(streamable.texture_path.clone());
                    streaming.pending_timer = 0.0;
                    asset_server.reload(streamable.texture_path.as_ref());
                    for aux_stem in aux_stems {
                        let aux_path = resolve_planet_texture_path(aux_stem);
                        asset_server.reload(aux_path.as_ref());
                    }
                    info!(
                        "[TextureStreaming] High-res promotion triggered for '{}' (Proximity: {:.1}M km) -> Background reload up to {}px",
                        nav_target.name,
                        dist / 1e9,
                        quality_config.max_texture_dimension
                    );
                    if let Some(ref mut tracker) = fps_tracker {
                        tracker.record_texture_op(format!("Reload triggered for '{}'", nav_target.name));
                    }
                    // Handle at most one streaming event per tick to prevent CPU/PCIe congestion
                    break;
                }
            }
            (PlanetLodTier::HighRes, PlanetLodTier::LowRes) => {
                // Needs demotion.
                let demote_start = std::time::Instant::now();
                let aux_stems = auxiliary_texture_stems_for(streamable.texture_path.as_ref());
                // Find exact target asset ID using immutable iter() to avoid dirtying other textures in Assets<Image>
                let target_id = images.iter().find_map(|(id, _)| {
                    let path = asset_server.get_path(id)?;
                    if path.path().to_string_lossy().ends_with(streamable.texture_path.as_ref()) {
                        Some(id)
                    } else {
                        None
                    }
                });

                let mut demoted = false;

                if let Some(id) = target_id {
                    if let Some(image) = images.get_mut(id) {
                        demoted = demote_image_to_2k(image);
                    }
                }

                // Also demote auxiliary multi-layer maps (e.g. Terra's 16K night/surface + 8K clouds) to reclaim VRAM
                for aux_stem in aux_stems {
                    let aux_path = resolve_planet_texture_path(aux_stem);
                    streaming.pending_ram_aux.retain(|p| p != &aux_path);
                    let aux_id = images.iter().find_map(|(aid, _)| {
                        let p = asset_server.get_path(aid)?;
                        if p.path().to_string_lossy().ends_with(aux_path.as_ref()) {
                            Some(aid)
                        } else {
                            None
                        }
                    });
                    if let Some(aid) = aux_id {
                        if let Some(aux_img) = images.get_mut(aid) {
                            demote_image_to_2k(aux_img);
                        }
                    }
                }

                if demoted {
                    streamable.current_tier = PlanetLodTier::LowRes;
                    let total_ms = demote_start.elapsed().as_secs_f64() * 1000.0;
                    info!(
                        "[TextureStreaming] Demoted '{}' to 2K LOD (Dist: {:.1}M km) in {:.2} ms (Fast-Path Slicing)",
                        nav_target.name,
                        dist / 1e9,
                        total_ms
                    );
                    if let Some(ref mut tracker) = fps_tracker {
                        tracker.record_texture_op(format!("Demoted '{}' to 2K (CPU: {:.2}ms)", nav_target.name, total_ms));
                    }
                    // Demote at most one body per streaming check tick to distribute GPU texture recreation
                    break;
                }
            }
            _ => {} // Already in desired state
        }
    }
}


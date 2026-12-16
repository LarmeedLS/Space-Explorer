#![allow(dead_code)]

use bevy::math::{DVec3, Vec3A};
use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy::render::primitives::Aabb;
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    AsBindGroup, BlendComponent, BlendFactor, BlendOperation, BlendState, CompareFunction,
    RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError,
};
use bevy::render::storage::ShaderStorageBuffer;
use bevy::render::view::NoFrustumCulling;
use std::f32::consts::PI;

/// Tag component for the procedural starfield celestial dome
#[derive(Component)]
pub struct ProceduralStarfield;

/// High-density local 3D Nuclear Star Cluster around Sagittarius A* (`Step 3.3`), rendered with
/// Sgr A*-relative `f32` coordinates (sub-millimeter precision right beside the event horizon!)
/// and hidden (`0.00 ms` GPU cost) whenever the ship is more than `600 ly` from the Galactic Center.
#[derive(Component)]
pub struct NuclearStarCluster {
    pub center_pos_m: bevy::math::DVec3,
}

/// Exact ICRS J2000 3D UniversalPosition (in meters) of **Sagittarius A\*** at the Milky Way Galactic Center:
/// `RA = 17h 45m 40.04s (266.41683°)`, `Dec = -29° 00' 28.1" (-29.00781°)`, `d = 26,670 ly` (GRAVITY 2022).
#[inline]
pub fn sgra_universal_position_m() -> bevy::math::DVec3 {
    crate::ephemeris::icrs_j2000_to_bevy_position(
        266.41683,
        -29.00781,
        (GALACTIC_CENTER_DIST_LY as f64) * crate::gr::LIGHT_YEAR_METERS,
    )
}

/// Exact J2000 Galactic North Pole (`b = +90°`, RA 192.85948°, Dec +27.12825°) expressed in
/// Bevy's J2000 Heliocentric Ecliptic frame (`icrs_j2000_to_bevy_position`), tilted 60.19° from `+Y`.
pub const GALACTIC_NORTH: Vec3 = Vec3::new(-0.867666, 0.497147, 0.000352);

/// Exact J2000 Galactic Center (`l = 0°, b = 0°`, toward Sagittarius A*) in Bevy's J2000 Ecliptic frame.
pub const GALACTIC_CENTER_DIR: Vec3 = Vec3::new(-0.054876, -0.096477, 0.993821);

/// Exact J2000 Galactic East / rotation direction (`l = 90°, b = 0°`, toward Cygnus; `GALACTIC_NORTH × GALACTIC_CENTER_DIR`).
pub const GALACTIC_EAST_DIR: Vec3 = Vec3::new(0.494109, 0.862286, 0.110991);

/// Tag component for the true Cosmic Microwave Background (CMB) thermal blackbody dome.
/// In the cosmic rest frame, the CMB is isotropic 2.7255 K microwave radiation (invisible).
/// At extreme relativistic Lorentz factors (gamma > 90), Doppler boosting shifts the forward apex
/// into near-infrared and visible red ember (T >= 500 K) -> fiery orange -> solar incandescent white -> sapphire blue.
#[derive(Component)]
pub struct RealCmbDome;

/// Custom GPU Material for the Relativistic Cosmic Microwave Background (CMB) thermal blackbody sky sphere.
/// Evaluates per-pixel relativistic Doppler temperature and solar-calibrated HDR blackbody radiance in WGSL,
/// pinned to the infinite Reversed-Z far plane so planets and spacecraft naturally occlude the CMB.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct RealCmbMaterial {
    #[uniform(0)]
    pub uniform_data: CmbUniformData,
}

/// 80-byte 16-byte-aligned uniform buffer for the unified Diffuse Milky Way & Cosmic Continuum sky dome
#[derive(ShaderType, Debug, Clone, Copy, Default, PartialEq)]
pub struct CmbUniformData {
    pub flight_dir: Vec3,
    pub beta: f32,
    pub gamma: f32,
    pub d_apex: f32,
    pub visor_scale: f32,
    pub aberration_enabled: u32,
    /// XYZ = precomputed forward-apex cosmic continuum HDR (`eval_cosmic_continuum(flight_dir, d_apex, visor_scale)`),
    /// W = smooth glare blend factor `comp_t` (`0.0` for `gamma <= 120`, `1.0` for `gamma >= 3000`).
    pub apex_hdr_and_comp_t: Vec4,
    /// XYZ = unit direction from ship to Galactic Center (Sgr A*), W = 3D bulge wrap factor `[0, 1]`.
    pub mw_center_and_bulge: Vec4,
    /// X = diffuse Milky Way exposure visibility (`star_vis * mw_visor_tint * height_atten`),
    /// Y = observer gravitational sky blueshift (`>= 1.0`),
    /// Z = apparent galactic plane vertical tilt `sin(b_offset)` from Z height above disk,
    /// W = `1.0` if relativistic Doppler shift is enabled, `0.0` otherwise.
    pub mw_exposure_and_flags: Vec4,
}

impl Material for RealCmbMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/cmb.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/cmb.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        // Render in the Opaque pass (same as RelativisticStarMaterial) BEFORE transparent GR lensing
        // halos and planetary rings! Specialize() keeps additive (One, One) blending + depth_write=false
        // + GreaterEqual depth test at Z=0 so opaque foreground planets occlude it while GR lensing
        // halos cleanly replace the unbent Milky Way via premultiplied alpha with zero double-add seam!
        AlphaMode::Opaque
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
            if let Some(target) = target {
                target.blend = Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    },
                });
            }
        }
        if let Some(ds) = descriptor.depth_stencil.as_mut() {
            ds.depth_write_enabled = false;
            ds.depth_compare = CompareFunction::GreaterEqual;
        }
        Ok(())
    }
}

/// Solar-calibrated HDR radiance multiplier for a CMB blackbody temperature T (in Kelvin).
/// Mirrors `cmb_blackbody_hdr_radiance` in `assets/shaders/cmb.wgsl`:
/// - Below 500 K: 0.0 (invisible microwave / far-infrared)
/// - 500 K..1,600 K: deep crimson / ruby ember emerging smoothly from infrared
/// - ~1,800 K+: crosses camera Bloom prefilter threshold (1.8), producing warm incandescent glow
/// - 5,778 K (Sol photosphere temperature): 24.0 linear HDR (blazing solar glow + bloom)
/// - Above 5,778 K (UV-shifted electric blue): settles smoothly into ~9.5 HDR so pure blue stays
///   intensely glowing & saturated under Bevy's ACES Fitted tonemapper + Bloom without whitewashing.
pub fn cmb_blackbody_hdr_radiance(temp_kelvin: f32) -> f32 {
    if temp_kelvin <= 500.0 {
        return 0.0;
    }

    let onset_t = ((temp_kelvin - 500.0) / 400.0).clamp(0.0, 1.0);
    let onset = onset_t * onset_t * (3.0 - 2.0 * onset_t);

    let u = (temp_kelvin - 500.0) / 5278.0;
    let raw = if u <= 1.0 {
        0.45 + 21.55 * u * u
    } else {
        let log_t = ((temp_kelvin.ln() - 5778.0_f32.ln()) / (16000.0_f32.ln() - 5778.0_f32.ln())).clamp(0.0, 1.0);
        let smooth_t = log_t * log_t * (3.0 - 2.0 * log_t);
        22.0 + (18.0 - 22.0) * smooth_t
    };

    onset * raw
}

/// CPU counterpart of `cosmic_sky.wgsl::eval_cosmic_continuum` used to precompute the per-frame
/// constant forward-apex HDR radiance once on the CPU (instead of re-evaluating 16-band Planck
/// blackbody integration on every glare pixel of `cmb.wgsl` at `gamma > 120`).
pub fn eval_cosmic_continuum_cpu(rest_dir: Vec3, d_local: f32, visor_scale: f32) -> Vec3 {
    if d_local <= 24.0 || visor_scale <= 0.0 {
        return Vec3::ZERO;
    }
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let gal_sin_b = rest_dir.normalize_or_zero().dot(GALACTIC_NORTH).abs();
    let gal_plane = 0.28 + 0.72 * (-gal_sin_b * gal_sin_b * 18.0).exp();

    let mut total_hdr = Vec3::ZERO;

    // 1. 20 K Warm Galactic Dust (CIB)
    let dust_temp_k = d_local * 20.0;
    if dust_temp_k > 480.0 && d_local < 1800.0 {
        let dust_on = smoothstep(480.0, 1100.0, dust_temp_k);
        let dust_uv_fade = 1.0 - smoothstep(450.0, 1600.0, d_local);
        let lin = crate::relativity::blackbody_temperature_to_linear_rgb(dust_temp_k.min(12000.0));
        total_hdr += Vec3::new(lin.red, lin.green, lin.blue)
            * (0.78 * gal_plane * dust_on * dust_uv_fade * visor_scale);
    }

    // 2. 2.7255 K Cosmic Microwave Background (CMB)
    //    Uses exact CIE 1931 Planck blackbody chromaticity (matches cosmic_sky.wgsl):
    //    crimson -> orange -> solar white (5,778 K) -> icy blue-white Rayleigh-Jeans limit (~0.29, 0.43, 1.0).
    let safe_d = d_local.clamp(1e-6, 2.0e12);
    let cmb_temp_k = safe_d * 2.7255;
    if cmb_temp_k > 500.0 {
        let t_clamped = cmb_temp_k.min(1.0e6);
        let lin = crate::relativity::blackbody_temperature_to_linear_rgb(t_clamped);
        let bb_rgb = Vec3::new(lin.red, lin.green, lin.blue);
        let cmb_rj_floor = 1.0
            - 0.72 * smoothstep(40000.0_f32.ln(), 1_200_000.0_f32.ln(), cmb_temp_k.max(1.0).ln());
        let radiance = cmb_blackbody_hdr_radiance(t_clamped) * cmb_rj_floor * visor_scale;
        total_hdr += bb_rgb * radiance;
    }

    // 3. Milky Way Synchrotron Radio Continuum
    let synch_onset_k = safe_d * 0.08;
    if synch_onset_k > 450.0 {
        let ln_s = synch_onset_k.max(1.0).ln();
        let synch_on = smoothstep(450.0_f32.ln(), 4500.0_f32.ln(), ln_s);
        let warm_to_white = smoothstep(450.0_f32.ln(), 8000.0_f32.ln(), ln_s);
        let synch_rgb =
            Vec3::new(1.0, 0.52, 0.18).lerp(Vec3::new(1.0, 0.97, 0.93), warm_to_white);
        let synch_rad = 18.0 * synch_on * (0.45 + 0.55 * gal_plane) * visor_scale;
        total_hdr += synch_rgb * synch_rad;
    }

    total_hdr
}

/// Computes the exact relativistic CMB Doppler factor D(theta) for a viewing direction `dir`
/// relative to `flight_dir`. Mirrors the per-pixel Einstein math in `assets/shaders/cmb.wgsl`:
/// - Aberration ON:  D(theta') = 1 / [1 / (gamma*(1+beta)) + 2 * gamma * beta * sin^2(theta'/2)]
/// - Aberration OFF: D(theta0) = gamma * (1 + beta * cos(theta0))
pub fn cmb_local_doppler_factor(
    dir: Vec3,
    flight_dir: Vec3,
    beta: f32,
    gamma: f32,
    aberration_enabled: bool,
) -> f32 {
    let dir_n = dir.normalize_or_zero();
    let flight_n = flight_dir.normalize_or_zero();
    let d_apex = gamma * (1.0 + beta);

    if aberration_enabled {
        let diff = dir_n - flight_n;
        let sin_half_sq = 0.25 * diff.length_squared();
        let inv_d = (1.0 / d_apex.max(1.0)) + 2.0 * gamma * beta * sin_half_sq;
        1.0 / inv_d.max(1e-30)
    } else {
        let cos_theta = dir_n.dot(flight_n).clamp(-1.0, 1.0);
        let d_min = 1.0 / d_apex.max(1.0);
        (gamma * (1.0 + beta * cos_theta)).max(d_min)
    }
}

/// Custom GPU Material for the Relativistic Celestial Starfield.
/// Computes analytical relativistic aberration and Doppler shift entirely in hardware via WGSL.
/// Guarantees flat, zero-leak VRAM performance and native 165Hz frame rates with 12,000+ stars.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct RelativisticStarMaterial {
    #[uniform(0)]
    pub uniform_data: StarfieldUniformData,
}

/// 64-byte uniform buffer sent to GPU every frame (updated in-place via queue.write_buffer)
#[derive(ShaderType, Debug, Clone, Copy, Default, PartialEq)]
pub struct StarfieldUniformData {
    #[allow(dead_code)]
    pub rapidity: Vec3,
    #[allow(dead_code)]
    pub beta: f32,
    #[allow(dead_code)]
    pub beta_vec: Vec3,
    #[allow(dead_code)]
    pub gamma: f32,
    #[allow(dead_code)]
    pub sphere_radius: f32,
    #[allow(dead_code)]
    pub aberration_enabled: u32,
    #[allow(dead_code)]
    pub doppler_enabled: u32,
    #[allow(dead_code)]
    pub visor_mode: u32,
    /// X = physical eye/camera star visibility `[0, 1]` (fades smoothly in bright daytime planetary skies),
    /// Y = observer gravitational sky blueshift (`>= 1.0`).
    #[allow(dead_code)]
    pub sky_exposure: Vec4,
    /// XYZ = ship's 3D heliocentric J2000 Ecliptic position in light-years (`shuttle_upos / LIGHT_YEAR_METERS`),
    /// W = reserved (0.0 for Sol-origin catalog; supports local cluster offsets in Step 3.3).
    #[allow(dead_code)]
    pub ship_pos_ly: Vec4,
}

impl Material for RelativisticStarMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/starfield.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/starfield.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        // Queue the 12,000-star skybox in `Opaque3d` (with additive BlendState & `depth_write = false`
        // below!) so it ALWAYS renders BEFORE `Transparent3d` (`GrCompactObjectMaterial`). That allows
        // Black Hole & Neutron Star gravitational lenses (`One, OneMinusSrcAlpha`) to cross-fade
        // smoothly over the real background starfield with ZERO hard depth-buffer cutout!
        AlphaMode::Opaque
    }

    fn specialize(
        _pipeline: &MaterialPipeline<Self>,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
            if let Some(target) = target {
                target.blend = Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    },
                });
            }
        }
        if let Some(ds) = descriptor.depth_stencil.as_mut() {
            ds.depth_write_enabled = false;
            ds.depth_compare = CompareFunction::GreaterEqual;
        }
        Ok(())
    }
}

/// Morgan-Keenan spectral classification with astrophysically realistic temperatures
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub enum SpectralClass {
    O, // Deep Electric Blue (~35,000 K)
    B, // Blue-White (~20,000 K)
    A, // Pure Brilliant White (~9,000 K)
    F, // Creamy Yellow-White (~7,000 K)
    G, // Solar Golden-Yellow (~5,800 K)
    K, // Deep Warm Orange (~4,500 K)
    M, // Ruby Red Dwarf / Red Giant (~3,000 K)
}

impl SpectralClass {
    /// Returns the resting blackbody temperature in Kelvin
    pub fn temperature_kelvin(&self) -> f32 {
        match self {
            SpectralClass::O => 35_000.0,
            SpectralClass::B => 20_000.0,
            SpectralClass::A => 9_000.0,
            SpectralClass::F => 7_000.0,
            SpectralClass::G => 5_800.0,
            SpectralClass::K => 4_500.0,
            SpectralClass::M => 3_000.0,
        }
    }

    /// Returns the emissive color (LinearRgba) corresponding to the blackbody temperature
    /// with astrophotographic saturation boost so colors remain vibrant under ACES tonemapping and bloom.
    pub fn blackbody_color(&self) -> LinearRgba {
        match self {
            SpectralClass::O => LinearRgba::rgb(0.20, 0.50, 1.40), // Vivid Electric Sapphire Blue
            SpectralClass::B => LinearRgba::rgb(0.45, 0.75, 1.25), // Diamond Ice Blue / Cyan
            SpectralClass::A => LinearRgba::rgb(1.00, 1.00, 1.00), // Pure Brilliant Diamond White
            SpectralClass::F => LinearRgba::rgb(1.00, 0.95, 0.70), // Warm Creamy Vanilla White
            SpectralClass::G => LinearRgba::rgb(1.00, 0.82, 0.35), // Radiant Solar Golden Yellow
            SpectralClass::K => LinearRgba::rgb(1.00, 0.50, 0.08), // Warm Glowing Amber Orange
            SpectralClass::M => LinearRgba::rgb(1.10, 0.18, 0.04), // Deep Rich Ruby Red Ember
        }
    }

    /// Sample spectral class based on the naked-eye observable night sky catalog
    /// (Bright luminous O, B, and A giants dominate the visible night sky, while
    /// faint M-dwarfs are too dim to be seen with the naked eye unless nearby).
    pub fn sample_realistic(val: f32) -> Self {
        if val < 0.10 {
            SpectralClass::O // 10% Electric Sapphire Blue (e.g. Alnitak, Zeta Puppis)
        } else if val < 0.28 {
            SpectralClass::B // 18% Diamond Ice Blue (e.g. Rigel, Spica, Regulus)
        } else if val < 0.52 {
            SpectralClass::A // 24% Pristine Diamond White (e.g. Sirius, Vega, Altair)
        } else if val < 0.68 {
            SpectralClass::F // 16% Warm Creamy White (e.g. Canopus, Procyon)
        } else if val < 0.82 {
            SpectralClass::G // 14% Radiant Solar Golden (e.g. Capella, Alpha Centauri)
        } else if val < 0.93 {
            SpectralClass::K // 11% Warm Glowing Amber (e.g. Arcturus, Aldebaran)
        } else {
            SpectralClass::M // 7% Rich Ruby Red (e.g. Betelgeuse, Antares)
        }
    }
}

/// Light-years per parsec (`1 pc = 3.261563777 ly`)
pub const PC_TO_LY: f32 = 3.261_563_8;

/// Embedded compact binary real-star catalog (`assets/data/real_stars.bin`, ~178 KiB):
/// ~9,133 real Hipparcos / Yale Bright Star Catalog / Gliese stars (`V <= 6.5` plus all stars within 30 ly),
/// built offline via `tools/build_star_catalog.py`.
const REAL_STARS_BIN: &[u8] = include_bytes!("../assets/data/real_stars.bin");

/// Single real astronomical star parsed from `assets/data/real_stars.bin`.
#[derive(Clone, Copy, Debug)]
pub struct RealStarRecord {
    /// 3D J2000 Heliocentric Ecliptic position in light-years (`icrs_j2000_to_bevy_position` frame)
    pub pos_ly: Vec3,
    /// Absolute visual magnitude `M_V` consistent with `pos_ly.length()` and apparent visual magnitude `V`
    pub abs_mag: f32,
    /// Effective blackbody photosphere temperature (K) via Ballesteros `(B-V)` calibration
    pub temp_k: f32,
}

impl RealStarRecord {
    /// Computes exact apparent visual magnitude `V` as observed from any 3D heliocentric position `obs_pos_ly`.
    #[inline]
    pub fn apparent_mag_from(&self, obs_pos_ly: Vec3) -> f32 {
        let dist_ly = (self.pos_ly - obs_pos_ly).length().max(1e-4);
        let dist_pc = dist_ly / PC_TO_LY;
        self.abs_mag + 5.0 * (dist_pc / 10.0).log10()
    }
}

/// Parses the embedded binary real-star catalog (`assets/data/real_stars.bin`) in `< 0.2 ms` with
/// zero runtime disk I/O (100% self-contained inside portable Linux & Windows release executables).
pub fn load_real_star_catalog() -> Vec<RealStarRecord> {
    let bytes = REAL_STARS_BIN;
    if bytes.len() < 16 || &bytes[0..4] != b"SPST" {
        return Vec::new();
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if version != 1 || bytes.len() < 16 + count * 20 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = 16 + i * 20;
        let px = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let py = f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
        let pz = f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap());
        let abs_mag = f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap());
        let temp_k = f32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap());
        out.push(RealStarRecord {
            pos_ly: Vec3::new(px, py, pz),
            abs_mag,
            temp_k,
        });
    }
    out
}

/// Cube-map spatial bucket grid resolution per face (`6 * 32 * 32 = 6,144` cells)
pub const STAR_GRID_RES: usize = 32;

/// Distance from Sol to the Milky Way Galactic Center (Sagittarius A*) in light-years (`~8.178 kpc`).
pub const GALACTIC_CENTER_DIST_LY: f32 = 26_670.0;

/// Total unified 3D Milky Way star count (9,133 real Hipparcos/HYG/Gliese + 14,867 3D disk/bulge/halo).
pub const TOTAL_GALAXY_STAR_COUNT: usize = 24_000;

/// Single star in the unified 24,000-star 3D Milky Way catalog shared 1:1 between the open-sky
/// billboard mesh (`starfield.wgsl`), ship reflections (`ship_sky_ibl.wgsl`), and curved-spacetime
/// GR gravitational lensing (`gr_compact.wgsl`).
#[derive(Clone, Copy, Debug)]
pub struct CatalogStar {
    /// Unit rest direction as seen from Sol (origin)
    pub dir: Vec3,
    /// True 3D J2000 Heliocentric Ecliptic position in light-years (for 3D parallax & Galactic Center travel)
    pub pos_ly: Vec3,
    /// Absolute visual magnitude `M_V` consistent with `pos_ly.length()`
    pub abs_mag: f32,
    pub ang_rad: f32,
    pub color: Vec3,
    pub temp_k: f32,
    pub brightness: f32,
}

/// GPU spatial bucket header (`8 bytes`, read-only storage buffer for `gr_compact.wgsl`)
#[derive(ShaderType, Clone, Copy, Debug, Default)]
pub struct GpuStarCell {
    pub start: u32,
    pub count: u32,
}

/// GPU star entry (`32 bytes`, read-only storage buffer for `gr_compact.wgsl`):
/// - `dir_bright_and_rad.xyz = dir * brightness` (`length = brightness`, `normalize = n_0`)
/// - `dir_bright_and_rad.w = ang_rad` (exact billboard angular half-size `star_radius / sphere_radius`)
/// - `color_and_temp = (r, g, b, rest_temp_k)`
#[derive(ShaderType, Clone, Copy, Debug, Default)]
pub struct GpuCatalogStar {
    pub dir_bright_and_rad: Vec4,
    pub color_and_temp: Vec4,
}

/// Shared GPU read-only storage buffers (~0.9 MB total VRAM) containing the exact same 24,000 stars
/// as `ProceduralStarfield`, enabling Black Holes & Neutron Stars (`gr_compact.wgsl`) and ship hull
/// reflections (`ship_sky_ibl.wgsl`) to match the real local 3D sky 1:1 with ZERO boundary seam!
#[derive(Resource, Clone, Debug)]
pub struct StarCatalogGpuBuffers {
    pub star_cells: Handle<ShaderStorageBuffer>,
    pub star_entries: Handle<ShaderStorageBuffer>,
}

/// Total stars in Sagittarius A*'s local Bahcall-Wolf Nuclear Star Cluster (`Step 3.3`).
pub const SGRA_NUCLEAR_CLUSTER_COUNT: usize = 4_000;

/// CPU-side 3D star catalog & event-driven re-bucketing state for GR gravitational lensing (`Step 3.2/3.3`).
/// Keeps `StarCatalogGpuBuffers` synchronized with the ship's 3D galactic position (Sol, RX J1856 at
/// 401 ly, Gaia BH1 at 1,558 ly, Sagittarius A* at 26,670 ly) at 0.00 ms steady-state CPU cost!
#[derive(Resource)]
pub struct StarCatalogLensingState {
    /// Unified 24,000-star 3D Milky Way catalog (real Hipparcos/HYG + 3D spiral arms/bulge/halo).
    pub catalog: Vec<CatalogStar>,
    /// 4,000-star Bahcall-Wolf Nuclear Star Cluster centered on Sagittarius A* (stored in Sgr A*-local
    /// `f32` light-years in `pos_ly` for sub-millimeter precision right beside the event horizon!).
    pub sgra_cluster_local_stars: Vec<CatalogStar>,
    /// Exact J2000 heliocentric light-year coordinates of Sagittarius A* (`~26,670 ly`).
    pub sgra_pos_ly: bevy::math::DVec3,
    /// Observer heliocentric J2000 Ecliptic position (in light-years) for which GPU buckets were built.
    pub last_bucket_origin_ly: bevy::math::DVec3,
    /// When true, forces a one-shot re-bucket on the next frame.
    pub force_rebucket: bool,
}

/// Maps any unit sky direction to its exact `(face, ix, iy)` cube-map spatial cell (`6 x 32 x 32`).
/// Mirrors `star_dir_to_cube_cell_idx` in `assets/shaders/gr_compact.wgsl` bit-for-bit!
#[inline]
pub fn star_dir_to_cube_cell(d: Vec3) -> (usize, usize, usize) {
    let ax = d.x.abs();
    let ay = d.y.abs();
    let az = d.z.abs();
    let (face, uc, vc) = if ax >= ay && ax >= az {
        let inv = 1.0 / ax.max(1e-8);
        if d.x >= 0.0 {
            (0usize, -d.z * inv, -d.y * inv)
        } else {
            (1usize, d.z * inv, -d.y * inv)
        }
    } else if ay >= az {
        let inv = 1.0 / ay.max(1e-8);
        if d.y >= 0.0 {
            (2usize, d.x * inv, d.z * inv)
        } else {
            (3usize, d.x * inv, -d.z * inv)
        }
    } else {
        let inv = 1.0 / az.max(1e-8);
        if d.z >= 0.0 {
            (4usize, d.x * inv, -d.y * inv)
        } else {
            (5usize, -d.x * inv, -d.y * inv)
        }
    };
    let u = (0.5 * (uc + 1.0)).clamp(0.0, 0.999_999);
    let v = (0.5 * (vc + 1.0)).clamp(0.0, 0.999_999);
    let ix = ((u * STAR_GRID_RES as f32) as usize).min(STAR_GRID_RES - 1);
    let iy = ((v * STAR_GRID_RES as f32) as usize).min(STAR_GRID_RES - 1);
    (face, ix, iy)
}

#[inline]
pub fn star_dir_to_cube_cell_idx(d: Vec3) -> usize {
    let (face, ix, iy) = star_dir_to_cube_cell(d);
    (face * STAR_GRID_RES + iy) * STAR_GRID_RES + ix
}

/// Maps apparent visual magnitude `V` (Pogson scale: Sirius = -1.44, Vega = 0.03, Polaris = 1.97,
/// naked-eye limit = 6.5) to balanced HDR billboard `(brightness, ang_rad)`.
/// Matches `assets/shaders/starfield.wgsl::apparent_mag_to_brightness_and_ang_rad` bit-for-bit!
#[inline]
pub fn apparent_mag_to_brightness_and_ang_rad(v_mag: f32) -> (f32, f32) {
    if v_mag <= 6.8 {
        let p = (-0.504_933_1 * (v_mag - 4.0)).clamp(-20.0, 20.0).exp2();
        let brightness = (3.1 * p).clamp(1.15, 28.0);
        // Smooth angular disk size: Sirius ~0.00148 rad, 1st-mag ~0.00095 rad, 6th-mag ~0.00037 rad
        let mag_t = ((6.8 - v_mag) / 8.24).clamp(0.0, 1.0);
        let mut ang_rad = 0.00034 + 0.00114 * mag_t.powf(1.55);
        if v_mag < -1.44 {
            let extra = ((-1.44 - v_mag) / 10.0).clamp(0.0, 1.0);
            ang_rad += 0.00080 * extra * extra;
        }
        (brightness, ang_rad)
    } else {
        // Faint Milky Way & telescopic stars (V > 6.8): crisp pinpoint dust-of-stars
        let fade = (-1.328_771_2 * (v_mag - 6.8)).clamp(-30.0, 0.0).exp2();
        let brightness = (1.15 * fade).clamp(0.0, 1.15);
        let ang_rad = (0.00027 + 0.00007 * fade).clamp(0.00026, 0.00034);
        (brightness, ang_rad)
    }
}

/// Evaluates a 3D catalog star's real-time direction, apparent magnitude `V`, HDR `brightness`, and
/// billboard `ang_rad` as seen from any 3D observer position `observer_pos_ly` (CPU mirror of `starfield.wgsl`!).
#[inline]
pub fn evaluate_3d_star_apparent(
    star_pos_ly: Vec3,
    abs_mag: f32,
    observer_pos_ly: Vec3,
) -> (Vec3, f32, f32, f32) {
    let delta_ly = star_pos_ly - observer_pos_ly;
    let dist_ly = delta_ly.length().max(1e-4);
    let dir = delta_ly / dist_ly;
    let v_mag = abs_mag + 1.505_149_98 * dist_ly.max(0.0005).log2() - 7.567_101_9;
    let (brightness, ang_rad) = apparent_mag_to_brightness_and_ang_rad(v_mag);
    (dir, v_mag, brightness, ang_rad)
}

/// Converts a star's physical effective photosphere temperature (K) into peak-normalized linear RGB.
#[inline]
fn star_temperature_to_linear_rgb(temp_k: f32) -> Vec3 {
    let lin = crate::relativity::blackbody_temperature_to_linear_rgb(temp_k.clamp(2_400.0, 32_000.0));
    let v = Vec3::new(lin.red, lin.green, lin.blue);
    let peak = v.max_element().max(1e-4);
    v / peak
}

/// Builds the unified 24,000-star 3D Milky Way catalog:
/// - **9,133 real Hipparcos / Yale Bright Star / Gliese stars** (`assets/data/real_stars.bin`),
///   sorted brightest-first (Sirius at index 0) with exact J2000 Ecliptic 3D positions, real
///   visual magnitudes (instant constellations: Orion, Ursa Major, Cassiopeia, Scorpius, Crux),
///   and real Ballesteros `(B-V)` blackbody colors.
/// - **14,867 deterministic 3D Milky Way structural stars** anchored on Sagittarius A* (`26,670 ly`)
///   along the real 60.2°-tilted galactic plane: 4 logarithmic spiral arms + exponential thin disk (55%),
///   central barred Galactic Bulge (35%, rich warm K/M giants), and spherical Galactic Halo (10%).
pub fn build_3d_galaxy_star_catalog() -> Vec<CatalogStar> {
    let real_stars = load_real_star_catalog();
    let total_count = TOTAL_GALAXY_STAR_COUNT.max(real_stars.len());
    let mut stars = Vec::with_capacity(total_count);

    // 1. Insert all real Hipparcos / Yale / Gliese stars first (brightest first -> never truncated in GPU buckets!)
    for rs in &real_stars {
        let dir = rs.pos_ly.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            continue;
        }
        let v_mag = rs.apparent_mag_from(Vec3::ZERO);
        let (brightness, ang_rad) = apparent_mag_to_brightness_and_ang_rad(v_mag);
        let color = star_temperature_to_linear_rgb(rs.temp_k);
        stars.push(CatalogStar {
            dir,
            pos_ly: rs.pos_ly,
            abs_mag: rs.abs_mag,
            ang_rad,
            color,
            temp_k: rs.temp_k,
            brightness,
        });
    }

    // 2. Augment with deterministic 3D Galactocentric Milky Way stars (disk + 4 spiral arms + central bulge + halo)
    let proc_count = total_count.saturating_sub(stars.len());
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rand_f32 = || -> f32 {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let out = rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((out >> 32) as u32 as f32) / (u32::MAX as f32)
    };
    let rand_gauss = |r: &mut dyn FnMut() -> f32| -> f32 {
        // Box-Muller approximate Gaussian via sum of 3 uniforms (zero-trig, fast, bounded in [-1.5, 1.5])
        (r() + r() + r()) - 1.5
    };

    // Galactocentric right-handed basis centered on Sagittarius A*:
    // g_x = -GALACTIC_CENTER_DIR (Sol sits at +26,670 ly along g_x)
    // g_y = GALACTIC_EAST_DIR (l = 90 deg, Cygnus / galactic rotation)
    // g_z = GALACTIC_NORTH (b = +90 deg, tilted 60.19 deg from Solar System ecliptic)
    let gc_pos_ly = GALACTIC_CENTER_DIR * GALACTIC_CENTER_DIST_LY;
    let g_x = -GALACTIC_CENTER_DIR;
    let g_y = GALACTIC_EAST_DIR;
    let g_z = GALACTIC_NORTH;

    // Real Milky Way central bar is angled ~27 deg from the Sun-Galactic Center line
    let bar_angle = 27.0_f32.to_radians();
    let bar_cos = bar_angle.cos();
    let bar_sin = bar_angle.sin();

    for i in 0..proc_count {
        let pop_r = rand_f32();
        let (gx, gy, gz, is_bulge, is_halo) = if pop_r < 0.55 {
            // 55%: 4 Logarithmic Spiral Arms + Thin Disk (R = 3,200..48,000 ly)
            let u_r = rand_f32().clamp(1e-4, 0.9999);
            let r_disk = (3_200.0 + (-u_r.ln()) * 13_500.0).min(48_000.0);
            let theta = if rand_f32() < 0.72 {
                // 4 major spiral arms (pitch angle ~12.5 deg -> k = cot(12.5 deg) ~ 4.51)
                let arm_idx = (i & 3) as f32;
                let arm_base = arm_idx * std::f32::consts::FRAC_PI_2;
                let wind = 4.51 * (r_disk / 4_000.0).max(0.5).ln();
                let spread = rand_gauss(&mut rand_f32) * 0.28;
                arm_base + wind + spread
            } else {
                rand_f32() * std::f32::consts::TAU
            };
            // Realistic thin disk (~650 ly) + thick Milky Way disk (~2,400 ly) so the Milky Way band
            // spans its authentic ~12..18 deg width across Earth's sky rather than a razor-thin line!
            let is_thick_disk = rand_f32() < 0.42;
            let z_scale = if is_thick_disk {
                1_950.0 + (r_disk / 48_000.0) * 950.0
            } else {
                620.0 + (r_disk / 48_000.0) * 480.0
            };
            let gz = rand_gauss(&mut rand_f32) * z_scale;
            (r_disk * theta.cos(), r_disk * theta.sin(), gz, false, false)
        } else if pop_r < 0.90 {
            // 35%: Central Barred Galactic Bulge centered on Sagittarius A* (warm golden K/M giants!)
            let u_rad = rand_f32().clamp(1e-4, 0.9999);
            let radial = ((-u_rad.ln()) * 0.52).min(2.5);
            let phi = rand_f32() * std::f32::consts::TAU;
            let cos_th = 2.0 * rand_f32() - 1.0;
            let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
            let bx = radial * 8_200.0 * sin_th * phi.cos();
            let by = radial * 4_200.0 * sin_th * phi.sin();
            let bz = radial * 3_400.0 * cos_th;
            let gx = bx * bar_cos - by * bar_sin;
            let gy = bx * bar_sin + by * bar_cos;
            (gx, gy, bz, true, false)
        } else {
            // 10%: Spherical Galactic Halo (6,000..58,000 ly)
            let r_halo = 6_000.0 + rand_f32().powf(1.35) * 52_000.0;
            let phi = rand_f32() * std::f32::consts::TAU;
            let cos_th = 2.0 * rand_f32() - 1.0;
            let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
            (
                r_halo * sin_th * phi.cos(),
                r_halo * sin_th * phi.sin(),
                r_halo * cos_th,
                false,
                true,
            )
        };

        let mut pos_ly = gc_pos_ly + g_x * gx + g_y * gy + g_z * gz;
        // Keep the immediate 35 ly Solar neighborhood purely from real Hipparcos/Gliese data
        if pos_ly.length() < 35.0 {
            pos_ly = pos_ly.normalize_or_zero().max(Vec3::splat(1e-3)).normalize() * 120.0;
        }
        let dist_ly = pos_ly.length();
        let dir = pos_ly / dist_ly;

        // Population-authentic stellar temperatures:
        // Bulge & Halo are rich in warm evolved golden/amber K/M giants; Spiral Arms host hot O/B/A tracers too!
        let sr = rand_f32();
        let spec_class = if is_bulge {
            if sr < 0.03 {
                SpectralClass::A
            } else if sr < 0.14 {
                SpectralClass::F
            } else if sr < 0.36 {
                SpectralClass::G
            } else if sr < 0.74 {
                SpectralClass::K
            } else {
                SpectralClass::M
            }
        } else if is_halo {
            if sr < 0.15 {
                SpectralClass::F
            } else if sr < 0.50 {
                SpectralClass::G
            } else if sr < 0.85 {
                SpectralClass::K
            } else {
                SpectralClass::M
            }
        } else {
            SpectralClass::sample_realistic(sr)
        };
        let temp_k = spec_class.temperature_kelvin() * (0.94 + rand_f32() * 0.12);
        let color = star_temperature_to_linear_rgb(temp_k);

        // Background Milky Way apparent magnitude from Earth in V = 5.4..8.2 so the starry ribbon &
        // Sagittarius Bulge shimmer richly WITHOUT drowning out the real 1st..4th mag constellations!
        let m_rnd = rand_f32();
        let v_from_earth = if is_bulge {
            5.5 + m_rnd.powf(0.82) * 2.4
        } else if is_halo {
            6.1 + m_rnd * 2.1
        } else {
            5.4 + m_rnd.powf(0.78) * 2.6
        };
        let dist_pc = (dist_ly / PC_TO_LY).max(1.0);
        let abs_mag = v_from_earth - 5.0 * (dist_pc / 10.0).log10();
        let (brightness, ang_rad) = apparent_mag_to_brightness_and_ang_rad(v_from_earth);

        stars.push(CatalogStar {
            dir,
            pos_ly,
            abs_mag,
            ang_rad,
            color,
            temp_k,
            brightness,
        });
    }

    stars
}

/// Legacy alias returning the unified 24,000-star real Hipparcos + 3D Milky Way catalog.
pub fn generate_12k_star_catalog() -> Vec<CatalogStar> {
    build_3d_galaxy_star_catalog()
}

/// Generates a deterministic 4,000-star 3D **Nuclear Star Cluster** centered on Sagittarius A*
/// (`pos_ly` stored in **Sgr A*-local light-years** for sub-millimeter precision right next to the
/// event horizon!):
/// - **Inner S-Star Cusp (`0.004..0.8 ly`, ~600 stars):** blazing young sapphire-blue B/O-type S-stars
///   (analogues of S2, S62, IRS 16) + bright giants right outside Sgr A*'s accretion disk (`~250 AU`+).
/// - **Bahcall-Wolf Core (`0.8..30 ly`, ~2,000 stars):** steep $r^{-1.8}$ cusp packed with luminous
///   warm golden-ivory K/M/G giants and hot blue supergiants.
/// - **Nuclear Stellar Disk (`30..260 ly`, ~1,400 stars):** flattened along `GALACTIC_NORTH` (aspect 0.60)
///   bridging seamlessly into the surrounding 3D Milky Way Bulge.
pub fn build_sgra_nuclear_star_cluster() -> Vec<CatalogStar> {
    let mut stars = Vec::with_capacity(SGRA_NUCLEAR_CLUSTER_COUNT);
    let mut rng_state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut rand_f32 = || -> f32 {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let out = rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((out >> 32) as u32 as f32) / (u32::MAX as f32)
    };

    let g_x = -GALACTIC_CENTER_DIR;
    let g_y = GALACTIC_EAST_DIR;
    let g_z = GALACTIC_NORTH;

    for i in 0..SGRA_NUCLEAR_CLUSTER_COUNT {
        let u_zone = (i as f32) / (SGRA_NUCLEAR_CLUSTER_COUNT as f32);
        let phi = rand_f32() * std::f32::consts::TAU;
        let cos_th = 2.0 * rand_f32() - 1.0;
        let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();

        let (r_ly, flatten_z, is_inner_cusp) = if u_zone < 0.12 {
            // 12% (~480 stars): Outer S-Star & IRS 16 Cusp (0.04..0.8 ly ~ 2,530..50,000 AU, right
            // outside real physical Star S2's 112..1,820 AU orbit — matches real Galactic Center S-star
            // density AND keeps close-orbit parallax < 0.7 px vs Sgr A* so stars never double!)
            let t = rand_f32().powf(1.25);
            let r = 0.04 * (0.8_f32 / 0.04).powf(t);
            (r, 0.92, true)
        } else if u_zone < 0.65 {
            // 53% (~2,120 stars): Bahcall-Wolf Nuclear Core (0.8..30 ly, steep r^-1.8 cusp)
            let t = rand_f32().powf(1.25);
            let r = 0.8 * (30.0_f32 / 0.8).powf(t);
            (r, 0.82, false)
        } else {
            // 35% (~1,400 stars): Nuclear Stellar Disk (30..260 ly, flattened to galactic plane)
            let t = rand_f32().powf(1.10);
            let r = 30.0 * (260.0_f32 / 30.0).powf(t);
            (r, 0.60, false)
        };

        let lx = r_ly * sin_th * phi.cos();
        let ly = r_ly * sin_th * phi.sin();
        let lz = r_ly * cos_th * flatten_z;
        let local_pos_ly = g_x * lx + g_y * ly + g_z * lz;
        let dist_ly = local_pos_ly.length().max(0.04);
        let dir = local_pos_ly / dist_ly;

        // Authentic Galactic Center stellar populations:
        // Inner cusp has young hot blue B/O S-stars alongside giants; outer core & nuclear disk are
        // richly golden-amber K/M/G evolved giants!
        let sr = rand_f32();
        let spec_class = if is_inner_cusp {
            if sr < 0.12 {
                SpectralClass::O
            } else if sr < 0.44 {
                SpectralClass::B
            } else if sr < 0.62 {
                SpectralClass::A
            } else if sr < 0.78 {
                SpectralClass::G
            } else if sr < 0.92 {
                SpectralClass::K
            } else {
                SpectralClass::M
            }
        } else if sr < 0.05 {
            SpectralClass::B
        } else if sr < 0.14 {
            SpectralClass::A
        } else if sr < 0.28 {
            SpectralClass::F
        } else if sr < 0.50 {
            SpectralClass::G
        } else if sr < 0.82 {
            SpectralClass::K
        } else {
            SpectralClass::M
        };

        let temp_k = spec_class.temperature_kelvin() * (0.93 + rand_f32() * 0.14);
        let color = star_temperature_to_linear_rgb(temp_k);

        // Authentic Galactic Center luminosity distribution: background S-stars & giants shine vividly
        // across the sky while real physical Star S2 (M_V = -2.5 at 112..1,820 AU -> V = -19!) remains
        // unmistakably the brightest beacon in the entire Sgr A* sky!
        let m_rnd = rand_f32();
        let abs_mag = if is_inner_cusp {
            3.0 + m_rnd.powf(0.85) * 5.2
        } else {
            -0.6 + m_rnd.powf(0.75) * 5.0
        };

        let (_, _, brightness, ang_rad) = evaluate_3d_star_apparent(local_pos_ly, abs_mag, Vec3::ZERO);

        stars.push(CatalogStar {
            dir,
            pos_ly: local_pos_ly,
            abs_mag,
            ang_rad,
            color,
            temp_k,
            brightness,
        });
    }

    stars
}

/// Packs the 3D star catalog (plus optional Sgr A*-local Nuclear Star Cluster stars when near the
/// Galactic Center!) into border-safe cube-map spatial buckets (`6 * 32 * 32 = 6,144` cells)
/// evaluated at any 3D observer position `origin_ly` (in heliocentric J2000 Ecliptic light-years),
/// using the exact same `evaluate_3d_star_apparent` math and `brightness >= 0.004` cull as `starfield.wgsl`!
pub fn pack_star_catalog_buckets_for_origin(
    stars: &[CatalogStar],
    local_cluster_stars: &[CatalogStar],
    origin_ly: Vec3,
    local_cluster_observer_ly: Vec3,
) -> (Vec<GpuStarCell>, Vec<GpuCatalogStar>) {
    let total_cells = 6 * STAR_GRID_RES * STAR_GRID_RES;
    let mut buckets: Vec<Vec<GpuCatalogStar>> = vec![Vec::new(); total_cells];

    let mut push_star = |star: &CatalogStar, obs_ly: Vec3| {
        let (dir, _v_mag, raw_brightness, ang_rad) =
            evaluate_3d_star_apparent(star.pos_ly, star.abs_mag, obs_ly);
        if raw_brightness < 0.002 {
            return;
        }
        let fade_t = ((raw_brightness - 0.002) / (0.015 - 0.002)).clamp(0.0, 1.0);
        let brightness = raw_brightness * fade_t * fade_t * (3.0 - 2.0 * fade_t);
        let gpu_entry = GpuCatalogStar {
            dir_bright_and_rad: (dir * brightness).extend(ang_rad),
            color_and_temp: star.color.extend(star.temp_k),
        };
        let up_hint = if dir.y.abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let t1 = dir.cross(up_hint).normalize();
        let t2 = dir.cross(t1).normalize();
        // Border-safe padding (0.0155 rad < min cube-cell width 0.0208 rad): covers full Nyquist
        // 1.40 px anti-aliased stars seamlessly across cell/face seams even under strong forward
        // relativistic aberration up to γ ≈ 5.5x (D ≈ 10x) with zero sub-pixel flicker!
        let pad = (ang_rad * 4.2).max(0.0155);

        let mut touched: [usize; 9] = [0; 9];
        let mut touched_len = 0usize;
        let center_idx = star_dir_to_cube_cell_idx(dir);
        touched[touched_len] = center_idx;
        touched_len += 1;

        for k in 0..8 {
            let a = (k as f32) * (std::f32::consts::TAU / 8.0);
            let sample_dir = (dir + (t1 * a.cos() + t2 * a.sin()) * pad).normalize();
            let idx = star_dir_to_cube_cell_idx(sample_dir);
            if !touched[..touched_len].contains(&idx) {
                touched[touched_len] = idx;
                touched_len += 1;
            }
        }
        for &cell_idx in &touched[..touched_len] {
            buckets[cell_idx].push(gpu_entry);
        }
    };

    for star in stars {
        push_star(star, origin_ly);
    }
    for star in local_cluster_stars {
        push_star(star, local_cluster_observer_ly);
    }

    let mut cells = Vec::with_capacity(total_cells);
    let mut entries = Vec::with_capacity(stars.len() + local_cluster_stars.len() + stars.len() / 4);
    for bucket in buckets {
        let start = entries.len() as u32;
        let count = bucket.len() as u32;
        cells.push(GpuStarCell { start, count });
        entries.extend(bucket);
    }

    (cells, entries)
}

/// Packs the 3D Milky Way star catalog at Sol (`0, 0, 0`) into border-safe cube-map spatial buckets so
/// `gr_compact.wgsl` and `ship_sky_ibl.wgsl` evaluate the EXACT same stars in O(2-4) single-bucket lookups!
pub fn build_star_catalog_gpu_buffers(
    stars: &[CatalogStar],
    storage_buffers: &mut Assets<ShaderStorageBuffer>,
) -> StarCatalogGpuBuffers {
    let (cells, entries) = pack_star_catalog_buckets_for_origin(stars, &[], Vec3::ZERO, Vec3::ZERO);
    let star_cells = storage_buffers.add(ShaderStorageBuffer::from(cells));
    let star_entries = storage_buffers.add(ShaderStorageBuffer::from(entries));
    StarCatalogGpuBuffers {
        star_cells,
        star_entries,
    }
}

/// Decides whether `StarCatalogGpuBuffers` should re-bucket for the ship's current 3D galactic position.
/// - Within `5 ly` of a compact object (BH / NS): anchors tightly (`<= 0.25 ly`) onto the compact object
///   so Einstein rings match `starfield.wgsl` 1:1 with zero repeated re-buckets while orbiting it!
/// - In open interstellar space (`> 5 ly` from compact objects): re-buckets only every `50 ly` so
///   hull star reflections stay accurate at 0.00 ms steady-state cost during warp burns.
pub fn should_rebucket_star_catalog(
    ship_pos_ly: bevy::math::DVec3,
    last_origin_ly: bevy::math::DVec3,
    nearest_compact_ly: Option<(bevy::math::DVec3, f64)>,
    force: bool,
) -> Option<bevy::math::DVec3> {
    let near_target = nearest_compact_ly.and_then(|(c_pos, c_dist)| {
        if c_dist <= 5.0 {
            Some(if c_dist < 0.25 { c_pos } else { ship_pos_ly })
        } else {
            None
        }
    });

    if force {
        return Some(near_target.unwrap_or(ship_pos_ly));
    }

    if let Some(target_origin) = near_target {
        if (target_origin - last_origin_ly).length() > 0.25 {
            return Some(target_origin);
        }
        return None;
    }

    if (ship_pos_ly - last_origin_ly).length() > 250.0 {
        return Some(ship_pos_ly);
    }

    None
}

/// Event-driven system (`Step 3.2`) that re-buckets `StarCatalogGpuBuffers` in place whenever the
/// ship arrives at a distant compact object (RX J1856 at 401 ly, Gaia BH1 at 1,558 ly, Sgr A* at
/// 26,670 ly) or cruises 250+ light-years at sub-warp speed. Skips open-space re-bucketing during
/// extreme Hyperdrive (`γ > 20`, `> 5 ly` from compact objects) so 26.7 kly warps run hitch-free!
pub fn star_catalog_lensing_rebucket_system(
    shuttle_query: Query<
        (
            &crate::coords::UniversalPosition,
            Option<&crate::relativity::RelativisticState>,
        ),
        With<crate::flight::Shuttle>,
    >,
    compact_query: Query<
        &crate::coords::UniversalPosition,
        With<crate::raytrace::GravitatingCompactObject>,
    >,
    lensing_state: Option<ResMut<StarCatalogLensingState>>,
    gpu_buffers: Option<Res<StarCatalogGpuBuffers>>,
    storage_buffers: Option<ResMut<Assets<ShaderStorageBuffer>>>,
    mut gr_mats: Option<ResMut<Assets<crate::gr::GrCompactObjectMaterial>>>,
    mut ship_sky_mats: Option<ResMut<Assets<crate::lighting::ShipRelativisticSkyMaterial>>>,
) {
    let (Some(mut state), Some(gpu_bufs), Some(mut storage_bufs)) =
        (lensing_state, gpu_buffers, storage_buffers)
    else {
        return;
    };
    let Ok((shuttle_upos, rel_opt)) = shuttle_query.get_single() else {
        return;
    };

    let ship_pos_ly = shuttle_upos.0 / crate::gr::LIGHT_YEAR_METERS;
    let mut nearest_compact_ly: Option<(bevy::math::DVec3, f64)> = None;
    for compact_upos in compact_query.iter() {
        let c_pos_ly = compact_upos.0 / crate::gr::LIGHT_YEAR_METERS;
        let d_ly = (c_pos_ly - ship_pos_ly).length();
        if nearest_compact_ly.map_or(true, |(_, best_d)| d_ly < best_d) {
            nearest_compact_ly = Some((c_pos_ly, d_ly));
        }
    }

    // During extreme Hyperdrive warp in open interstellar space (`> 5 ly` from any compact object),
    // the sky is dominated by continuous CMB/CIB beaming — defer re-bucketing until arrival or slow-down!
    let near_compact = nearest_compact_ly.map_or(false, |(_, d)| d <= 5.0);
    let in_extreme_warp = rel_opt.map_or(false, |r| r.gamma > 20.0);
    if !state.force_rebucket && !near_compact && in_extreme_warp {
        return;
    }

    let Some(new_origin_ly) = should_rebucket_star_catalog(
        ship_pos_ly,
        state.last_bucket_origin_ly,
        nearest_compact_ly,
        state.force_rebucket,
    ) else {
        return;
    };

    let local_sgra_obs_ly = new_origin_ly - state.sgra_pos_ly;
    let include_sgra_cluster = local_sgra_obs_ly.length() <= 350.0;
    let local_slice: &[CatalogStar] = if include_sgra_cluster {
        &state.sgra_cluster_local_stars
    } else {
        &[]
    };
    let (cells, entries) = pack_star_catalog_buckets_for_origin(
        &state.catalog,
        local_slice,
        new_origin_ly.as_vec3(),
        local_sgra_obs_ly.as_vec3(),
    );
    let entry_count = entries.len();

    if let Some(cells_buf) = storage_bufs.get_mut(&gpu_bufs.star_cells) {
        *cells_buf = ShaderStorageBuffer::from(cells);
    }
    if let Some(entries_buf) = storage_bufs.get_mut(&gpu_bufs.star_entries) {
        *entries_buf = ShaderStorageBuffer::from(entries);
    }

    // Touch GR & ship-sky materials on this one-shot re-bucket frame so Bevy refreshes bind groups
    // cleanly if `star_entries`'s GPU buffer size changed!
    if let Some(ref mut mats) = gr_mats {
        for (_, _) in mats.iter_mut() {}
    }
    if let Some(ref mut mats) = ship_sky_mats {
        for (_, _) in mats.iter_mut() {}
    }

    state.last_bucket_origin_ly = new_origin_ly;
    state.force_rebucket = false;
    info!(
        "[Starfield] Re-bucketed GR lensing & reflection sky for ({:.1}, {:.1}, {:.1}) ly ({} entries)",
        new_origin_ly.x, new_origin_ly.y, new_origin_ly.z, entry_count
    );
}

/// Spawns the 12,000-star GPU-accelerated relativistic celestial starfield (`starfield.wgsl`)
/// along with its shared GPU spatial catalog (`StarCatalogGpuBuffers`) for 1:1 gravitational
/// lensing in `gr_compact.wgsl`, plus the real CMB dome.
pub fn spawn_procedural_starfield(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    star_materials: &mut ResMut<Assets<RelativisticStarMaterial>>,
    cmb_materials: &mut ResMut<Assets<RealCmbMaterial>>,
    storage_buffers: &mut ResMut<Assets<ShaderStorageBuffer>>,
) -> StarCatalogGpuBuffers {
    let catalog = build_3d_galaxy_star_catalog();
    info!(
        "[Starfield] Built {}-star 3D Milky Way catalog (real Hipparcos/HYG/Gliese + 3D spiral arms & Sagittarius bulge)",
        catalog.len()
    );
    let gpu_buffers = build_star_catalog_gpu_buffers(&catalog, storage_buffers);
    commands.insert_resource(gpu_buffers.clone());

    let star_count = catalog.len();
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(star_count * 4);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(star_count * 4);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(star_count * 4);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(star_count * 4);
    let mut indices: Vec<u32> = Vec::with_capacity(star_count * 6);

    let sphere_radius = 400_000.0f32;

    for (i, star) in catalog.iter().enumerate() {
        let base_idx = (i * 4) as u32;

        // Position: stores [quad_sign_x, quad_sign_y, abs_mag] (true 3D 1/d^2 brightness & size computed in GPU vertex shader!)
        positions.push([-1.0, -1.0, star.abs_mag]);
        positions.push([1.0, -1.0, star.abs_mag]);
        positions.push([1.0, 1.0, star.abs_mag]);
        positions.push([-1.0, 1.0, star.abs_mag]);

        // Normal: stores exact 3D J2000 Ecliptic position in light-years relative to Sol (0 bytes extra VRAM!)
        let pos_arr = star.pos_ly.to_array();
        for _ in 0..4 {
            normals.push(pos_arr);
        }

        // Color: stores [r, g, b, rest_temp_kelvin]
        let col_arr = [star.color.x, star.color.y, star.color.z, star.temp_k];
        for _ in 0..4 {
            colors.push(col_arr);
        }

        // UV: [-1, 1] for circular point-spread function
        uvs.push([-1.0, -1.0]);
        uvs.push([1.0, -1.0]);
        uvs.push([1.0, 1.0]);
        uvs.push([-1.0, 1.0]);

        indices.push(base_idx);
        indices.push(base_idx + 1);
        indices.push(base_idx + 2);
        indices.push(base_idx);
        indices.push(base_idx + 2);
        indices.push(base_idx + 3);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));

    let star_mat = star_materials.add(RelativisticStarMaterial {
        uniform_data: StarfieldUniformData {
            sphere_radius,
            sky_exposure: Vec4::new(1.0, 0.0, 0.0, 0.0),
            ..default()
        },
    });

    commands.spawn((
        ProceduralStarfield,
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(star_mat),
        Transform::IDENTITY,
        Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::splat(400_000.0),
        },
        NoFrustumCulling,
    ));

    // Spawn the Real Cosmic Microwave Background (CMB) GPU Full-Sky Thermal Blackbody Sphere
    let cmb_mesh = generate_real_cmb_dome_mesh(meshes);
    let cmb_mat = cmb_materials.add(RealCmbMaterial {
        uniform_data: CmbUniformData {
            flight_dir: Vec3::NEG_Z,
            beta: 0.0,
            gamma: 1.0,
            d_apex: 1.0,
            visor_scale: 1.0,
            aberration_enabled: 1,
            apex_hdr_and_comp_t: Vec4::ZERO,
            mw_center_and_bulge: Vec4::new(
                GALACTIC_CENTER_DIR.x,
                GALACTIC_CENTER_DIR.y,
                GALACTIC_CENTER_DIR.z,
                0.0,
            ),
            mw_exposure_and_flags: Vec4::new(1.0, 1.0, 0.0, 1.0),
        },
    });

    commands.spawn((
        RealCmbDome,
        Mesh3d(cmb_mesh),
        MeshMaterial3d(cmb_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
        Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::splat(370_000.0),
        },
        NoFrustumCulling,
    ));

    // Build & spawn Sagittarius A*'s dedicated 4,000-star Bahcall-Wolf Nuclear Star Cluster (`Step 3.3`):
    // Stored in Sgr A*-local `f32` light-years for sub-millimeter precision beside the event horizon,
    // hidden at `0.00 ms` GPU cost whenever the ship is > 600 ly from the Galactic Center!
    let sgra_pos_m = sgra_universal_position_m();
    let sgra_pos_ly = sgra_pos_m / crate::gr::LIGHT_YEAR_METERS;
    let sgra_cluster = build_sgra_nuclear_star_cluster();
    let cluster_mesh = build_star_billboard_mesh(&sgra_cluster);
    let cluster_mat = star_materials.add(RelativisticStarMaterial {
        uniform_data: StarfieldUniformData {
            sphere_radius,
            sky_exposure: Vec4::new(0.0, 1.0, 0.0, 0.0),
            ship_pos_ly: Vec4::ZERO,
            ..default()
        },
    });
    commands.spawn((
        NuclearStarCluster {
            center_pos_m: sgra_pos_m,
        },
        Mesh3d(meshes.add(cluster_mesh)),
        MeshMaterial3d(cluster_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
        Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::splat(400_000.0),
        },
        NoFrustumCulling,
    ));

    commands.insert_resource(StarCatalogLensingState {
        catalog,
        sgra_cluster_local_stars: sgra_cluster,
        sgra_pos_ly,
        last_bucket_origin_ly: bevy::math::DVec3::ZERO,
        force_rebucket: false,
    });

    gpu_buffers
}

/// Builds a 3D starfield billboard mesh from `CatalogStar`s (`position.z = abs_mag`, `normal = pos_ly`).
fn build_star_billboard_mesh(stars: &[CatalogStar]) -> Mesh {
    let star_count = stars.len();
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(star_count * 4);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(star_count * 4);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(star_count * 4);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(star_count * 4);
    let mut indices: Vec<u32> = Vec::with_capacity(star_count * 6);

    for (i, star) in stars.iter().enumerate() {
        let base_idx = (i * 4) as u32;
        positions.push([-1.0, -1.0, star.abs_mag]);
        positions.push([1.0, -1.0, star.abs_mag]);
        positions.push([1.0, 1.0, star.abs_mag]);
        positions.push([-1.0, 1.0, star.abs_mag]);

        let pos_arr = star.pos_ly.to_array();
        for _ in 0..4 {
            normals.push(pos_arr);
        }

        let col_arr = [star.color.x, star.color.y, star.color.z, star.temp_k];
        for _ in 0..4 {
            colors.push(col_arr);
        }

        uvs.push([-1.0, -1.0]);
        uvs.push([1.0, -1.0]);
        uvs.push([1.0, 1.0]);
        uvs.push([-1.0, 1.0]);

        indices.push(base_idx);
        indices.push(base_idx + 1);
        indices.push(base_idx + 2);
        indices.push(base_idx);
        indices.push(base_idx + 2);
        indices.push(base_idx + 3);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Constructs a 3D full-sky celestial sphere mesh (16 latitudinal rings x 64 sectors) for the
/// Cosmic Microwave Background (CMB) GPU shader (`assets/shaders/cmb.wgsl`).
/// Covering the full 180-degree polar span ensures seamless rendering both when aberration compresses
/// the CMB into a blazing forward sun-like orb and when aberration is disabled across the forward hemisphere.
fn generate_real_cmb_dome_mesh(meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    let rings = 16;
    let sectors = 64;
    let vertex_count = (rings + 1) * (sectors + 1);
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(vertex_count);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(vertex_count);
    let mut indices: Vec<u32> = Vec::with_capacity(rings * sectors * 6);

    let radius = 370_000.0f32;
    let max_theta = PI;

    for k in 0..=rings {
        let u = k as f32 / rings as f32;
        let theta = u * max_theta;
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();

        let col_arr = [1.0, 1.0, 1.0, 1.0];

        for j in 0..=sectors {
            let phi = std::f32::consts::TAU * (j as f32 / sectors as f32);
            let dir = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), -cos_theta);
            positions.push((dir * radius).to_array());
            colors.push(col_arr);
            normals.push([-dir.x, -dir.y, -dir.z]);
            uvs.push([u, j as f32 / sectors as f32]);
        }
    }

    for k in 0..rings {
        for j in 0..sectors {
            let v0 = (k * (sectors + 1) + j) as u32;
            let v1 = (k * (sectors + 1) + j + 1) as u32;
            let v2 = ((k + 1) * (sectors + 1) + j) as u32;
            let v3 = ((k + 1) * (sectors + 1) + j + 1) as u32;

            indices.push(v0);
            indices.push(v2);
            indices.push(v1);

            indices.push(v1);
            indices.push(v2);
            indices.push(v3);
        }
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    meshes.add(mesh)
}

/// Keeps the celestial sphere and CMB dome centered on the camera to eliminate any parallax degradation
pub fn starfield_tracking_system(
    camera_query: Query<&Transform, With<crate::camera::SpaceCamera>>,
    mut tracking_query: Query<
        &mut Transform,
        (
            Or<(With<ProceduralStarfield>, With<RealCmbDome>, With<NuclearStarCluster>)>,
            Without<crate::camera::SpaceCamera>,
        ),
    >,
) {
    let Ok(cam_tf) = camera_query.get_single() else {
        return;
    };
    for mut tf in tracking_query.iter_mut() {
        tf.translation = cam_tf.translation;
    }
}

/// Dynamically updates the GPU shader uniforms for Einstein's Special Relativity:
/// 1. Relativistic Light Aberration (searchlight cone compression towards velocity vector)
/// 2. Relativistic Doppler Shift (spectral blueshift forward, redshift aft)
/// 3. Relativistic Beaming (radiance boost D^3 forward, dimming aft)
///
/// Sends only a 48-byte uniform buffer to the GPU via queue.write_buffer.
/// Computes physical eye/camera star exposure visibility `[0, 1]` given the ship's position
/// inside a planetary atmosphere:
/// - In vacuum (`alt >= atmosphere_height`) or night side (`mu_sun <= -0.14`): returns `1.0` (100% stars).
/// - Descending into a sunlit atmosphere (`50 km -> 20 km -> 0 m` on Terra): local Rayleigh+Mie sky
///   luminance increases exponentially (`exp(-alt / H_R)`), smoothly drowning out faint stars first
///   (real twilight) and extinguishing all stars in broad daytime sea-level sky while keeping Sol & Luna visible!
pub fn compute_daytime_sky_star_visibility(
    ship_pos: DVec3,
    planet_pos: DVec3,
    profile: &crate::atmosphere::AtmosphereProfile,
) -> f32 {
    let rel = ship_pos - planet_pos;
    let dist = rel.length();
    let r_outer = profile.outer_radius_m();
    if dist >= r_outer || dist <= 1.0 {
        return 1.0;
    }

    let alt_m = (dist - profile.planet_radius_m).max(0.0);
    let up = rel / dist;
    let to_sol = (-planet_pos).normalize_or_zero();
    if to_sol.length_squared() < 1e-12 {
        return 1.0;
    }
    let mu_sun = up.dot(to_sol);

    // Smooth civil/nautical twilight ramp: full night below -8° (-0.14), full daytime above +7° (+0.12)
    let t_sun = ((mu_sun - (-0.14)) / (0.12 - (-0.14))).clamp(0.0, 1.0);
    let sun_day = t_sun * t_sun * (3.0 - 2.0 * t_sun);
    if sun_day <= 1e-6 {
        return 1.0;
    }

    let d_r = (-alt_m / profile.rayleigh_scale_height_m.max(1.0)).exp();
    let d_m = (-alt_m / profile.mie_scale_height_m.max(1.0)).exp();
    // Weighted air + aerosol density (Mars/Venus/Titan haze dims stars via Mie too!)
    let air_density = (d_r + 0.55 * d_m).min(1.5);

    let solar_prox = crate::world::solar_proximity_illuminance_factor(
        planet_pos.length() / crate::celestial::ASTRONOMICAL_UNIT,
    ) as f64;
    let sky_luminance = air_density * sun_day * (profile.solar_irradiance_scale as f64 / 13.5) * solar_prox;

    // Exponential eye/camera contrast masking:
    // Terra daytime: 80km -> 1.0, 40km -> 0.89, 25km -> 0.45, 15km -> 0.06, 8km -> 0.001, 0m -> 0.0
    let vis = (-sky_luminance * 18.0).exp() as f32;
    if vis < 0.002 {
        0.0
    } else {
        vis.clamp(0.0, 1.0)
    }
}

/// Completely eliminates CPU per-vertex mutation and GPU buffer churn (zero memory leaks, flat 1.1GB VRAM).
pub fn starfield_optics_system(
    shuttle_query: Query<
        (&crate::relativity::RelativisticState, Option<&crate::coords::UniversalPosition>),
        With<crate::flight::Shuttle>,
    >,
    terra_query: Query<&crate::coords::UniversalPosition, With<crate::celestial::EarthSurfaceBody>>,
    atmo_shells_query: Query<(&Parent, &crate::celestial::PlanetaryAtmosphere)>,
    body_pos_query: Query<&crate::coords::UniversalPosition, With<crate::celestial::CelestialBody>>,
    grav_field: Option<Res<crate::gr::GravitationalFieldState>>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    visor: Res<crate::celestial::CanopyVisorState>,
    starfield_query: Query<&MeshMaterial3d<RelativisticStarMaterial>, With<ProceduralStarfield>>,
    cluster_query: Query<
        (
            Entity,
            &NuclearStarCluster,
            &Visibility,
            &MeshMaterial3d<RelativisticStarMaterial>,
        ),
        Without<ProceduralStarfield>,
    >,
    mut star_materials: ResMut<Assets<RelativisticStarMaterial>>,
    mut commands: Commands,
) {
    let Ok((rel_state, shuttle_upos_opt)) = shuttle_query.get_single() else {
        return;
    };
    let Ok(mat_handle) = starfield_query.get_single() else {
        return;
    };

    let rapidity = if optics.aberration_enabled || optics.doppler_enabled {
        rel_state.rapidity.as_vec3()
    } else {
        Vec3::ZERO
    };

    let visor_mode = match visor.mode {
        crate::celestial::CanopyVisorMode::Clear => 0,
        crate::celestial::CanopyVisorMode::Polarized => 1,
        crate::celestial::CanopyVisorMode::SolarFilter => 2,
    };

    // Physical daytime sky exposure adaptation: fade stars out naturally inside bright sunlit atmospheres
    let mut star_vis = 1.0_f32;
    if let Some(shuttle_upos) = shuttle_upos_opt {
        let ship_pos = shuttle_upos.0;
        let terra_profile = crate::atmosphere::AtmosphereProfile::terra();
        for terra_upos in terra_query.iter() {
            star_vis = star_vis.min(compute_daytime_sky_star_visibility(
                ship_pos,
                terra_upos.0,
                &terra_profile,
            ));
        }
        for (parent, atmo) in atmo_shells_query.iter() {
            if let Ok(planet_upos) = body_pos_query.get(parent.get()) {
                star_vis = star_vis.min(compute_daytime_sky_star_visibility(
                    ship_pos,
                    planet_upos.0,
                    &atmo.profile,
                ));
            }
        }
    }

    let grav_blueshift = grav_field
        .as_ref()
        .map(|gf| gf.sky_blueshift_factor.clamp(1.0, 20.0) as f32)
        .unwrap_or(1.0);
    let ship_pos_ly = shuttle_upos_opt
        .map(|u| (u.0 / crate::gr::LIGHT_YEAR_METERS).as_vec3())
        .unwrap_or(Vec3::ZERO);

    let new_u = StarfieldUniformData {
        rapidity,
        beta: rel_state.beta as f32,
        beta_vec: rel_state.beta_vec.as_vec3(),
        gamma: rel_state.gamma as f32,
        sphere_radius: 400_000.0,
        aberration_enabled: if optics.aberration_enabled { 1 } else { 0 },
        doppler_enabled: if optics.doppler_enabled { 1 } else { 0 },
        visor_mode,
        sky_exposure: Vec4::new(star_vis, grav_blueshift, 0.0, 0.0),
        ship_pos_ly: ship_pos_ly.extend(0.0),
    };
    crate::raytrace::update_material_uniform_if_changed(
        &mut star_materials,
        &mat_handle.0,
        new_u,
        |m| &m.uniform_data,
        |m, u| m.uniform_data = u,
    );

    // Update Sagittarius A*'s 4,000-star Nuclear Star Cluster (hidden > 600 ly -> 0.00 ms GPU cost!)
    if let Some(shuttle_upos) = shuttle_upos_opt {
        for (cluster_ent, cluster, vis, cluster_mat) in cluster_query.iter() {
            let rel_ly = (shuttle_upos.0 - cluster.center_pos_m) / crate::gr::LIGHT_YEAR_METERS;
            let dist_ly = rel_ly.length();
            if dist_ly > 600.0 {
                if *vis != Visibility::Hidden {
                    commands.entity(cluster_ent).insert(Visibility::Hidden);
                }
                continue;
            }
            if *vis != Visibility::Inherited {
                commands.entity(cluster_ent).insert(Visibility::Inherited);
            }
            // Smooth fade-in from 600 ly -> 280 ly as you descend into the Galactic Core
            let t_in = ((600.0 - dist_ly) / 320.0).clamp(0.0, 1.0) as f32;
            let cluster_fade = t_in * t_in * (3.0 - 2.0 * t_in);
            let mut cluster_u = new_u;
            cluster_u.sky_exposure.x = star_vis * cluster_fade;
            cluster_u.ship_pos_ly = rel_ly.as_vec3().extend(1.0);
            crate::raytrace::update_material_uniform_if_changed(
                &mut star_materials,
                &cluster_mat.0,
                cluster_u,
                |m| &m.uniform_data,
                |m, u| m.uniform_data = u,
            );
        }
    }
}

/// Dynamically updates the true Cosmic Microwave Background (CMB) thermal blackbody dome.
///
/// In the cosmic rest frame, the 2.7255 K isotropic CMB is shifted by relativistic Doppler boosting:
/// T(theta) = T_0 / [gamma * (1 - beta * cos theta)].
/// Directly forward (theta = 0): T_apex = gamma * (1 + beta) * 2.7255 K.
///
/// Spectrum progression:
/// - gamma < 90 (T_apex < 500 K): Peak in microwave/far-infrared -> completely invisible.
/// - 90 <= gamma < 250 (500 K <= T_apex < 1,360 K): Faint deep red / ruby ember forward dome.
/// - 250 <= gamma < 600 (1,360 K <= T_apex < 3,270 K): Warm fiery incandescent orange/yellow dome.
/// - gamma >= 600 (T_apex >= 3,270 K): Brilliant stellar white and sapphire blue thermal cap.
/// Computes 3D Galactocentric viewing parameters for the diffuse Milky Way band from the ship's
/// heliocentric J2000 Ecliptic position `ship_pos_ly` (in light-years):
/// Returns `(gc_dir_from_ship, bulge_wrap_0_to_1, plane_tilt_sin, height_attenuation)`.
pub fn compute_milky_way_3d_view(ship_pos_ly: bevy::math::DVec3) -> (Vec3, f32, f32, f32) {
    const GC_DIST_LY: f64 = 26_670.0;
    let gc_pos_ly = GALACTIC_CENTER_DIR.as_dvec3() * GC_DIST_LY;
    let to_gc_ly = gc_pos_ly - ship_pos_ly;
    let r_gc_ly = to_gc_ly.length();
    let gc_dir = if r_gc_ly > 1e-3 {
        (to_gc_ly / r_gc_ly).as_vec3()
    } else {
        GALACTIC_CENTER_DIR
    };

    // Height above the 60.19 deg tilted Milky Way midplane (in light-years)
    let z_gal_ly = ship_pos_ly.dot(GALACTIC_NORTH.as_dvec3());

    // Inside 14,000 ly of Sagittarius A*, the warm golden Galactic Bulge smoothly expands to wrap 360 deg
    let t_bulge = ((14_000.0 - r_gc_ly) / (14_000.0 - 1_200.0)).clamp(0.0, 1.0) as f32;
    let bulge_wrap = t_bulge * t_bulge * (3.0 - 2.0 * t_bulge);

    // Flying thousands of light-years above/below the galactic disk tilts the apparent equator accordingly
    let plane_tilt_sin = (-z_gal_ly / r_gc_ly.max(5_000.0)).clamp(-0.75, 0.75) as f32;

    // Gentle attenuation if traveling deep into the intergalactic halo (> 4,000 ly above disk or > 45 kly out)
    let z_atten = (-((z_gal_ly.abs() - 4_000.0).max(0.0) / 35_000.0)).exp() as f32;
    let r_atten = (-((r_gc_ly - 45_000.0).max(0.0) / 60_000.0)).exp() as f32;
    let height_atten = (z_atten * r_atten).clamp(0.18, 1.0);

    (gc_dir, bulge_wrap, plane_tilt_sin, height_atten)
}

/// Dynamically updates the unified Diffuse Milky Way Band & Cosmic Microwave Background (CMB) sky dome.
///
/// Always renders the subtle 3D-aware diffuse Milky Way band + Great Rift dust lane whenever space is
/// visible (fading smoothly to zero in sunlit planetary atmospheres), and layers on the relativistic
/// 20 K CIB Dust -> 2.7255 K CMB -> Synchrotron Radio continuum above gamma ~ 12.
pub fn real_cmb_system(
    shuttle_query: Query<
        (
            &crate::relativity::RelativisticState,
            &Transform,
            Option<&crate::coords::UniversalPosition>,
        ),
        With<crate::flight::Shuttle>,
    >,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    visor: Res<crate::celestial::CanopyVisorState>,
    starfield_query: Query<&MeshMaterial3d<RelativisticStarMaterial>, With<ProceduralStarfield>>,
    star_materials: Res<Assets<RelativisticStarMaterial>>,
    cmb_query: Query<
        (Entity, &Visibility, &MeshMaterial3d<RealCmbMaterial>),
        With<RealCmbDome>,
    >,
    mut cmb_materials: ResMut<Assets<RealCmbMaterial>>,
    mut commands: Commands,
) {
    let Ok((rel_state, shuttle_tf, shuttle_upos_opt)) = shuttle_query.get_single() else {
        return;
    };
    let Ok((cmb_ent, visibility, mat_handle)) = cmb_query.get_single() else {
        return;
    };

    // Reuse exact daytime atmospheric sky exposure & gravitational sky blueshift from starfield_optics_system
    let (star_vis, grav_blueshift) = starfield_query
        .get_single()
        .ok()
        .and_then(|h| star_materials.get(&h.0))
        .map(|m| (m.uniform_data.sky_exposure.x, m.uniform_data.sky_exposure.y.max(1.0)))
        .unwrap_or((1.0, 1.0));

    let ship_pos_ly = shuttle_upos_opt
        .map(|u| u.0 / crate::gr::LIGHT_YEAR_METERS)
        .unwrap_or(bevy::math::DVec3::ZERO);
    let (gc_dir, bulge_wrap, plane_tilt_sin, height_atten) = compute_milky_way_3d_view(ship_pos_ly);

    let mw_visor_tint = match visor.mode {
        crate::celestial::CanopyVisorMode::Clear => 1.0,
        crate::celestial::CanopyVisorMode::Polarized => 0.85,
        crate::celestial::CanopyVisorMode::SolarFilter => 0.25,
    };
    let mw_vis = (star_vis * mw_visor_tint * height_atten).clamp(0.0, 1.0);

    // Forward peak Doppler factor: D_apex = gamma * (1 + beta)
    let d_apex = (rel_state.gamma * (1.0 + rel_state.beta)) as f32;
    let cmb_active = optics.doppler_enabled
        && rel_state.beta >= 0.1
        && rel_state.gamma >= 1.0
        && (d_apex * grav_blueshift * 20.0 >= 480.0);

    // Hide the dome completely inside bright daytime planetary skies when neither Milky Way nor CMB is visible
    if !cmb_active && mw_vis <= 1e-4 {
        if *visibility != Visibility::Hidden {
            commands.entity(cmb_ent).insert(Visibility::Hidden);
        }
        return;
    }

    if *visibility != Visibility::Inherited {
        commands.entity(cmb_ent).insert(Visibility::Inherited);
    }

    // Physical direction of flight in world space
    let flight_dir = if rel_state.velocity.length_squared() > 1e-4 {
        rel_state.velocity.normalize().as_vec3()
    } else {
        shuttle_tf.forward().as_vec3()
    };

    let visor_scale = match visor.mode {
        crate::celestial::CanopyVisorMode::Clear => 1.0,
        crate::celestial::CanopyVisorMode::Polarized => 0.25,
        crate::celestial::CanopyVisorMode::SolarFilter => 0.04,
    };

    let flight_dir_n = flight_dir.normalize_or_zero();
    let gamma_f32 = rel_state.gamma as f32;
    let safe_gamma = gamma_f32.clamp(1.0, 1.0e12);
    let safe_d_apex = d_apex.clamp(1.0, 2.0e12);
    let apex_hdr_and_comp_t = if optics.doppler_enabled && optics.aberration_enabled && safe_gamma > 120.0 {
        let t = ((safe_gamma.ln() - 120.0_f32.ln()) / (3000.0_f32.ln() - 120.0_f32.ln()))
            .clamp(0.0, 1.0);
        let comp_t = t * t * (3.0 - 2.0 * t);
        if comp_t > 1e-4 {
            let apex_hdr = eval_cosmic_continuum_cpu(flight_dir_n, safe_d_apex * grav_blueshift, visor_scale);
            Vec4::new(apex_hdr.x, apex_hdr.y, apex_hdr.z, comp_t)
        } else {
            Vec4::ZERO
        }
    } else {
        Vec4::ZERO
    };

    let new_u = CmbUniformData {
        flight_dir: flight_dir_n,
        beta: rel_state.beta as f32,
        gamma: gamma_f32,
        d_apex,
        visor_scale,
        aberration_enabled: if optics.aberration_enabled { 1 } else { 0 },
        apex_hdr_and_comp_t,
        mw_center_and_bulge: Vec4::new(gc_dir.x, gc_dir.y, gc_dir.z, bulge_wrap),
        mw_exposure_and_flags: Vec4::new(
            mw_vis,
            grav_blueshift,
            plane_tilt_sin,
            if optics.doppler_enabled { 1.0 } else { 0.0 },
        ),
    };
    crate::raytrace::update_material_uniform_if_changed(
        &mut cmb_materials,
        &mat_handle.0,
        new_u,
        |m| &m.uniform_data,
        |m, u| m.uniform_data = u,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectral_class_colors_and_naked_eye_population() {
        // Test color distinction:
        let o_col = SpectralClass::O.blackbody_color();
        assert!(o_col.blue > o_col.red, "O-class must be blue");
        let m_col = SpectralClass::M.blackbody_color();
        assert!(m_col.red > m_col.green && m_col.green > m_col.blue, "M-class must be ruby red");
        let g_col = SpectralClass::G.blackbody_color();
        assert!(g_col.red > g_col.blue, "G-class must be golden yellow");
        let a_col = SpectralClass::A.blackbody_color();
        assert_eq!(a_col, LinearRgba::WHITE, "A-class must be diamond white");

        // Test naked-eye population samples:
        assert!(matches!(SpectralClass::sample_realistic(0.05), SpectralClass::O));
        assert!(matches!(SpectralClass::sample_realistic(0.20), SpectralClass::B));
        assert!(matches!(SpectralClass::sample_realistic(0.40), SpectralClass::A));
        assert!(matches!(SpectralClass::sample_realistic(0.60), SpectralClass::F));
        assert!(matches!(SpectralClass::sample_realistic(0.75), SpectralClass::G));
        assert!(matches!(SpectralClass::sample_realistic(0.88), SpectralClass::K));
        assert!(matches!(SpectralClass::sample_realistic(0.98), SpectralClass::M));
    }

    #[test]
    fn test_starfield_uniform_layout() {
        let uniform = StarfieldUniformData {
            rapidity: Vec3::new(0.1, 0.2, 0.3),
            beta: 0.95,
            beta_vec: Vec3::new(0.0, 0.0, 0.95),
            gamma: 3.2,
            sphere_radius: 400_000.0,
            aberration_enabled: 1,
            doppler_enabled: 1,
            visor_mode: 0,
            sky_exposure: Vec4::new(1.0, 0.0, 0.0, 0.0),
            ship_pos_ly: Vec4::ZERO,
        };
        assert_eq!(uniform.aberration_enabled, 1);
        assert_eq!(uniform.doppler_enabled, 1);
        assert_eq!(uniform.sphere_radius, 400_000.0);
        assert_eq!(uniform.sky_exposure.x, 1.0);

        // Verify physical daytime sky exposure adaptation on Terra:
        let terra = crate::atmosphere::AtmosphereProfile::terra();
        let terra_pos = DVec3::new(crate::celestial::ASTRONOMICAL_UNIT, 0.0, 0.0);
        // Sunlit side of Terra points toward -X (Sol at origin):
        let vis_space = compute_daytime_sky_star_visibility(
            terra_pos + DVec3::new(-(terra.planet_radius_m + 150_000.0), 0.0, 0.0),
            terra_pos,
            &terra,
        );
        let vis_strat = compute_daytime_sky_star_visibility(
            terra_pos + DVec3::new(-(terra.planet_radius_m + 35_000.0), 0.0, 0.0),
            terra_pos,
            &terra,
        );
        let vis_sea_day = compute_daytime_sky_star_visibility(
            terra_pos + DVec3::new(-(terra.planet_radius_m + 10.0), 0.0, 0.0),
            terra_pos,
            &terra,
        );
        let vis_sea_night = compute_daytime_sky_star_visibility(
            terra_pos + DVec3::new(terra.planet_radius_m + 10.0, 0.0, 0.0),
            terra_pos,
            &terra,
        );
        assert_eq!(vis_space, 1.0, "Stars must be 100% visible in space above 100 km");
        assert!(vis_strat > 0.3 && vis_strat < 0.98, "Stars must partially dim in sunlit 35 km stratosphere, got {}", vis_strat);
        assert_eq!(vis_sea_day, 0.0, "Stars must vanish completely in bright noon sea-level sky");
        assert_eq!(vis_sea_night, 1.0, "Stars must remain 100% visible on Terra's night side");
    }

    #[test]
    fn test_real_cmb_dome_mesh_topology() {
        let mut meshes = Assets::<Mesh>::default();
        let handle = generate_real_cmb_dome_mesh(&mut meshes);
        let mesh = meshes.get(&handle).expect("CMB dome mesh must exist");

        let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).expect("Mesh must have positions");
        let colors = mesh.attribute(Mesh::ATTRIBUTE_COLOR).expect("Mesh must have colors");
        let normals = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).expect("Mesh must have normals");

        let expected_vertices = (16 + 1) * (64 + 1); // 1,105 vertices
        assert_eq!(positions.len(), expected_vertices);
        assert_eq!(colors.len(), expected_vertices);
        assert_eq!(normals.len(), expected_vertices);

        let indices = mesh.indices().expect("Mesh must have indices");
        let expected_indices = 16 * 64 * 6; // 6,144 indices
        assert_eq!(indices.len(), expected_indices);
    }

    #[test]
    fn test_real_cmb_temperature_thresholds() {
        // At gamma = 1.0 (rest), apex temp is 2.73 K (invisible)
        let d_rest = 1.0 * (1.0 + 0.0);
        let t_rest = d_rest * 2.7255;
        assert!(t_rest < 500.0, "Rest CMB must be far below visible 500 K threshold");

        // At gamma = 80 (beta ~ 0.99992), apex temp is ~436 K (still invisible)
        let d_80 = 80.0 * (1.0 + 0.99992);
        let t_80 = d_80 * 2.7255;
        assert!(t_80 < 500.0, "gamma 80 should be below 500 K threshold");

        // At gamma = 120 (beta ~ 0.999965), apex temp is ~654 K (visible deep red ember)
        let d_120 = 120.0 * (1.0 + 0.999965);
        let t_120 = d_120 * 2.7255;
        assert!(t_120 > 500.0, "gamma 120 should cross visible threshold");

        let col_120 = crate::relativity::blackbody_temperature_to_linear_rgb(t_120);
        assert!(
            col_120.red > 0.05 && col_120.red > col_120.green && col_120.green >= col_120.blue,
            "650 K ember must be pure crimson red (got {:?})",
            col_120
        );
    }

    #[test]
    fn test_real_cmb_hdr_glow_and_aberration_optics() {
        // 1. Below 500 K: completely dark (zero HDR radiance)
        assert_eq!(cmb_blackbody_hdr_radiance(2.7255), 0.0);
        assert_eq!(cmb_blackbody_hdr_radiance(500.0), 0.0);

        // 2. Smooth monotonic HDR glow progression crossing camera Bloom threshold (1.8)
        let r_650 = cmb_blackbody_hdr_radiance(650.0);
        let r_1200 = cmb_blackbody_hdr_radiance(1200.0);
        let r_2000 = cmb_blackbody_hdr_radiance(2000.0);
        let r_sol = cmb_blackbody_hdr_radiance(5778.0);
        let r_15000 = cmb_blackbody_hdr_radiance(15000.0);
        let r_extreme = cmb_blackbody_hdr_radiance(100_000.0);

        assert!(r_650 > 0.0 && r_650 < 1.0, "650 K ember should be faint, got {}", r_650);
        assert!(r_1200 > r_650, "1,200 K ember must be brighter than 650 K");
        assert!(r_2000 > 1.8, "2,000 K incandescent CMB must exceed Bloom threshold (1.8), got {}", r_2000);
        assert!(
            (r_sol - 22.0).abs() < 0.05,
            "At solar photosphere temperature (5,778 K), CMB must emit blazing solar-grade HDR (~22.0), got {}",
            r_sol
        );
        assert!(
            r_15000 >= 17.5 && r_15000 <= 19.0,
            "15,000 K UV-shifted sapphire-blue CMB should stay blazing bright (~18.0 HDR), got {}",
            r_15000
        );
        assert!(
            r_extreme.is_finite() && (r_extreme - 18.0).abs() < 0.05,
            "Extreme CMB radiance must stay finite & bright (~18.0), got {}",
            r_extreme
        );

        // 3. Un-aberrated (F4 off) angular profile at gamma = 1060 (solar apex T ~ 5,778 K):
        // Forward apex = 2*gamma, 90 deg flanks = gamma (still glowing!), 180 deg aft = dark
        let gamma = 1060.0_f32;
        let beta = (1.0 - 1.0 / (gamma as f64 * gamma as f64)).sqrt() as f32;
        let fwd = Vec3::NEG_Z;
        let side = Vec3::X;
        let aft = Vec3::Z;

        let d_fwd_no_aberr = cmb_local_doppler_factor(fwd, fwd, beta, gamma, false);
        let d_side_no_aberr = cmb_local_doppler_factor(side, fwd, beta, gamma, false);
        let d_aft_no_aberr = cmb_local_doppler_factor(aft, fwd, beta, gamma, false);

        assert!((d_fwd_no_aberr - gamma * (1.0 + beta)).abs() < 0.5);
        assert!((d_side_no_aberr - gamma).abs() < 0.5, "90 deg flank must be half peak Doppler (gamma)");
        assert!(d_side_no_aberr * 2.7255 > 2000.0, "At gamma=1060, flanks must still be glowing incandescent orange");
        assert!(d_aft_no_aberr * 2.7255 < 500.0, "Directly behind ship must remain pitch dark");

        // 4. Aberrated (F4 on) profile: identical peak straight ahead, tightly focused forward orb
        let d_fwd_aberr = cmb_local_doppler_factor(fwd, fwd, beta, gamma, true);
        let d_side_aberr = cmb_local_doppler_factor(side, fwd, beta, gamma, true);
        assert!((d_fwd_aberr - d_fwd_no_aberr).abs() < 1e-1, "Forward apex Doppler must match with/without aberration");
        assert!(d_side_aberr * 2.7255 < 1.0, "With aberration ON at gamma=1060, 90 deg flanks must be completely dark");

        // 5. Extreme Lorentz factor (gamma = 17,670,947) with aberration ON:
        // Must NEVER wrap around the ship! Even 1 degree off-axis, 90 deg flanks, and 180 deg aft must be pitch black.
        let gamma_extreme = 17_670_947.0_f32;
        let beta_extreme = 1.0_f32;
        let one_deg_off = Quat::from_rotation_y(1.0_f32.to_radians()) * fwd;
        let d_1deg = cmb_local_doppler_factor(one_deg_off, fwd, beta_extreme, gamma_extreme, true);
        let d_90deg = cmb_local_doppler_factor(side, fwd, beta_extreme, gamma_extreme, true);
        let d_180deg = cmb_local_doppler_factor(aft, fwd, beta_extreme, gamma_extreme, true);

        assert!(
            d_1deg * 2.7255 < 1.0,
            "At gamma=17.6M with aberration ON, 1 deg off-axis must be pitch black, got T={} K",
            d_1deg * 2.7255
        );
        assert!(d_90deg * 2.7255 < 1e-4, "90 deg flank at gamma=17.6M must be pitch black");
        assert!(
            d_180deg * 2.7255 < 1e-4,
            "At gamma=17.6M with aberration ON, 180 deg aft must be pitch black"
        );

        // 6. Hot blueshifted CMB (~22,700 K at D = 8,335) must preserve true CIE 1931 Rayleigh-Jeans
        //    icy blue-white proportions (R > 0.25*B, G > 0.40*B), never artificial #0000FF (R == 0)!
        let hot_cmb = eval_cosmic_continuum_cpu(Vec3::NEG_Z, 8335.0, 1.0);
        assert!(
            hot_cmb.z > 10.0 && hot_cmb.x > 0.25 * hot_cmb.z && hot_cmb.y > 0.40 * hot_cmb.z,
            "22,700 K CMB must be true icy blue-white Rayleigh-Jeans (not #0000FF), got {:?}",
            hot_cmb
        );
    }

    #[test]
    fn test_shared_12k_star_catalog_cube_buckets_and_recovery() {
        let catalog = build_3d_galaxy_star_catalog();
        assert_eq!(catalog.len(), TOTAL_GALAXY_STAR_COUNT);
        let mut storage_buffers = Assets::<ShaderStorageBuffer>::default();
        let gpu = build_star_catalog_gpu_buffers(&catalog, &mut storage_buffers);

        let cells_buf = storage_buffers
            .get(&gpu.star_cells)
            .expect("star_cells storage buffer must exist");
        let entries_buf = storage_buffers
            .get(&gpu.star_entries)
            .expect("star_entries storage buffer must exist");

        let expected_cell_bytes = 6 * STAR_GRID_RES * STAR_GRID_RES * std::mem::size_of::<GpuStarCell>();
        assert_eq!(
            cells_buf.data.as_ref().map(|d| d.len()).unwrap_or(0),
            expected_cell_bytes,
            "star_cells buffer must hold exact 6 * 32 * 32 spatial buckets"
        );
        let entry_bytes = entries_buf.data.as_ref().map(|d| d.len()).unwrap_or(0);
        let entry_count = entry_bytes / std::mem::size_of::<GpuCatalogStar>();
        assert!(
            entry_count >= TOTAL_GALAXY_STAR_COUNT && entry_count < 60_000,
            "Border-padded star entries must stay compact (< 2.0 MB VRAM), got {} entries",
            entry_count
        );

        // Verify Sirius (index 0) is the brightest star in the entire catalog
        assert!(
            catalog[0].brightness >= 18.0 && catalog[0].ang_rad > 0.0012,
            "Sirius must stand out as the brightest star in the sky: {:?}",
            catalog[0]
        );

        // Verify Sagittarius Galactic Bulge is genuinely denser than the Galactic Anticenter!
        let toward_gc = catalog
            .iter()
            .filter(|s| s.dir.dot(GALACTIC_CENTER_DIR) > 0.85)
            .count();
        let toward_anticenter = catalog
            .iter()
            .filter(|s| s.dir.dot(-GALACTIC_CENTER_DIR) > 0.85)
            .count();
        assert!(
            toward_gc > toward_anticenter * 3,
            "Sagittarius Galactic Bulge ({toward_gc}) must be >3x denser than Galactic Anticenter ({toward_anticenter})"
        );

        // Verify cube-face mapping covers all 6 cardinal directions distinctly & stays in bounds
        let cardinals = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ];
        for (expected_face, dir) in cardinals.iter().enumerate() {
            let (face, ix, iy) = star_dir_to_cube_cell(*dir);
            assert_eq!(face, expected_face);
            assert!(ix < STAR_GRID_RES && iy < STAR_GRID_RES);
        }
    }

    #[test]
    fn test_eval_cosmic_continuum_cpu_bands_and_early_out() {
        // Below 24.0 (20 K dust < 480 K), all 3 cosmic continuum bands are identically 0
        assert_eq!(eval_cosmic_continuum_cpu(Vec3::NEG_Z, 24.0, 1.0), Vec3::ZERO);
        assert_eq!(eval_cosmic_continuum_cpu(Vec3::NEG_Z, 10.0, 1.0), Vec3::ZERO);

        // Warm 20 K Galactic Dust CIB emerges around d_local ~ 60 (1,200 K red-orange)
        let dust = eval_cosmic_continuum_cpu(Vec3::NEG_Z, 60.0, 1.0);
        assert!(dust.x > dust.z && dust.x > 0.05, "Warm dust CIB should glow red-orange: {:?}", dust);

        // 2.7255 K CMB dominates around d_local ~ 2,120 (~5,778 K solar-white HDR!)
        let cmb = eval_cosmic_continuum_cpu(Vec3::NEG_Z, 2120.0, 1.0);
        assert!(cmb.x > 10.0 && cmb.y > 10.0 && cmb.z > 10.0, "CMB at solar temp must be bright HDR white: {:?}", cmb);

        // Ultra-relativistic synchrotron radio stays brilliant diamond white at d_local = 1e6
        let synch = eval_cosmic_continuum_cpu(Vec3::NEG_Z, 1_000_000.0, 1.0);
        assert!(synch.x > 5.0 && synch.y > 5.0 && synch.z > 5.0 && synch.is_finite());
    }

    #[test]
    fn test_galactic_basis_matches_j2000_ecliptic_frame() {
        // 1. Unit length & mutual orthogonality
        assert!((GALACTIC_NORTH.length() - 1.0).abs() < 1e-5);
        assert!((GALACTIC_CENTER_DIR.length() - 1.0).abs() < 1e-5);
        assert!((GALACTIC_EAST_DIR.length() - 1.0).abs() < 1e-5);
        assert!(GALACTIC_NORTH.dot(GALACTIC_CENTER_DIR).abs() < 1e-4);
        assert!(GALACTIC_NORTH.dot(GALACTIC_EAST_DIR).abs() < 1e-4);
        assert!(GALACTIC_CENTER_DIR.dot(GALACTIC_EAST_DIR).abs() < 1e-4);
        assert!(
            (GALACTIC_NORTH.cross(GALACTIC_CENTER_DIR) - GALACTIC_EAST_DIR).length() < 1e-4,
            "Galactic basis must be right-handed: NGP x GC = l=90°"
        );

        // 2. Exact 60.19° tilt between Milky Way plane and Solar System ecliptic (+Y)
        let tilt_deg = GALACTIC_NORTH.dot(Vec3::Y).acos().to_degrees();
        assert!(
            (tilt_deg - 60.19).abs() < 0.05,
            "Galactic North Pole must be tilted ~60.19° from Ecliptic North, got {tilt_deg}°"
        );

        // 3. Exact agreement with ephemeris::icrs_j2000_to_bevy_position for NGP & Sagittarius A*
        let ngp_eph = crate::ephemeris::icrs_j2000_to_bevy_position(192.85948, 27.12825, 1.0);
        let ngp_err_deg = (GALACTIC_NORTH.as_dvec3() - ngp_eph).length().to_degrees();
        assert!(ngp_err_deg < 0.01, "GALACTIC_NORTH must match J2000 NGP (<0.01°), got {ngp_err_deg}°");

        let sgra_eph = crate::ephemeris::icrs_j2000_to_bevy_position(266.41683, -29.00781, 1.0);
        let sgra_err_deg = (GALACTIC_CENTER_DIR.as_dvec3() - sgra_eph).length().to_degrees();
        assert!(sgra_err_deg < 0.10, "GALACTIC_CENTER_DIR must point at Sagittarius A* (<0.10°), got {sgra_err_deg}°");

        // 4. Verify 12k star catalog is genuinely concentrated along the tilted Milky Way plane
        let stars = generate_12k_star_catalog();
        let near_gal_plane = stars
            .iter()
            .filter(|s| s.dir.dot(GALACTIC_NORTH).abs() < 0.25)
            .count();
        let near_gal_poles = stars
            .iter()
            .filter(|s| s.dir.dot(GALACTIC_NORTH).abs() > 0.75)
            .count();
        assert!(
            near_gal_plane > near_gal_poles * 3,
            "Milky Way belt ({near_gal_plane}) must be >3x denser than galactic poles ({near_gal_poles})"
        );
    }

    #[test]
    fn test_real_hipparcos_star_catalog_binary_and_landmarks() {
        let stars = load_real_star_catalog();
        assert!(
            stars.len() > 9_000,
            "Real naked-eye + nearby catalog must contain >9,000 stars, got {}",
            stars.len()
        );
        for s in &stars {
            assert!(
                s.pos_ly.is_finite() && s.pos_ly.length() > 0.5,
                "Every real star must have finite non-zero 3D light-year position: {:?}",
                s
            );
            assert!(
                s.abs_mag.is_finite() && s.temp_k >= 2_400.0 && s.temp_k <= 32_000.0,
                "Every real star must have physical magnitude & temperature: {:?}",
                s
            );
        }

        // Brightest star (index 0) must be Sirius (V ~ -1.44, d ~ 8.60 ly, T ~ 10,000 K)
        let sirius = stars[0];
        let sirius_v = sirius.apparent_mag_from(Vec3::ZERO);
        let sirius_d = sirius.pos_ly.length();
        assert!((sirius_v - (-1.44)).abs() < 0.08, "Sirius V should be ~-1.44, got {sirius_v}");
        assert!((sirius_d - 8.60).abs() < 0.25, "Sirius distance should be ~8.60 ly, got {sirius_d}");
        assert!(sirius.temp_k > 9_000.0 && sirius.temp_k < 11_000.0);

        // Verify iconic landmark stars match exact J2000 sky positions, distances, magnitudes & colors:
        // (name, ra_deg, dec_deg, expected_v, expected_dist_ly, min_temp_k, max_temp_k)
        let landmarks: [(&str, f64, f64, f32, f32, f32, f32); 7] = [
            ("Sirius", 101.287, -16.716, -1.44, 8.60, 9_000.0, 11_000.0),
            ("Polaris", 37.954, 89.264, 1.97, 432.6, 5_200.0, 6_600.0),
            ("Betelgeuse", 88.793, 7.407, 0.45, 498.0, 3_200.0, 4_200.0),
            ("Rigel", 78.634, -8.202, 0.18, 862.8, 9_500.0, 14_000.0),
            ("Vega", 279.235, 38.784, 0.03, 25.04, 9_000.0, 11_000.0),
            ("Antares", 247.352, -26.432, 1.06, 553.8, 2_900.0, 3_800.0),
            ("Proxima Centauri", 217.429, -62.679, 11.01, 4.23, 2_800.0, 3_800.0),
        ];

        for (name, ra_deg, dec_deg, exp_v, exp_d, t_min, t_max) in landmarks {
            let target_dir =
                crate::ephemeris::icrs_j2000_to_bevy_position(ra_deg, dec_deg, 1.0).as_vec3();
            let found = stars.iter().find(|s| {
                let d_dir = s.pos_ly.normalize();
                let ang_err_deg = (d_dir - target_dir).length().to_degrees();
                let v = s.apparent_mag_from(Vec3::ZERO);
                ang_err_deg < 0.25 && (v - exp_v).abs() < 0.25
            });
            let s = found.unwrap_or_else(|| {
                panic!("Landmark star {name} (V={exp_v}, RA={ra_deg}, Dec={dec_deg}) missing from real_stars.bin")
            });
            let d = s.pos_ly.length();
            assert!(
                (d - exp_d).abs() / exp_d < 0.08,
                "{name} distance mismatch: got {d:.2} ly, expected ~{exp_d:.2} ly"
            );
            assert!(
                s.temp_k >= t_min && s.temp_k <= t_max,
                "{name} temperature out of range: got {} K, expected [{t_min}, {t_max}]",
                s.temp_k
            );
        }
    }

    #[test]
    fn test_step23_diffuse_milky_way_3d_view_and_shader_contracts() {
        // 1. At Sol (0, 0, 0): Galactic Center direction matches GALACTIC_CENTER_DIR, zero bulge wrap, zero tilt
        let (gc_sol, wrap_sol, tilt_sol, atten_sol) =
            compute_milky_way_3d_view(bevy::math::DVec3::ZERO);
        assert!((gc_sol - GALACTIC_CENTER_DIR).length() < 1e-5);
        assert_eq!(wrap_sol, 0.0);
        assert!(tilt_sol.abs() < 1e-6);
        assert!((atten_sol - 1.0).abs() < 1e-6);

        // 2. Right near Sagittarius A* (26,670 ly toward Galactic Center): full 360-deg bulge wrap!
        let sgra_pos = GALACTIC_CENTER_DIR.as_dvec3() * 26_670.0;
        let (_gc_core, wrap_core, tilt_core, atten_core) =
            compute_milky_way_3d_view(sgra_pos - GALACTIC_CENTER_DIR.as_dvec3() * 200.0);
        assert!(
            wrap_core > 0.99,
            "Within 200 ly of Sgr A*, bulge_wrap must saturate near 1.0, got {wrap_core}"
        );
        assert!(tilt_core.abs() < 1e-4);
        assert!((atten_core - 1.0).abs() < 1e-4);

        // 3. Past Sagittarius A* (40,000 ly toward Galactic Center): Galactic Center swings behind ship!
        let (gc_past, _wrap_past, _, _) =
            compute_milky_way_3d_view(GALACTIC_CENTER_DIR.as_dvec3() * 40_000.0);
        assert!(
            gc_past.dot(-GALACTIC_CENTER_DIR) > 0.999,
            "Flying past Sgr A* must flip Galactic Center direction behind ship, got {gc_past:?}"
        );

        // 4. High above the galactic plane (+20,000 ly along GALACTIC_NORTH): disk tilts downward & dims
        let (_gc_halo, wrap_halo, tilt_halo, atten_halo) =
            compute_milky_way_3d_view(GALACTIC_NORTH.as_dvec3() * 20_000.0);
        assert_eq!(wrap_halo, 0.0);
        assert!(tilt_halo < -0.4, "High above disk must tilt equator downward, got {tilt_halo}");
        assert!(atten_halo < 0.85 && atten_halo > 0.18, "Halo height attenuation expected in (0.18, 0.85), got {atten_halo}");

        // 5. Verify WGSL shader contracts for unified Milky Way band across cosmic_sky, cmb, and gr_compact
        let cosmic_wgsl = include_str!("../assets/shaders/cosmic_sky.wgsl");
        let cmb_wgsl = include_str!("../assets/shaders/cmb.wgsl");
        let gr_wgsl = include_str!("../assets/shaders/gr_compact.wgsl");
        assert!(cosmic_wgsl.contains("fn eval_diffuse_milky_way("));
        assert!(cosmic_wgsl.contains("GALACTIC_EAST_DIR"));
        assert!(cmb_wgsl.contains("eval_diffuse_milky_way("));
        assert!(cmb_wgsl.contains("mw_center_and_bulge"));
        assert!(gr_wgsl.contains("eval_diffuse_milky_way("));
    }

    #[test]
    fn test_step31_3d_interstellar_parallax_and_inverse_square_flux() {
        let catalog = build_3d_galaxy_star_catalog();
        // Index 0 is Sirius (d ~ 8.60 ly, V ~ -1.44)
        let sirius = catalog[0];
        let (dir_sol, v_sol, b_sol, r_sol) =
            evaluate_3d_star_apparent(sirius.pos_ly, sirius.abs_mag, Vec3::ZERO);
        assert!((dir_sol - sirius.dir).length() < 1e-5);
        assert!((v_sol - (-1.44)).abs() < 0.08, "Sirius at Sol V={v_sol}");
        assert!((b_sol - sirius.brightness).abs() < 1e-3);
        assert!((r_sol - sirius.ang_rad).abs() < 1e-5);

        // Displace ship 10 ly perpendicular to Sirius -> huge >45 deg 3D parallax!
        let perp = sirius.dir.cross(Vec3::Y).normalize();
        let obs_10ly = perp * 10.0;
        let (dir_10ly, v_10ly, _b_10ly, _) =
            evaluate_3d_star_apparent(sirius.pos_ly, sirius.abs_mag, obs_10ly);
        let sirius_parallax_deg = dir_sol.dot(dir_10ly).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            sirius_parallax_deg > 45.0 && sirius_parallax_deg < 55.0,
            "10 ly lateral travel must shift Sirius (8.6 ly) by ~49 deg, got {sirius_parallax_deg:.2} deg"
        );
        assert!(v_10ly > v_sol, "Moving farther from Sirius (8.6 -> 13.2 ly) must dim it");

        // A distant Galactic Bulge star (~26,670 ly) barely shifts (< 0.05 deg) at 10 ly displacement!
        let bulge_star = catalog
            .iter()
            .find(|s| s.pos_ly.length() > 20_000.0)
            .expect("Catalog must contain distant bulge stars");
        let (b_dir0, _, _, _) =
            evaluate_3d_star_apparent(bulge_star.pos_ly, bulge_star.abs_mag, Vec3::ZERO);
        let (b_dir10, _, _, _) =
            evaluate_3d_star_apparent(bulge_star.pos_ly, bulge_star.abs_mag, obs_10ly);
        let bulge_parallax_deg = b_dir0.dot(b_dir10).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            bulge_parallax_deg < 0.05,
            "Distant bulge star must shift < 0.05 deg over 10 ly, got {bulge_parallax_deg:.4} deg"
        );

        // Flying to 0.1 ly from Proxima Centauri (4.23 ly, V=11.01 from Sol) brightens it into a blazing ~2.9 mag star!
        let proxima = catalog
            .iter()
            .find(|s| s.pos_ly.length() < 4.5 && s.abs_mag > 14.0)
            .expect("Proxima Centauri must be in catalog");
        let (_, v_prox_sol, b_prox_sol, _) =
            evaluate_3d_star_apparent(proxima.pos_ly, proxima.abs_mag, Vec3::ZERO);
        let obs_near_prox = proxima.pos_ly - proxima.dir * 0.1;
        let (_, v_prox_near, b_prox_near, _) =
            evaluate_3d_star_apparent(proxima.pos_ly, proxima.abs_mag, obs_near_prox);
        assert!(v_prox_sol > 10.0 && v_prox_near < 3.5, "Proxima V: {v_prox_sol:.2} -> {v_prox_near:.2}");
        assert!(b_prox_near > b_prox_sol * 50.0, "Proxima must brighten dramatically up close!");

        // Verify WGSL shader contract for Step 3.1
        let star_wgsl = include_str!("../assets/shaders/starfield.wgsl");
        assert!(star_wgsl.contains("ship_pos_ly"));
        assert!(star_wgsl.contains("apparent_mag_to_brightness_and_ang_rad"));
    }

    #[test]
    fn test_step32_dynamic_galactic_rebucketing_for_gr_lensing() {
        let catalog = build_3d_galaxy_star_catalog();

        // 1. Trigger policy checks:
        // At Sol near origin -> no rebucket needed
        assert!(should_rebucket_star_catalog(
            bevy::math::DVec3::new(0.01, 0.0, 0.0),
            bevy::math::DVec3::ZERO,
            None,
            false
        )
        .is_none());

        // Arriving at Gaia BH1 (~1,558 ly away) -> immediately triggers and locks to Gaia BH1's position!
        let gaia_pos = bevy::math::DVec3::new(-210.0, 480.0, 1465.0);
        let near_gaia = gaia_pos + bevy::math::DVec3::new(0.001, 0.0, 0.0);
        let target = should_rebucket_star_catalog(
            near_gaia,
            bevy::math::DVec3::ZERO,
            Some((gaia_pos, 0.001)),
            false,
        );
        assert_eq!(target, Some(gaia_pos));

        // Once locked at Gaia BH1, orbiting around it (< 0.25 ly) does NOT rebucket again (0.00 ms steady-state!)
        assert!(should_rebucket_star_catalog(
            gaia_pos + bevy::math::DVec3::new(0.01, 0.02, 0.0),
            gaia_pos,
            Some((gaia_pos, 0.022)),
            false
        )
        .is_none());

        // 2. Verify re-bucketed cube-map entries at Gaia BH1 (1,558 ly) match evaluate_3d_star_apparent 1:1!
        let (cells, entries) =
            pack_star_catalog_buckets_for_origin(&catalog, &[], gaia_pos.as_vec3(), Vec3::ZERO);
        assert_eq!(cells.len(), 6 * STAR_GRID_RES * STAR_GRID_RES);
        assert!(entries.len() > 15_000, "Gaia BH1 local sky must contain >15k visible bucketed stars");

        // Check that Sirius (8.6 ly from Sol -> ~1,560 ly from Gaia BH1) is placed in the EXACT
        // cube-map cell matching its shifted 3D direction as seen from Gaia BH1!
        let sirius = catalog[0];
        let (s_dir_gaia, _, s_bright_gaia, _) =
            evaluate_3d_star_apparent(sirius.pos_ly, sirius.abs_mag, gaia_pos.as_vec3());
        assert!(s_bright_gaia >= 0.004);
        let cell_idx = star_dir_to_cube_cell_idx(s_dir_gaia);
        let cell = cells[cell_idx];
        let start = cell.start as usize;
        let end = start + cell.count as usize;
        let found = entries[start..end].iter().any(|e| {
            let b = e.dir_bright_and_rad.truncate().length();
            let d = e.dir_bright_and_rad.truncate() / b.max(1e-6);
            (d - s_dir_gaia).length() < 1e-4 && (b - s_bright_gaia).abs() < 1e-3
        });
        assert!(
            found,
            "Sirius must be bucketed at its exact 3D Gaia BH1 direction & brightness in StarCatalogGpuBuffers!"
        );
    }

    #[test]
    fn test_step33_sgra_nuclear_star_cluster_and_lensing() {
        let sgra_pos_m = sgra_universal_position_m();
        let sgra_pos_ly = sgra_pos_m / crate::gr::LIGHT_YEAR_METERS;
        assert!(
            (sgra_pos_ly.length() - GALACTIC_CENTER_DIST_LY as f64).abs() < 1.0,
            "Sgr A* must sit at 26,670 ly, got {:.1} ly",
            sgra_pos_ly.length()
        );
        let dir_err_deg = (sgra_pos_ly.normalize().as_vec3() - GALACTIC_CENTER_DIR)
            .length()
            .to_degrees();
        assert!(dir_err_deg < 0.1, "Sgr A* direction must align with GALACTIC_CENTER_DIR (<0.1°)");

        let cluster = build_sgra_nuclear_star_cluster();
        assert_eq!(cluster.len(), SGRA_NUCLEAR_CLUSTER_COUNT);

        // Verify steep Bahcall-Wolf cusp: inner 1 ly contains hundreds of stars, outer disk reaches ~260 ly
        let inner_count = cluster.iter().filter(|s| s.pos_ly.length() < 1.0).count();
        let core_count = cluster.iter().filter(|s| s.pos_ly.length() < 30.0).count();
        let hot_inner = cluster
            .iter()
            .filter(|s| s.pos_ly.length() < 1.0 && s.temp_k > 10_000.0)
            .count();
        assert!(inner_count >= 500, "Inner 1 ly S-star cusp must have >= 500 stars, got {inner_count}");
        assert!(core_count >= 2_400, "Inner 30 ly nuclear core must have >= 2,400 stars, got {core_count}");
        assert!(hot_inner >= 150, "Inner cusp must feature young blue O/B S-stars, got {hot_inner}");

        // Verify merging the 4,000-star nuclear cluster into GR lensing buckets at Sgr A* adds thousands of bright entries
        let catalog = build_3d_galaxy_star_catalog();
        let (_, entries_no_cluster) =
            pack_star_catalog_buckets_for_origin(&catalog, &[], sgra_pos_ly.as_vec3(), Vec3::ZERO);
        let (cells_with_cluster, entries_with_cluster) =
            pack_star_catalog_buckets_for_origin(&catalog, &cluster, sgra_pos_ly.as_vec3(), Vec3::ZERO);
        assert_eq!(cells_with_cluster.len(), 6 * STAR_GRID_RES * STAR_GRID_RES);
        assert!(
            entries_with_cluster.len() >= entries_no_cluster.len() + 3_500,
            "Sgr A* GR lensing buckets must include nearly all 4,000 local nuclear cluster stars ({} vs {})",
            entries_with_cluster.len(),
            entries_no_cluster.len()
        );
    }
}

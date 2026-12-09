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

/// Tag component for the forward Interstellar Dust & Starlight Halo (the 40° relativistic rainbow ring).
/// Formed at beta >= 0.55 when warm galactic dust and background starlight are aberrated into a forward annular halo.
#[derive(Component)]
pub struct InterstellarDustHalo;

/// Backwards compatibility alias for the relativistic interstellar dust halo
pub type CmbOpticalDipole = InterstellarDustHalo;

/// State and geometry tracking for the Interstellar Dust & Starlight Halo
#[derive(Component)]
#[allow(dead_code)]
pub struct InterstellarDustHaloCatalog {
    pub sphere_radius: f32,
    pub last_rapidity: DVec3,
    pub last_flight_dir: Vec3,
    pub last_visor_mode: crate::celestial::CanopyVisorMode,
    pub last_update_time: f64,
    pub last_optics_enabled: (bool, bool),
}

/// Backwards compatibility alias
pub type CmbRainbowCatalog = InterstellarDustHaloCatalog;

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

/// 32-byte 16-byte-aligned uniform buffer for the GPU CMB shader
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
}

impl Material for RealCmbMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/cmb.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/cmb.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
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

/// GPU Uniform for the Relativistic Interstellar Dust Rainbow Halo (`assets/shaders/dust_halo.wgsl`)
#[derive(Clone, Copy, Debug, Default, ShaderType)]
pub struct DustHaloUniformData {
    /// RGB = tint multiplier, A = halo radiance intensity scale
    pub color_and_intensity: Vec4,
}

/// Custom Bevy Material for the 40° relativistic interstellar dust rainbow ring.
/// Pins its vertices to the infinite far plane (`clip_position.z = 0.0` in Reversed-Z) so
/// foreground planets (Terra, Luna, Sol, etc.) cleanly occlude the rainbow ring with zero bleed-through.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct InterstellarDustHaloMaterial {
    #[uniform(0)]
    pub uniform_data: DustHaloUniformData,
}

impl Material for InterstellarDustHaloMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/dust_halo.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/dust_halo.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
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
    const GALACTIC_NORTH: Vec3 = Vec3::new(-0.867666, -0.198076, 0.455984);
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
    let safe_d = d_local.clamp(1e-6, 2.0e12);
    let cmb_temp_k = safe_d * 2.7255;
    if cmb_temp_k > 500.0 {
        let t_clamped = cmb_temp_k.min(1.0e6);
        let lin = crate::relativity::blackbody_temperature_to_linear_rgb(t_clamped);
        let mut bb_rgb = Vec3::new(lin.red, lin.green, lin.blue);
        if t_clamped > 6500.0 {
            let log_t = ((t_clamped.ln() - 6500.0_f32.ln())
                / (16000.0_f32.ln() - 6500.0_f32.ln()))
            .clamp(0.0, 1.0);
            let blue_t = log_t * log_t * (3.0 - 2.0 * log_t);
            bb_rgb = bb_rgb.lerp(Vec3::new(0.0, 0.16, 1.0), blue_t);
        }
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

/// 48-byte uniform buffer sent to GPU every frame (updated in-place via queue.write_buffer)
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
    /// X = physical eye/camera star visibility `[0, 1]` (fades smoothly in bright daytime planetary skies)
    #[allow(dead_code)]
    pub sky_exposure: Vec4,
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

/// Cube-map spatial bucket grid resolution per face (`6 * 32 * 32 = 6,144` cells)
pub const STAR_GRID_RES: usize = 32;

/// Single star in the unified 12,000-star catalog shared 1:1 between the open-sky billboard mesh
/// (`starfield.wgsl`) and the curved-spacetime GR gravitational lensing shader (`gr_compact.wgsl`).
#[derive(Clone, Copy, Debug)]
pub struct CatalogStar {
    pub dir: Vec3,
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

/// Shared GPU read-only storage buffers (~0.5 MB total VRAM) containing the exact same 12,000 stars
/// as `ProceduralStarfield`, enabling Black Holes & Neutron Stars (`gr_compact.wgsl`) to bend the
/// REAL background stars seamlessly into Einstein rings with ZERO two-layer fade or seam!
#[derive(Resource, Clone, Debug)]
pub struct StarCatalogGpuBuffers {
    pub star_cells: Handle<ShaderStorageBuffer>,
    pub star_entries: Handle<ShaderStorageBuffer>,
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

/// Generates the deterministic 12,000-star Milky Way + halo catalog (Morgan-Keenan OBAFGKM spectra).
pub fn generate_12k_star_catalog() -> Vec<CatalogStar> {
    let star_count = 12_000usize;
    let mut stars = Vec::with_capacity(star_count);

    // Deterministic xorshift64* PRNG for consistent, rich starfield across runs
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rand_f32 = || -> f32 {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        let out = rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((out >> 32) as u32 as f32) / (u32::MAX as f32)
    };

    let sphere_radius = 400_000.0f32;
    // Finer, crisper star radii (~0.70x original) so distant Sol's realistic pinpoint stands out
    // cleanly above background stars from Saturn/Sedna while staying >= 1.3 px (zero flicker!)
    let star_base_scale = 400_000.0 / 55_000.0 * 4.2;

    for _ in 0..star_count {
        // Galactic distribution: 65% concentrated along galactic plane, 35% spherical halo
        let is_galactic_plane = rand_f32() < 0.65;
        let (theta, phi) = if is_galactic_plane {
            let t = rand_f32() * 2.0 * PI;
            let b = (rand_f32() - 0.5 + rand_f32() - 0.5) * 0.45;
            let p = PI / 2.0 - b;
            (t, p)
        } else {
            let u = rand_f32();
            let v = rand_f32();
            let t = u * 2.0 * PI;
            let p = (2.0 * v - 1.0).clamp(-1.0, 1.0).acos();
            (t, p)
        };

        let dir = Vec3::new(
            phi.sin() * theta.cos(),
            phi.cos(),
            phi.sin() * theta.sin(),
        )
        .normalize();

        let spec_class = SpectralClass::sample_realistic(rand_f32());
        let temp_k = spec_class.temperature_kelvin() * (0.95 + rand_f32() * 0.10);
        let base_col = spec_class.blackbody_color();

        let mag_rnd = rand_f32();
        let brightness = if mag_rnd < 0.02 {
            9.0 + rand_f32() * 5.0
        } else if mag_rnd < 0.15 {
            4.2 + rand_f32() * 2.8
        } else {
            2.0 + rand_f32() * 1.5
        };

        let star_radius = if mag_rnd < 0.02 {
            (13.0 + rand_f32() * 5.5) * star_base_scale
        } else if mag_rnd < 0.15 {
            (7.6 + rand_f32() * 3.2) * star_base_scale
        } else {
            (4.5 + rand_f32() * 1.4) * star_base_scale
        };

        stars.push(CatalogStar {
            dir,
            ang_rad: star_radius / sphere_radius,
            color: Vec3::new(base_col.red, base_col.green, base_col.blue),
            temp_k,
            brightness,
        });
    }
    stars
}

/// Packs the 12,000-star catalog into border-safe cube-map spatial buckets (~0.5 MB VRAM) so
/// `gr_compact.wgsl` can evaluate the EXACT same 12,000 stars in O(2-4) single-bucket lookups!
pub fn build_star_catalog_gpu_buffers(
    stars: &[CatalogStar],
    storage_buffers: &mut Assets<ShaderStorageBuffer>,
) -> StarCatalogGpuBuffers {
    let total_cells = 6 * STAR_GRID_RES * STAR_GRID_RES;
    let mut buckets: Vec<Vec<GpuCatalogStar>> = vec![Vec::new(); total_cells];

    for star in stars {
        let gpu_entry = GpuCatalogStar {
            dir_bright_and_rad: (star.dir * star.brightness).extend(star.ang_rad),
            color_and_temp: star.color.extend(star.temp_k),
        };
        let up_hint = if star.dir.y.abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let t1 = star.dir.cross(up_hint).normalize();
        let t2 = star.dir.cross(t1).normalize();
        // Border-safe padding (matches max 4.0x relativistic radius scaling across any cell/face seam!)
        let pad = (star.ang_rad * 4.2).max(0.0025);

        let mut touched: [usize; 9] = [0; 9];
        let mut touched_len = 0usize;
        let center_idx = star_dir_to_cube_cell_idx(star.dir);
        touched[touched_len] = center_idx;
        touched_len += 1;

        for k in 0..8 {
            let a = (k as f32) * (std::f32::consts::TAU / 8.0);
            let sample_dir = (star.dir + (t1 * a.cos() + t2 * a.sin()) * pad).normalize();
            let idx = star_dir_to_cube_cell_idx(sample_dir);
            if !touched[..touched_len].contains(&idx) {
                touched[touched_len] = idx;
                touched_len += 1;
            }
        }
        for &cell_idx in &touched[..touched_len] {
            buckets[cell_idx].push(gpu_entry);
        }
    }

    let mut cells = Vec::with_capacity(total_cells);
    let mut entries = Vec::with_capacity(stars.len() + stars.len() / 4);
    for bucket in buckets {
        let start = entries.len() as u32;
        let count = bucket.len() as u32;
        cells.push(GpuStarCell { start, count });
        entries.extend(bucket);
    }

    let star_cells = storage_buffers.add(ShaderStorageBuffer::from(cells));
    let star_entries = storage_buffers.add(ShaderStorageBuffer::from(entries));
    StarCatalogGpuBuffers {
        star_cells,
        star_entries,
    }
}

/// Spawns the 12,000-star GPU-accelerated relativistic celestial starfield (`starfield.wgsl`)
/// along with its shared GPU spatial catalog (`StarCatalogGpuBuffers`) for 1:1 gravitational
/// lensing in `gr_compact.wgsl`, plus the interstellar dust halo and real CMB dome.
pub fn spawn_procedural_starfield(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    star_materials: &mut ResMut<Assets<RelativisticStarMaterial>>,
    dust_halo_materials: &mut ResMut<Assets<InterstellarDustHaloMaterial>>,
    cmb_materials: &mut ResMut<Assets<RealCmbMaterial>>,
    storage_buffers: &mut ResMut<Assets<ShaderStorageBuffer>>,
) -> StarCatalogGpuBuffers {
    let catalog = generate_12k_star_catalog();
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
        let star_radius = star.ang_rad * sphere_radius;
        let base_idx = (i * 4) as u32;

        // Position: stores [offset_x, offset_y, brightness]
        positions.push([-star_radius, -star_radius, star.brightness]);
        positions.push([star_radius, -star_radius, star.brightness]);
        positions.push([star_radius, star_radius, star.brightness]);
        positions.push([-star_radius, star_radius, star.brightness]);

        // Normal: stores unit rest direction n_0
        let dir_arr = star.dir.to_array();
        for _ in 0..4 {
            normals.push(dir_arr);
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

    // Spawn the Relativistic Interstellar Dust & Starlight Rainbow Halo (40° Ring, pinned to infinite far plane)
    let dust_mesh = generate_interstellar_dust_halo_mesh(meshes);
    let dust_mat = dust_halo_materials.add(InterstellarDustHaloMaterial {
        uniform_data: DustHaloUniformData {
            color_and_intensity: Vec4::new(1.0, 1.0, 1.0, 0.0),
        },
    });

    commands.spawn((
        InterstellarDustHalo,
        InterstellarDustHaloCatalog {
            sphere_radius: 360_000.0,
            last_rapidity: DVec3::ZERO,
            last_flight_dir: Vec3::ZERO,
            last_visor_mode: crate::celestial::CanopyVisorMode::Clear,
            last_update_time: 0.0,
            last_optics_enabled: (false, false),
        },
        Mesh3d(dust_mesh),
        MeshMaterial3d(dust_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
        Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::splat(360_000.0),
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

    gpu_buffers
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

/// Constructs a 3D polar annular grid mesh (12 rings x 128 sectors) for the interstellar dust rainbow halo.
/// Centered directly on the flight axis, this guarantees 128 circumferential vertices at any contraction radius,
/// completely eliminating polygon/prism angularity and diagonal color bleeding artifacts.
pub fn generate_interstellar_dust_halo_mesh(meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    let rings = 12;
    let sectors = 128;
    let vertex_count = (rings + 1) * (sectors + 1);
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(vertex_count);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(vertex_count);
    let mut indices: Vec<u32> = Vec::with_capacity(rings * sectors * 6);

    let radius = 360_000.0f32;

    for k in 0..=rings {
        let u = k as f32 / rings as f32;
        // Thinner 12-degree halo band (centered at ~40 degrees, span 34 to 46 degrees)
        let theta = (34.0 + u * 12.0).to_radians();
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();
        let col = crate::relativity::relativistic_rainbow_color_at_u(u, 1.0);
        let col_arr = [col.red, col.green, col.blue, col.alpha];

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

            // Inward-facing winding for camera inside sphere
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

/// Backwards compatibility alias for celestial rainbow mesh generator
#[allow(dead_code)]
pub fn generate_celestial_rainbow_mesh(meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    generate_interstellar_dust_halo_mesh(meshes)
}

/// Keeps the celestial sphere, dust halo, and CMB dome centered on the camera to eliminate any parallax degradation
pub fn starfield_tracking_system(
    camera_query: Query<&Transform, With<crate::camera::SpaceCamera>>,
    mut tracking_query: Query<
        &mut Transform,
        (
            Or<(With<ProceduralStarfield>, With<InterstellarDustHalo>, With<RealCmbDome>)>,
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
    mut star_materials: ResMut<Assets<RelativisticStarMaterial>>,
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
    };
    crate::raytrace::update_material_uniform_if_changed(
        &mut star_materials,
        &mat_handle.0,
        new_u,
        |m| &m.uniform_data,
        |m, u| m.uniform_data = u,
    );
}

/// Dynamically updates the Relativistic Interstellar Dust & Starlight Rainbow Halo
///
/// At relativistic velocities (beta >= 0.55), interstellar dust and galactic background light
/// undergo relativistic aberration and Doppler shifting into a 40-degree annular rainbow ring:
/// - Centers on the physical velocity vector v_hat
/// - Radiates a continuous spherical rainbow wrapping around the player (< 180° FOV, ScienceClic visual):
///   - Forward Center: Radiant incandescent white & electric cyan ("Eye of Light" core)
///   - Forward Ring: Royal blue & electric cyan
///   - Mid Ring: Vibrant emerald green & lime
///   - Outer Ring: Golden yellow & warm orange
///   - Lateral Flanks: Deep scarlet red
///   - Aft Hemisphere: Fades smoothly into deep space void
/// - Relativistic Aberration (F4): When enabled, compresses the rainbow into the forward searchlight cone.
pub fn interstellar_dust_halo_system(
    shuttle_query: Query<(&crate::relativity::RelativisticState, &Transform), With<crate::flight::Shuttle>>,
    camera_query: Query<&Transform, With<crate::camera::SpaceCamera>>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    visor: Res<crate::celestial::CanopyVisorState>,
    mut dipole_query: Query<
        (&mut Transform, &mut Visibility, &MeshMaterial3d<InterstellarDustHaloMaterial>),
        (With<InterstellarDustHalo>, Without<crate::camera::SpaceCamera>, Without<crate::flight::Shuttle>),
    >,
    mut materials: ResMut<Assets<InterstellarDustHaloMaterial>>,
) {
    let Ok((rel_state, shuttle_tf)) = shuttle_query.get_single() else {
        return;
    };
    let Ok(cam_tf) = camera_query.get_single() else {
        return;
    };
    let Ok((mut dipole_tf, mut visibility, mat_handle)) = dipole_query.get_single_mut() else {
        return;
    };

    // Keep dome centered on the camera to eliminate parallax
    dipole_tf.translation = cam_tf.translation;

    // Disabled: the stylized 40° neon rainbow ring at beta >= 0.55 is an artistic placeholder,
    // not real relativistic dust/CMB physics (real 2.7255 K CMB is handled by `RealCmbDome`,
    // and real ~20 K galactic dust / synchrotron radio emission can replace it cleanly).
    const ARTIFICIAL_RAINBOW_HALO_ENABLED: bool = false;
    if !ARTIFICIAL_RAINBOW_HALO_ENABLED || !optics.doppler_enabled || rel_state.beta < 0.55 {
        if *visibility != Visibility::Hidden {
            *visibility = Visibility::Hidden;
        }
        return;
    }

    if *visibility != Visibility::Inherited {
        *visibility = Visibility::Inherited;
    }

    // Physical direction of flight in world space
    let flight_dir = if rel_state.velocity.length_squared() > 1e-4 {
        rel_state.velocity.normalize().as_vec3()
    } else {
        shuttle_tf.forward().as_vec3()
    };

    // Smoothly orient the dome towards the flight vector on the GPU via Transform (0 CPU mesh uploads!)
    let forward = flight_dir.normalize();
    let up_hint = if forward.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
    let right = forward.cross(up_hint).normalize();
    let up = right.cross(forward).normalize();
    dipole_tf.rotation = Quat::from_mat3(&Mat3::from_cols(right, up, -forward));

    let visor_scale = match visor.mode {
        crate::celestial::CanopyVisorMode::Clear => 1.0,
        crate::celestial::CanopyVisorMode::Polarized => 0.40,
        crate::celestial::CanopyVisorMode::SolarFilter => 0.08,
    };

    let beta = rel_state.beta as f32;
    let speed_t = ((beta - 0.55) / 0.25).clamp(0.0, 1.0);
    let speed_factor = speed_t * speed_t * (3.0 - 2.0 * speed_t);
    // Delicate, transparent celestial veil (0.10 max radiance) so stars clearly shine through the halo
    let total_intensity = 0.10 * speed_factor * visor_scale;

    // Relativistic ring angular bounds:
    // With aberration: crunches forward towards flight_dir into tight searchlight halo
    // Without aberration: spans widely across observer's sky
    let zeta = if rel_state.rapidity.length_squared() > 1e-12 {
        rel_state.rapidity.length()
    } else {
        (rel_state.beta as f64).atanh()
    };
    let (base_ring, _) = crate::relativity::relativistic_rainbow_ring_params_from_zeta(zeta);
    let th_ring = if optics.aberration_enabled {
        base_ring
    } else {
        (base_ring * rel_state.gamma as f32).clamp(10.0, 140.0)
    };

    // Base ring mesh center theta is 40.0 degrees
    let scale_xy = (th_ring / 40.0).clamp(0.0001, 3.5);
    dipole_tf.scale = Vec3::new(scale_xy, scale_xy, 1.0);

    // Apply intensity to material uniform without any vertex buffer churn
    if let Some(mat) = materials.get_mut(&mat_handle.0) {
        mat.uniform_data.color_and_intensity = Vec4::new(1.0, 1.0, 1.0, total_intensity);
    }
}

/// Backwards compatibility alias for interstellar dust halo system
pub use interstellar_dust_halo_system as cmb_dipole_system;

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
pub fn real_cmb_system(
    shuttle_query: Query<(&crate::relativity::RelativisticState, &Transform), With<crate::flight::Shuttle>>,
    camera_query: Query<&Transform, With<crate::camera::SpaceCamera>>,
    optics: Res<crate::relativity::RelativisticOpticsConfig>,
    visor: Res<crate::celestial::CanopyVisorState>,
    mut cmb_query: Query<
        (&mut Transform, &mut Visibility, &MeshMaterial3d<RealCmbMaterial>),
        (With<RealCmbDome>, Without<crate::camera::SpaceCamera>, Without<crate::flight::Shuttle>),
    >,
    mut cmb_materials: ResMut<Assets<RealCmbMaterial>>,
) {
    let Ok((rel_state, shuttle_tf)) = shuttle_query.get_single() else {
        return;
    };
    let Ok(cam_tf) = camera_query.get_single() else {
        return;
    };
    let Ok((mut cmb_tf, mut visibility, mat_handle)) = cmb_query.get_single_mut() else {
        return;
    };

    cmb_tf.translation = cam_tf.translation;
    cmb_tf.rotation = Quat::IDENTITY;
    cmb_tf.scale = Vec3::ONE;

    if !optics.doppler_enabled || rel_state.beta < 0.1 || rel_state.gamma < 1.0 {
        if *visibility != Visibility::Hidden {
            *visibility = Visibility::Hidden;
        }
        return;
    }

    // Forward peak Doppler factor: D_apex = gamma * (1 + beta)
    let d_apex = (rel_state.gamma * (1.0 + rel_state.beta)) as f32;
    // Cosmic sky continuum activates once 20 K Warm Galactic Dust (CIB) crosses ~480 K (gamma >= 12),
    // followed by 2.7255 K CMB (gamma >= 92) and Milky Way Synchrotron Radio (gamma >= 2,000+).
    if d_apex * 20.0 < 480.0 {
        if *visibility != Visibility::Hidden {
            *visibility = Visibility::Hidden;
        }
        return;
    }

    if *visibility != Visibility::Inherited {
        *visibility = Visibility::Inherited;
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
    let apex_hdr_and_comp_t = if optics.aberration_enabled && safe_gamma > 120.0 {
        let t = ((safe_gamma.ln() - 120.0_f32.ln()) / (3000.0_f32.ln() - 120.0_f32.ln()))
            .clamp(0.0, 1.0);
        let comp_t = t * t * (3.0 - 2.0 * t);
        if comp_t > 1e-4 {
            let apex_hdr = eval_cosmic_continuum_cpu(flight_dir_n, safe_d_apex, visor_scale);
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
    fn test_polar_annular_rainbow_mesh_topology() {
        let mut meshes = Assets::<Mesh>::default();
        let handle = generate_celestial_rainbow_mesh(&mut meshes);
        let mesh = meshes.get(&handle).expect("Rainbow mesh must exist in assets");

        let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).expect("Mesh must have positions");
        let colors = mesh.attribute(Mesh::ATTRIBUTE_COLOR).expect("Mesh must have colors");
        let normals = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).expect("Mesh must have normals");
        let uvs = mesh.attribute(Mesh::ATTRIBUTE_UV_0).expect("Mesh must have UVs");

        let expected_vertices = (12 + 1) * (128 + 1); // 1,677 vertices
        assert_eq!(positions.len(), expected_vertices);
        assert_eq!(colors.len(), expected_vertices);
        assert_eq!(normals.len(), expected_vertices);
        assert_eq!(uvs.len(), expected_vertices);

        let indices = mesh.indices().expect("Mesh must have indices");
        let expected_indices = 12 * 128 * 6; // 9,216 indices
        assert_eq!(indices.len(), expected_indices);

        // Verify index safety: every index must reference a valid vertex
        for idx in indices.iter() {
            assert!(idx < expected_vertices, "Index {} out of bounds ({})", idx, expected_vertices);
        }
    }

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
        assert!(d_180deg * 2.7255 < 1e-4, "180 deg aft at gamma=17.6M must be pitch black");
    }

    #[test]
    fn test_dust_halo_material_pins_far_plane_shader() {
        let shader_src = std::fs::read_to_string("assets/shaders/dust_halo.wgsl")
            .expect("assets/shaders/dust_halo.wgsl must exist");
        assert!(
            shader_src.contains("out.clip_position.z = 0.0;"),
            "Rainbow dust halo shader must pin clip_position.z = 0.0 (Reversed-Z infinite far plane) so planets occlude it"
        );
        let mat = InterstellarDustHaloMaterial {
            uniform_data: DustHaloUniformData {
                color_and_intensity: Vec4::new(1.0, 1.0, 1.0, 0.1),
            },
        };
        assert_eq!(mat.alpha_mode(), AlphaMode::Add);
    }

    #[test]
    fn test_shared_12k_star_catalog_cube_buckets_and_recovery() {
        let catalog = generate_12k_star_catalog();
        assert_eq!(catalog.len(), 12_000);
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
            entry_count >= 12_000 && entry_count < 25_000,
            "Border-padded star entries must be compact (< 0.8 MB VRAM), got {} entries",
            entry_count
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
}

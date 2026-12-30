use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::mesh::MeshVertexBufferLayoutRef;
use bevy::render::render_resource::{
    AsBindGroup, BlendComponent, BlendFactor, BlendOperation, BlendState, CompareFunction,
    RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError,
};

use super::CanopyVisorMode;

/// Marker component for Sol (The Primary Star)
#[derive(Component)]
pub struct PrimaryStar;

/// Marker component for Sol's atmospheric corona halo
#[derive(Component)]
pub struct SolarCorona;

/// Outer radius multiplier of the radial exponential Solar Corona sphere relative to Sol's photosphere
pub const SOLAR_CORONA_SCALE: f32 = 1.35;

/// Resting uniform linear HDR photosphere tint for each Canopy Visor mode.
/// - Clear (100%): Realistic pure 5,778 K solar white as seen from space (blazing HDR bloom).
/// - Polarized (25%): Neutral-density white-light solar filter (Baader AstroSolar look: pure white photosphere + granulation).
/// - Solar Filter (1% H-Alpha): Deep 656 nm Hydrogen-Alpha crimson-orange observatory view.
pub fn sol_visor_base_hdr(mode: CanopyVisorMode) -> LinearRgba {
    match mode {
        CanopyVisorMode::Clear => LinearRgba::new(24.0, 23.2, 21.8, 1.0),
        CanopyVisorMode::Polarized => LinearRgba::new(4.8, 4.65, 4.4, 1.0),
        CanopyVisorMode::SolarFilter => LinearRgba::new(3.2, 0.55, 0.05, 1.0),
    }
}

/// Resting uniform linear HDR corona tint for each Canopy Visor mode (compact 1.35 R_sol halo).
pub fn sol_corona_visor_base_hdr(mode: CanopyVisorMode) -> LinearRgba {
    match mode {
        CanopyVisorMode::Clear => LinearRgba::new(2.8, 2.65, 2.4, 1.0),
        CanopyVisorMode::Polarized => LinearRgba::new(0.65, 0.62, 0.56, 1.0),
        CanopyVisorMode::SolarFilter => LinearRgba::new(0.0, 0.0, 0.0, 0.0),
    }
}

/// Shared calibrated apparent HDR photosphere tint, CIE optical diffraction glare, and corona fade
/// for luminous stars (`Sol`, `Star S2`, etc.). Used by BOTH `celestial_optics_system` (`sun.wgsl`)
/// and `unified_sky_update_system` (`unified_sky_curved.wgsl`) so curved-lensing handoffs are
/// pixel-for-pixel identical with zero brightness or color pop.
#[derive(Clone, Copy, Debug)]
pub struct StarApparentHdr {
    pub effective_base: LinearRgba,
    pub far_glare_strength: f32,
    pub corona_strength: f32,
    pub eq_dist_ly: f64,
}

pub fn compute_star_apparent_hdr(
    star_radius_m: f64,
    rest_temperature_k: f32,
    cam_dist_m: f64,
    visor_mode: CanopyVisorMode,
) -> StarApparentHdr {
    let base_sol = sol_visor_base_hdr(visor_mode);
    let base_sol_corona = sol_corona_visor_base_hdr(visor_mode);

    // Exact Planck visible-band (550 nm) luminosity relative to Sol (`1.0` for Sol;
    // `~2,982 L_V,sol` for 7 R_sol, 28,500 K B0V Star S2 -> V = -19.0 from 1,056 AU).
    let r_ratio = star_radius_m.max(1.0) / crate::lighting::SOLAR_RADIUS_M;
    let t_star_k = (rest_temperature_k.max(1_000.0)) as f64;
    let sol_planck_denom = (26_160.0_f64 / 5_778.0).exp() - 1.0;
    let planck_ratio = sol_planck_denom / ((26_160.0 / t_star_k).exp() - 1.0).max(1e-6);
    let l_vis_sol = (r_ratio * r_ratio * planck_ratio).clamp(1e-4, 1.0e8);
    let lum_dist_scale = l_vis_sol.sqrt();

    let eq_dist_ly = (cam_dist_m / crate::gr::LIGHT_YEAR_METERS) / lum_dist_scale;
    let this_interstellar_vis = if eq_dist_ly <= 5.0 {
        1.0_f32
    } else if eq_dist_ly >= 75.0 {
        0.0_f32
    } else {
        let t = ((75.0 - eq_dist_ly) / 70.0).clamp(0.0, 1.0) as f32;
        t * t * (3.0 - 2.0 * t)
    };

    let eq_dist_au = ((cam_dist_m / super::ASTRONOMICAL_UNIT) / lum_dist_scale).max(0.1);
    let this_lum_scale = if eq_dist_au > 1.0 {
        (1.0 / eq_dist_au.powf(0.14) as f32).clamp(0.26, 1.0) * this_interstellar_vis
    } else {
        1.0
    };

    let is_hot_luminous = rest_temperature_k > 8_000.0 && l_vis_sol > 10.0;
    let s2_beacon_boost = if is_hot_luminous && visor_mode != CanopyVisorMode::SolarFilter {
        (1.0 + 1.55 * ((50.0 / eq_dist_au.max(1.0)).clamp(0.0, 1.5) as f32)).min(2.55)
    } else {
        1.0_f32
    };

    let far_glare_strength = if visor_mode == CanopyVisorMode::SolarFilter {
        0.0_f32
    } else {
        let visor_mul = if visor_mode == CanopyVisorMode::Polarized {
            0.35_f32
        } else {
            1.0_f32
        };
        let raw = (24.0 / eq_dist_au.max(2.0)).powf(0.62) as f32;
        let df = ((250.0 - eq_dist_au) / 180.0).clamp(0.0, 1.0) as f32;
        (raw * df * df * (3.0 - 2.0 * df) * visor_mul).clamp(0.0, 1.45)
    };

    let effective_base = if rest_temperature_k > 8_000.0 && visor_mode != CanopyVisorMode::SolarFilter {
        let bb = crate::relativity::blackbody_temperature_to_linear_rgb(rest_temperature_k);
        let peak = base_sol.red.max(base_sol.green).max(base_sol.blue);
        LinearRgba::new(
            bb.red * peak * this_lum_scale * s2_beacon_boost,
            bb.green * peak * this_lum_scale * s2_beacon_boost,
            bb.blue * peak * this_lum_scale * s2_beacon_boost,
            1.0,
        )
    } else {
        LinearRgba::new(
            base_sol.red * this_lum_scale,
            base_sol.green * this_lum_scale,
            base_sol.blue * this_lum_scale,
            1.0,
        )
    };

    let this_corona_dist_fade = if eq_dist_au < 4.0 {
        1.0_f32
    } else if eq_dist_au <= 8.0 {
        let t = (8.0 - eq_dist_au) / 4.0;
        let smooth_t = (t * t * (3.0 - 2.0 * t)) as f32;
        0.35 + 0.65 * smooth_t
    } else {
        let outer_ratio = (eq_dist_au / 8.0).max(1.0);
        (0.35 / outer_ratio.powf(0.32) as f32).clamp(0.04, 0.35) * this_interstellar_vis
    };
    let corona_strength = base_sol_corona.alpha * this_corona_dist_fade;

    StarApparentHdr {
        effective_base,
        far_glare_strength,
        corona_strength,
        eq_dist_ly,
    }
}

/// Computes Sol's ACES-preserving relativistic Doppler color & radiance multiplier for a given
/// base HDR tint, rest temperature, Doppler factor, and visor mode.
/// - At rest (`doppler == 1.0`): exact identity (`effective_base`).
/// - Redshifted (`doppler < 1.0`): smooth Planckian shift to golden -> orange -> crimson -> dark infrared.
/// - Blueshifted (`doppler > 1.0`): deepens chromaticity toward electric sapphire-blue while keeping
///   peak HDR inside ACES's saturated blue glow band so high-speed Sol (`> 0.6c`) visibly glows blue
///   instead of clipping all three RGB channels to flat white.
#[cfg_attr(not(test), allow(dead_code))]
pub fn sol_doppler_hdr_color(
    effective_base: LinearRgba,
    rest_temperature_k: f32,
    doppler: f32,
    visor_mode: CanopyVisorMode,
    is_corona: bool,
) -> (f32, f32, f32) {
    let (shifted_col, beaming) =
        crate::relativity::blackbody_star_doppler(rest_temperature_k, doppler);
    let star_scale = match visor_mode {
        CanopyVisorMode::Clear => beaming.clamp(0.0, 180.0),
        CanopyVisorMode::Polarized => beaming.clamp(0.0, 180.0),
        CanopyVisorMode::SolarFilter => beaming.clamp(0.0, 4.0),
    };

    if doppler > 1.02 {
        // Blueshift into hot O-star / UV regime: deepen sapphire-blue ratio & shape ACES ceiling
        // so Sol and its corona unmistakably glow electric blue at relativistic approach speeds.
        let shifted_temp = doppler * rest_temperature_k;
        let log_t = ((shifted_temp.ln() - 6200.0_f32.ln()) / (20000.0_f32.ln() - 6200.0_f32.ln()))
            .clamp(0.0, 1.0);
        let blue_t = log_t * log_t * (3.0 - 2.0 * log_t);

        let rest_peak = effective_base.red.max(effective_base.green).max(effective_base.blue).max(1e-4);
        let base_norm_r = effective_base.red / rest_peak;
        let base_norm_g = effective_base.green / rest_peak;
        let base_norm_b = effective_base.blue / rest_peak;

        let raw_r = shifted_col.red * base_norm_r;
        let raw_g = shifted_col.green * base_norm_g;
        let raw_b = shifted_col.blue * base_norm_b;
        let raw_peak = raw_r.max(raw_g).max(raw_b).max(1e-4);

        let cr = (raw_r / raw_peak) * (1.0 - blue_t) + 0.02 * blue_t;
        let cg = (raw_g / raw_peak) * (1.0 - blue_t) + 0.22 * blue_t;
        let cb = (raw_b / raw_peak) * (1.0 - blue_t) + 1.00 * blue_t;

        // Keep ACES blue saturation vivid (avoid 100+ whitewash) while still blazing brightly with Bloom
        let blue_cap = match (visor_mode, is_corona) {
            (CanopyVisorMode::Clear, false) => 26.0,
            (CanopyVisorMode::Clear, true) => 11.0,
            (CanopyVisorMode::Polarized, false) => 9.0,
            (CanopyVisorMode::Polarized, true) => 3.5,
            (CanopyVisorMode::SolarFilter, _) => (rest_peak * 2.5).min(8.0),
        };
        let target_peak = (rest_peak * star_scale).min(rest_peak * 4.0);
        let final_peak = target_peak * (1.0 - blue_t) + target_peak.min(blue_cap) * blue_t;

        (cr * final_peak, cg * final_peak, cb * final_peak)
    } else {
        let mut r = shifted_col.red * effective_base.red * star_scale;
        let mut g = shifted_col.green * effective_base.green * star_scale;
        let mut b = shifted_col.blue * effective_base.blue * star_scale;

        let rest_peak = effective_base.red.max(effective_base.green).max(effective_base.blue);
        let max_allowed = rest_peak * 4.0;
        let peak = r.max(g).max(b);
        if peak > max_allowed && peak > 1e-6 {
            let s = max_allowed / peak;
            r *= s;
            g *= s;
            b *= s;
        }
        (r, g, b)
    }
}

#[allow(dead_code)]
mod solar_materials {
    use super::*;

    /// GPU uniform for per-pixel relativistic ray-traced Sol photosphere (`assets/shaders/sun.wgsl`)
    #[derive(ShaderType, Debug, Clone, Copy, Default, PartialEq)]
    pub struct SolarUniformData {
        /// rgb: rest-frame solar HDR color (visor-scaled), a: visor_mode (0/1/2)
        pub hdr_color: Vec4,
        /// x: physical R_sol (m), y: observed Penrose apparent half-angle (rad), z: rest_temp_k (5778 K), w: far PSF rad
        pub sol_radii_and_psf: Vec4,
        /// xyz: camera offset from true Sol center (`ro`), w: exact f64 `|ro| - R_sol` (m)
        pub cam_rel_center_and_h: Vec4,
        /// xyz: exact f64 unit vector from camera toward Sol, w: exact f64 `|ro|` (m)
        pub center_unit_and_dist: Vec4,
        /// Sol inverse axial rotation quaternion (world -> local)
        pub inv_rot_quat: Vec4,
        /// xyz: relative rapidity for ray un-aberration, w: 1.0 if camera inside proxy
        pub aber_rapidity_and_inside: Vec4,
        /// xyz: unit flight direction, w: beta (0 if F5 OFF)
        pub flight_dir_and_beta: Vec4,
        /// xyz: observed Penrose center unit direction (for far PSF), w: gamma (>= 1.0)
        pub obs_center_and_gamma: Vec4,
        /// Foreground atmospheric planet: xyz = cam offset from planet center (m), w = exact f64 h_planet (m)
        pub atmo_cam_rel_and_h: Vec4,
        /// Foreground atmospheric planet: xyz = exact f64 unit dir from cam toward planet, w = exact f64 dist (m)
        pub atmo_unit_and_dist: Vec4,
        /// Foreground atmospheric planet: x = R_planet (m), y = R_atmo (m), z = 1.0 if active else 0.0, w = far glare
        pub atmo_radii_and_active: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion (observer un-aberrated -> star rest-frame axes)
        pub wigner_quat: Vec4,
        /// Effective star velocity boost for exact universal-frame retarded depth conversion: XYZ = beta, W = gamma
        pub body_beta_and_gamma: Vec4,
        /// Per-star General Relativistic frequency shift: X = `g_emit * g_obs` (`<= 0.0` defaults to `1.0`)
        pub rel_gr_params: Vec4,
        /// Foreground Black Hole shadow eclipse cone in observer frame:
        /// XYZ = unit observed direction toward foreground BH center (`(0,0,0)` if none), W = `cos(alpha_shadow)`
        pub bh_shadow_dir_and_cos: Vec4,
    }

    /// Custom GPU Material for per-pixel relativistic ray-traced Sol photosphere (`assets/shaders/sun.wgsl`):
    /// - Un-aberrates every pixel ray and intersects true 1:1 696,340 km Sol (expands unboundedly when receding)
    /// - Extracts monochrome granulation & sunspot detail from `sun.ktx2` with per-pixel CIE 1931 Planck Doppler
    /// - Evaluates exact per-pixel Bruneton/Hillaire RGB atmospheric transmittance for physical red/orange sunsets
    /// - Smoothly transitions into an anti-aliased Gaussian star PSF far away, eliminating sub-pixel blinking
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct SolarPhotosphereMaterial {
        #[uniform(0)]
        pub uniform_data: SolarUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub photosphere_texture: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub atmo_transmittance_lut: Handle<Image>,
        #[texture(5, sample_type = "float", filterable = false)]
        pub planck_lut: Handle<Image>,
    }

    impl Material for SolarPhotosphereMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/sun.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Premultiplied
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = true;
                ds.depth_compare = CompareFunction::GreaterEqual;
            }
            Ok(())
        }
    }

    /// GPU uniform for per-pixel relativistic ray-traced Sol corona (`assets/shaders/solar_corona.wgsl`)
    #[derive(ShaderType, Debug, Clone, Copy, Default, PartialEq)]
    pub struct SolarCoronaUniformData {
        /// rgb: rest-frame HDR corona color, a: corona strength (0.0 in SolarFilter mode)
        pub hdr_color: Vec4,
        /// x: physical R_sol, y: outer corona radius (1.35 * R_sol), z: exact f64 h_corona, w: rest_temp_k
        pub corona_radii_and_temp: Vec4,
        /// xyz: camera offset from true Sol center (`ro`), w: exact f64 `|ro| - R_sol` (m)
        pub cam_rel_center_and_h: Vec4,
        /// xyz: exact f64 unit vector from camera toward Sol, w: exact f64 `|ro|` (m)
        pub center_unit_and_dist: Vec4,
        /// xyz: relative rapidity for ray un-aberration, w: 1.0 if camera inside proxy
        pub aber_rapidity_and_inside: Vec4,
        /// xyz: unit flight direction, w: beta (0 if F5 OFF)
        pub flight_dir_and_beta: Vec4,
        /// x: gamma (>= 1.0), y: visor_mode, z: grav_freq_ratio (`g_emit * g_obs`), w: reserved
        pub doppler_params: Vec4,
        /// Foreground atmospheric planet: xyz = cam offset from planet center (m), w = exact f64 h_planet (m)
        pub atmo_cam_rel_and_h: Vec4,
        /// Foreground atmospheric planet: xyz = exact f64 unit dir from cam toward planet, w = exact f64 dist (m)
        pub atmo_unit_and_dist: Vec4,
        /// Foreground atmospheric planet: x = R_planet (m), y = R_atmo (m), z = 1.0 if active else 0.0, w = pad
        pub atmo_radii_and_active: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion (observer un-aberrated -> star rest-frame axes)
        pub wigner_quat: Vec4,
        /// Effective star velocity boost for universal retarded depth: XYZ = beta, W = gamma
        pub body_beta_and_gamma: Vec4,
        /// Foreground Black Hole shadow eclipse cone in observer frame: XYZ = unit obs dir, W = cos(alpha_shadow)
        pub bh_shadow_dir_and_cos: Vec4,
    }

    /// Custom GPU Material for Sol's per-pixel relativistic volumetric corona (`assets/shaders/solar_corona.wgsl`)
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct SolarCoronaMaterial {
        #[uniform(0)]
        pub uniform_data: SolarCoronaUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub atmo_transmittance_lut: Handle<Image>,
        #[texture(3, sample_type = "float", filterable = false)]
        pub planck_lut: Handle<Image>,
    }

    impl Material for SolarCoronaMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/solar_corona.wgsl".into()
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
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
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

    /// GPU Uniform data for per-pixel relativistic ray-traced physical planetary atmospheres (`assets/shaders/atmosphere.wgsl`)
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct AtmosphereUniformData {
        /// RGB = linear rest-frame reference tint (visor-scaled), A = solar proximity intensity scale
        pub color_and_alpha: Vec4,
        /// XYZ = unit direction from planet toward Sol, W = canopy visor tint
        pub sun_dir_and_twilight: Vec4,
        /// X = inner planet radius (m), Y = outer atmosphere radius (m), Z = exact f64 h_planet, W = exact f64 h_atmo
        pub radii_and_heights: Vec4,
        /// XYZ = camera offset from true planet center (`ro`), W = exact f64 `|ro|` (m)
        pub cam_rel_center_and_dist: Vec4,
        /// XYZ = exact f64 unit vector from camera toward planet center, W = 1.0 if camera inside proxy
        pub center_unit_and_inside: Vec4,
        /// XYZ = relative rapidity for per-pixel ray un-aberration, W = relative beta (0 if F5 OFF)
        pub aber_rapidity_and_beta: Vec4,
        /// XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
        pub flight_dir_and_gamma: Vec4,
        /// Ship bow spotlight for dark-side planetary atmospheric scattering
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        /// Physical SI Bruneton/Hillaire atmosphere profile (Rayleigh + Mie + Absorption)
        pub rayleigh_beta_and_h: Vec4,
        pub mie_scatter_and_h: Vec4,
        pub mie_ext_and_g: Vec4,
        pub abs_beta_and_center: Vec4,
        pub abs_width_sun_rad_scale: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion (observer un-aberrated -> planet rest-frame axes)
        pub wigner_quat: Vec4,
        /// Effective planet velocity boost for universal retarded depth: XYZ = beta, W = gamma
        pub body_beta_and_gamma: Vec4,
        /// Cancellation-free high-gamma center offset from nearest boost pole: XYZ = `c_pre - pole`, W = `±1` (0 = off)
        pub center_delta_and_pole: Vec4,
    }

    /// Custom Bevy Material for per-pixel relativistic ray-traced physical planetary atmospheres
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct AtmosphereShellMaterial {
        #[uniform(0)]
        pub uniform_data: AtmosphereUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub transmittance_lut: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub multiscatter_lut: Handle<Image>,
    }

    impl Material for AtmosphereShellMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/atmosphere.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            // Physical premultiplied transmittance compositing: `dst_new = inscatter + dst_old * T_view`
            if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
                if let Some(target) = target {
                    target.blend = Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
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

    /// GPU Uniform data for shared per-pixel relativistic ray-traced planets, moons & triaxial ellipsoids
    /// (`assets/shaders/planet_raytrace.wgsl`): supports all ~38 spherical & triaxial-ellipsoid worlds
    /// (including Haumea, Methone, Proteus) with 0 m polygon sagitta, 16-band CIE 1931 spectral Doppler,
    /// analytical Saturn ring shadows, ship spotlights, and exact Reversed-Z depth writes.
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct PlanetRaytraceUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub base_color_and_roughness: Vec4,
        pub radii_ref_and_inv_scale: Vec4,
        pub cam_local_scaled_and_h: Vec4,
        pub center_unit_scaled_and_dist: Vec4,
        pub inv_rot_quat: Vec4,
        pub rot_quat: Vec4,
        pub aber_rapidity_and_inside: Vec4,
        pub flight_dir_and_beta: Vec4,
        pub doppler_params: Vec4,
        pub ring_shadow_params: Vec4,
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        pub belly_spot_pos_inv_range_sq: Vec4,
        pub belly_spot_dir_cos_outer: Vec4,
        pub belly_spot_power_cos_inner: Vec4,
        /// Primary analytical celestial eclipse occluder: xyz = occ_center - body_center (m), w = R_occ (m; 0 = off)
        pub eclipse_occ0_rel_and_r: Vec4,
        /// Primary eclipse params: x = r_sun_ang (rad), y = occ_atmo_height (m), z = pad, w = pad
        pub eclipse_occ0_params: Vec4,
        /// Secondary analytical celestial eclipse occluder (e.g. double Jovian moon transit)
        pub eclipse_occ1_rel_and_r: Vec4,
        pub eclipse_occ1_params: Vec4,
        /// Per-pixel surface thermal profile: x = t_night_k, y = t_subsolar_k, z = afternoon lag (rad),
        /// w = style (0 = rocky/icy diurnal, 1 = gas/ice giant belts & zones, 2 = volcanic Io, 3 = greenhouse)
        pub thermal_profile: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion (observer un-aberrated -> planet rest-frame axes)
        pub wigner_quat: Vec4,
        /// Effective body velocity boost for exact universal-frame retarded depth conversion: XYZ = beta, W = gamma
        pub body_beta_and_gamma: Vec4,
        /// Per-object General Relativistic frequency shift: X = `g_emit * g_obs` (`<= 0.0` defaults to `1.0`)
        pub rel_gr_params: Vec4,
        /// Cancellation-free high-gamma center offset from nearest boost pole: XYZ = `c_pre - pole`, W = `±1` (0 = off)
        pub center_delta_and_pole: Vec4,
        /// Ship main-engine firelight: XYZ = midpoint of Left & Right nozzles in world space (m), W = 1 / range^2
        pub engine_light_pos_inv_range_sq: Vec4,
        /// Ship main-engine firelight: XYZ = unit exhaust direction (+Z_ship) in world space, W = glowing flame length (m)
        pub engine_light_axis_and_len: Vec4,
        /// Ship main-engine firelight: XYZ = unit ship-right (+X_ship) in world space, W = half-separation between nozzles (18.45 m)
        pub engine_light_right_and_sep: Vec4,
        /// Ship main-engine firelight: RGB = per-engine candela * linear hue, W = pad
        pub engine_light_power_and_pad: Vec4,
    }

    /// Shared Custom Bevy Material for all per-pixel relativistic ray-traced planets, moons, and ellipsoids
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct RelativisticPlanetMaterial {
        #[uniform(0)]
        pub uniform_data: PlanetRaytraceUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub albedo_texture: Handle<Image>,
    }

    impl Material for RelativisticPlanetMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/planet_raytrace.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Opaque
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            Ok(())
        }
    }

    /// GPU Uniform data for per-pixel relativistic ray-traced planetary rings (`assets/shaders/planet_ring.wgsl`)
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct PlanetRingUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub radii_and_planet_r: Vec4,
        pub cam_local_and_dist: Vec4,
        pub center_unit_local_and_inside: Vec4,
        pub inv_rot_quat: Vec4,
        pub aber_rapidity_and_beta: Vec4,
        pub flight_dir_and_gamma: Vec4,
        pub doppler_params: Vec4,
        pub sun_dir_local_and_pad: Vec4,
        /// XYZ = `r_planet / ellipsoid_radii` (`(1, 1, 1)` for spheres, exact triaxial shadow for Haumea), W = pad
        pub ellipsoid_inv_scale_and_pad: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion (observer un-aberrated -> host planet rest-frame axes)
        pub wigner_quat: Vec4,
        /// Effective host planet velocity boost for universal retarded depth: XYZ = beta, W = gamma
        pub body_beta_and_gamma: Vec4,
    }

    /// Custom Bevy Material for per-pixel relativistic ray-traced planetary ring systems (e.g. Saturn)
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct RelativisticRingMaterial {
        #[uniform(0)]
        pub uniform_data: PlanetRingUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub ring_texture: Handle<Image>,
    }

    impl Material for RelativisticRingMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/planet_ring.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = false;
            }
            Ok(())
        }
    }

    /// GPU Uniform data for realistic per-pixel relativistic ray-traced Earth surface (`assets/shaders/earth_surface.wgsl`):
    /// Un-aberrates every camera ray into Terra's rest frame, intersects Terra's exact 1:1 6,371 km sphere
    /// with millimeter altitude precision, evaluates 16-band CIE 1931 wavelength-shifted spectral Doppler
    /// per pixel, and writes exact Reversed-Z depth.
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct EarthSurfaceUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub doppler_tint_and_cloud_offset: Vec4,
        pub thermal_and_night_scale: Vec4,
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        pub belly_spot_pos_inv_range_sq: Vec4,
        pub belly_spot_dir_cos_outer: Vec4,
        pub belly_spot_power_cos_inner: Vec4,
        /// XYZ = true un-aberrated Earth center relative to shuttle (m), W = true physical radius (6,371,000 m)
        pub planet_center_and_radius: Vec4,
        /// XYZ = unit world-space North Pole axis of Terra (exact analytical spherical tangent frame), W = rest_temp_k (288 K)
        pub planet_north_and_pad: Vec4,
        /// XYZ = camera offset from true Earth center (`cam_pos - true_center`), W = exact f64 altitude `|ro| - R_earth` (m)
        pub cam_rel_center_and_h: Vec4,
        /// XYZ = exact f64 unit vector from camera toward true Earth center (`-ro / |ro|`), W = exact f64 `|ro|` (m)
        pub center_unit_and_dist: Vec4,
        /// Terra inverse rotation quaternion (x, y, z, w) mapping world normals -> body-local equirectangular UV
        pub inv_rot_quat: Vec4,
        /// XYZ = relative rapidity vector for per-pixel ray un-aberration (0 when landed or F4 OFF),
        /// W = 1.0 when camera is inside surface proxy sphere (shade back faces), 0.0 when outside (front faces)
        pub aber_rapidity_and_inside: Vec4,
        /// XYZ = unit relative flight direction, W = relative beta (0.0 when landed or F5 Doppler OFF)
        pub flight_dir_and_beta: Vec4,
        /// X = relative gamma (>= 1.0), Y = rest temperature (K), Z = canopy visor tint, W = omega/c
        pub doppler_params: Vec4,
        /// XYZ = precomputed Terra noon solar transmittance `T(r_earth, mu=1)` (clamped >= 0.05), W = pad
        pub t_noon_and_pad: Vec4,
        /// Primary analytical eclipse occluder (e.g. Luna casting a real total solar eclipse on Terra)
        pub eclipse_occ0_rel_and_r: Vec4,
        pub eclipse_occ0_params: Vec4,
        /// Secondary analytical eclipse occluder
        pub eclipse_occ1_rel_and_r: Vec4,
        pub eclipse_occ1_params: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion (observer un-aberrated -> Terra rest-frame axes)
        pub wigner_quat: Vec4,
        /// Effective Terra velocity boost for universal retarded depth: XYZ = beta, W = gamma
        pub body_beta_and_gamma: Vec4,
        /// Cancellation-free high-gamma center offset from nearest boost pole: XYZ = `c_pre - pole`, W = `±1` (0 = off)
        pub center_delta_and_pole: Vec4,
        /// Ship main-engine firelight: XYZ = midpoint of Left & Right nozzles in world space (m), W = 1 / range^2
        pub engine_light_pos_inv_range_sq: Vec4,
        /// Ship main-engine firelight: XYZ = unit exhaust direction (+Z_ship) in world space, W = glowing flame length (m)
        pub engine_light_axis_and_len: Vec4,
        /// Ship main-engine firelight: XYZ = unit ship-right (+X_ship) in world space, W = half-separation between nozzles (18.45 m)
        pub engine_light_right_and_sep: Vec4,
        /// Ship main-engine firelight: RGB = per-engine candela * linear hue, W = pad
        pub engine_light_power_and_pad: Vec4,
    }

    /// Custom Bevy Material for Earth's multi-map day/night/ocean/topography surface shader
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct EarthSurfaceMaterial {
        #[uniform(0)]
        pub uniform_data: EarthSurfaceUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub day_texture: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub night_texture: Handle<Image>,
        #[texture(5)]
        #[sampler(6)]
        pub surface_texture: Handle<Image>,
        #[texture(7)]
        #[sampler(8)]
        pub clouds_texture: Handle<Image>,
        #[texture(9)]
        #[sampler(10)]
        pub transmittance_lut: Handle<Image>,
    }

    impl Material for EarthSurfaceMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/earth_surface.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Opaque
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            Ok(())
        }
    }

    /// GPU Uniform data for Earth's per-pixel ray-traced drifting 3D cloud deck (`assets/shaders/earth_clouds.wgsl`)
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct EarthCloudsUniformData {
        pub sun_dir_and_intensity: Vec4,
        pub doppler_tint_and_cloud_offset: Vec4,
        pub thermal_and_night_scale: Vec4,
        /// X = R_earth, Y = R_clouds (1.0022 * R_earth), Z = exact f64 h_earth, W = exact f64 h_clouds
        pub planet_radii_and_heights: Vec4,
        /// XYZ = camera offset from true Earth center (`ro`), W = exact f64 `|ro|` (m)
        pub cam_rel_center_and_dist: Vec4,
        /// XYZ = exact f64 unit vector from camera toward true Earth center, W = 1.0 if camera inside clouds proxy
        pub center_unit_and_inside: Vec4,
        /// Terra inverse rotation quaternion (x, y, z, w)
        pub inv_rot_quat: Vec4,
        /// XYZ = relative rapidity vector for ray un-aberration, W = relative beta (0 if F5 OFF)
        pub aber_rapidity_and_beta: Vec4,
        /// XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
        pub flight_dir_and_gamma: Vec4,
        /// Ship bow spotlight for dark-side planetary atmospheric scattering
        pub bow_spot_pos_inv_range_sq: Vec4,
        pub bow_spot_dir_cos_outer: Vec4,
        pub bow_spot_power_cos_inner: Vec4,
        /// Primary analytical eclipse occluder (e.g. Luna's eclipse shadow gliding across Terra's clouds)
        pub eclipse_occ0_rel_and_r: Vec4,
        pub eclipse_occ0_params: Vec4,
        /// Secondary analytical eclipse occluder
        pub eclipse_occ1_rel_and_r: Vec4,
        pub eclipse_occ1_params: Vec4,
        /// Exact Thomas–Wigner spatial rotation quaternion (observer un-aberrated -> Terra rest-frame axes)
        pub wigner_quat: Vec4,
        /// Effective Terra velocity boost for universal retarded depth: XYZ = beta, W = gamma
        pub body_beta_and_gamma: Vec4,
        /// Cancellation-free high-gamma center offset from nearest boost pole: XYZ = `c_pre - pole`, W = `±1` (0 = off)
        pub center_delta_and_pole: Vec4,
    }

    /// Custom Bevy Material for Earth's drifting tropospheric cloud layer
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct EarthCloudsMaterial {
        #[uniform(0)]
        pub uniform_data: EarthCloudsUniformData,
        #[texture(1)]
        #[sampler(2)]
        pub clouds_texture: Handle<Image>,
        #[texture(3)]
        #[sampler(4)]
        pub night_texture: Handle<Image>,
    }

    impl Material for EarthCloudsMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/earth_clouds.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = false;
            }
            Ok(())
        }
    }
}

pub use solar_materials::{
    AtmosphereShellMaterial, AtmosphereUniformData, EarthCloudsMaterial, EarthCloudsUniformData,
    EarthSurfaceMaterial, EarthSurfaceUniformData, PlanetRaytraceUniformData,
    PlanetRingUniformData, RelativisticPlanetMaterial, RelativisticRingMaterial,
    SolarCoronaMaterial, SolarCoronaUniformData, SolarPhotosphereMaterial, SolarUniformData,
};

/// Marks a celestial body rendered via per-pixel relativistic ray-tracing (`unaberrate_ray_from_rapidity`
/// + exact analytical sphere/ellipsoid/ring/atmosphere intersection + custom Reversed-Z depth), using an
/// exact Penrose bounding proxy in `floating_origin_system` with ZERO UV-sphere polygon sagitta.
#[derive(Component, Clone, Copy, Debug)]
pub struct RayTracedCelestialBody {
    /// Outer bounding envelope multiple relative to `max(rx, ry, rz)` (e.g. 1.01 airless, 1.05 atmosphere,
    /// 1.40 Sol corona, 2.42 Saturn rings).
    pub envelope_multiplier: f64,
}

/// Bundled celestial GPU material assets (keeps Bevy system signatures well under the 16-param limit)
#[derive(bevy::ecs::system::SystemParam)]
pub struct CelestialMaterialAssets<'w> {
    pub sun: ResMut<'w, Assets<SolarPhotosphereMaterial>>,
    pub corona: ResMut<'w, Assets<SolarCoronaMaterial>>,
    pub atmosphere: ResMut<'w, Assets<AtmosphereShellMaterial>>,
    pub planet: ResMut<'w, Assets<RelativisticPlanetMaterial>>,
    pub ring: ResMut<'w, Assets<RelativisticRingMaterial>>,
}

/// Returns the physical per-pixel surface thermal profile `(t_night_k, t_subsolar_k, lag_rad, style_flags)`
/// for a celestial body so relativistic Doppler blueshift reveals realistic regional surface temperatures:
/// - `style = 0.0`: rocky / airless / icy diurnal Stefan-Boltzmann radiative equilibrium + albedo absorption
/// - `style = 1.0`: gas / ice giant (darker cloud belts probe deeper warmer levels, bright zones are cooler)
/// - `style = 2.0`: tidal-heated volcanic moon (Io: cold sulfur plains + scorching ~1,150 K dark calderas)
/// - `style = 3.0`: dense greenhouse / internal-heat isothermal body (Venus, Titan, Planet Nine)
pub fn surface_thermal_profile_for_body(name: Option<&str>, rest_temp_k: f32) -> Vec4 {
    match name {
        Some("Mercury") => Vec4::new(100.0, 700.0, 0.14, 0.0),
        Some("Venus") => Vec4::new(734.0, 738.0, 0.25, 3.0),
        Some("Luna") | Some("Moon") => Vec4::new(100.0, 390.0, 0.12, 0.0),
        Some("Mars") => Vec4::new(150.0, 298.0, 0.28, 0.0),
        Some("Phobos") => Vec4::new(110.0, 295.0, 0.12, 0.0),
        Some("Deimos") => Vec4::new(110.0, 285.0, 0.12, 0.0),
        Some("Ceres") => Vec4::new(110.0, 235.0, 0.15, 0.0),
        Some("Jupiter") => Vec4::new(122.0, 168.0, 0.20, 1.0),
        Some("Io") => Vec4::new(95.0, 135.0, 0.12, 2.0),
        Some("Europa") => Vec4::new(50.0, 132.0, 0.14, 0.0),
        Some("Ganymede") => Vec4::new(70.0, 152.0, 0.14, 0.0),
        Some("Callisto") => Vec4::new(80.0, 165.0, 0.14, 0.0),
        Some("Saturn") => Vec4::new(90.0, 135.0, 0.20, 1.0),
        Some("Titan") => Vec4::new(91.0, 95.0, 0.30, 3.0),
        Some("Enceladus") => Vec4::new(40.0, 85.0, 0.14, 0.0),
        Some("Iapetus") => Vec4::new(65.0, 130.0, 0.14, 0.0),
        Some("Mimas") | Some("Methone") | Some("Tethys") | Some("Dione") | Some("Rhea") => {
            Vec4::new(50.0, 100.0, 0.14, 0.0)
        }
        Some("Uranus") => Vec4::new(53.0, 76.0, 0.20, 1.0),
        Some("Miranda") | Some("Ariel") | Some("Umbriel") | Some("Titania") | Some("Oberon") => {
            Vec4::new(42.0, 82.0, 0.14, 0.0)
        }
        Some("Neptune") => Vec4::new(50.0, 72.0, 0.20, 1.0),
        Some("Proteus") | Some("Nereid") => Vec4::new(36.0, 64.0, 0.14, 0.0),
        Some("Triton") => Vec4::new(34.0, 42.0, 0.14, 0.0),
        Some("Pluto") => Vec4::new(33.0, 58.0, 0.16, 0.0),
        Some("Charon") => Vec4::new(30.0, 53.0, 0.14, 0.0),
        Some("Haumea") | Some("Makemake") | Some("Eris") | Some("Gonggong") => {
            Vec4::new(24.0, 48.0, 0.14, 0.0)
        }
        Some("Sedna") | Some("Farfarout") => Vec4::new(10.0, 26.0, 0.14, 0.0),
        Some("Planet Nine") => Vec4::new(24.0, 27.0, 0.20, 3.0),
        _ => {
            let t = rest_temp_k.max(10.0);
            Vec4::new((t * 0.58).max(10.0), (t * 1.32).max(t), 0.15, 0.0)
        }
    }
}

/// Marker component on Earth's surface entity (uses `EarthSurfaceMaterial`)
#[derive(Component)]
pub struct EarthSurfaceBody;

/// Marker component on Earth's drifting cloud deck child mesh (uses `EarthCloudsMaterial`)
#[derive(Component)]
pub struct EarthCloudLayer;

/// Marker component on Earth's volumetric Rayleigh+Mie atmosphere shell (uses unified `AtmosphereShellMaterial`)
#[derive(Component)]
pub struct EarthVolumetricAtmosphere;

/// Marker component on physical planetary atmosphere shell child meshes (Venus, Mars, Titan, Uranus, Neptune)
#[derive(Component, Clone, Copy, Debug)]
pub struct PlanetaryAtmosphere {
    pub profile: crate::atmosphere::AtmosphereProfile,
}

/// Marker & geometry bounds for per-pixel ray-traced planetary ring systems (e.g. Saturn)
#[derive(Component, Clone, Copy, Debug)]
pub struct PlanetaryRing {
    pub inner_mult: f32,
    pub outer_mult: f32,
}

/// Stores the resting optical properties of celestial bodies for real-time Relativistic Doppler and Beaming shifts
#[derive(Component, Clone, Debug)]
pub struct RelativisticOpticsBody {
    pub base_color: LinearRgba,
    pub base_emissive: LinearRgba,
    #[allow(dead_code)]
    pub is_emissive_star: bool,
    pub rest_temperature_k: f32,
}

/// Marker on the glTF `SceneRoot` child spawned under a 3D-model celestial body (e.g., Phobos, Deimos)
#[derive(Component, Clone, Debug)]
pub struct CelestialModelScene {
    pub rest_temperature_k: f32,
    pub base_color: LinearRgba,
    /// Meters per 1.0 unit of the glTF mesh (e.g. 1000.0 for NASA 1:1000 models)
    pub unit_scale_m: f64,
}

/// Marker added to celestial glTF mesh children once matte regolith PBR and relativistic optics are attached
#[derive(Component)]
pub struct CelestialModelMaterialConfigured;


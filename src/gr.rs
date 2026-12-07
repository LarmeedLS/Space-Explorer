//! General Relativity Compact Objects & Curved-Spacetime Geodesics (Step 5).
//!
//! Provides exact General Relativity metric physics, gravitational time dilation,
//! tidal gradient (spaghettification), gravitational redshift/blueshift, curved
//! Schwarzschild/Kerr & Ellis-Morris-Thorne GPU geodesic materials, and seamless
//! traversable wormhole portal mechanics for:
//! - **Supermassive / Stellar Black Holes** (e.g. Sagittarius A\*, Cygnus X-1 — Kerr/Schwarzschild
//!   accretion disk, photon ring, gravitational lensing & Event Horizon crossing)
//! - **Neutron Stars / Pulsars** (e.g. PSR J0740+6620 — >180° curved surface visibility & polar jets)
//! - **Traversable Ellis-Morris-Thorne Wormholes** (`r(l) = sqrt(l^2 + b_0^2)`)

use bevy::math::DVec3;
use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::mesh::MeshVertexBufferLayoutRef;
use bevy::render::render_resource::{
    AsBindGroup, BlendComponent, BlendFactor, BlendOperation, BlendState, CompareFunction,
    RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError,
};
use bevy::render::storage::ShaderStorageBuffer;

use crate::camera::SpaceCamera;
use crate::celestial::{CanopyVisorState, CelestialBody, NavTarget};
use crate::coords::UniversalPosition;
use crate::flight::{AutopilotMode, AutopilotPhase, Shuttle};
use crate::raytrace::{GravitatingCompactObject, GRAVITATIONAL_CONSTANT};
use crate::relativity::{RelativisticConfig, RelativisticOpticsConfig, RelativisticState, REAL_C};

/// Solar mass constant (kg)
#[cfg_attr(not(test), allow(dead_code))]
pub const SOLAR_MASS_KG: f64 = 1.98847e30;
/// One Julian light-year in meters
#[cfg_attr(not(test), allow(dead_code))]
pub const LIGHT_YEAR_METERS: f64 = 9.460_730_472_580_8e15;
/// Federal Corvette hull length (meters) used for tidal spaghettification gradient `2GM L / r^3`
pub const SHIP_TIDAL_LENGTH_M: f64 = 167.0;

/// Physical class of a Step 5 General Relativity compact object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactObjectKind {
    /// Schwarzschild / Kerr Black Hole with Event Horizon (`r_s = 2GM/c^2`) & optional accretion disk
    BlackHole,
    /// Ultra-dense Neutron Star / Magnetar (`R ~ 2 r_s`, >180° curved surface visibility + polar beams)
    NeutronStar,
    /// Traversable Ellis-Morris-Thorne Wormhole (`r(l) = sqrt(l^2 + b_0^2)`)
    Wormhole,
}

impl CompactObjectKind {
    #[inline]
    pub fn gpu_code(self) -> f32 {
        match self {
            Self::BlackHole => 0.0,
            Self::NeutronStar => 1.0,
            Self::Wormhole => 2.0,
        }
    }
}

/// Traversable Ellis-Morris-Thorne Wormhole throat component linking two locations in spacetime.
#[derive(Component, Clone, Debug)]
pub struct WormholePortal {
    /// Physical throat radius `b_0` (meters); flying inside `dist < b_0` traverses to partner mouth
    pub throat_radius_m: f64,
    /// World `UniversalPosition` of the partner mouth on the other side of the throat
    pub destination_pos: DVec3,
    /// Human-readable label of the destination side
    pub destination_name: &'static str,
    /// Visual destination theme code (`0.0` = Deep Space / Gargantua golden disk sky, `1.0` = Sol warm sky)
    pub destination_theme: f32,
}

/// Cooldown resource preventing instant ping-pong immediately after exiting a wormhole mouth.
#[derive(Resource, Default, Debug)]
pub struct WormholeTraversalCooldown {
    pub timer_s: f32,
    pub last_portal_message: Option<String>,
    pub message_timer_s: f32,
}

/// Frame-synchronized General Relativity gravitational field telemetry experienced at the shuttle.
#[derive(Resource, Clone, Debug)]
pub struct GravitationalFieldState {
    /// Local gravitational time dilation `γ_grav = 1 / sqrt(1 - r_s / r) >= 1.0`
    pub grav_gamma: f64,
    /// Combined Special + General Relativity time dilation `γ_total = γ_kin * γ_grav`
    pub total_time_dilation: f64,
    /// Tidal stretching acceleration across the 167 m ship hull: `a_tidal = 2 G M L / r^3` (m/s²)
    pub tidal_accel_m_s2: f64,
    /// Gravitational blueshift factor for light falling IN from the distant universe (`>= 1.0`)
    pub sky_blueshift_factor: f64,
    /// True once the shuttle has crossed inside a Black Hole Event Horizon (`r < r_s`)
    pub inside_event_horizon: bool,
    /// Ratio `r / r_s` for the dominant compact object (`f64::INFINITY` in flat space)
    pub nearest_r_over_rs: f64,
    /// Schwarzschild radius `r_s` of the dominant compact object (m)
    pub nearest_rs_m: f64,
    /// Local escape velocity as a fraction of speed of light `v_esc / c = sqrt(r_s / r)` in `[0, 1]`
    pub escape_vel_beta: f64,
    /// Name of the dominant compact object when close (`r < 100 r_s`), if any
    pub nearest_compact_name: Option<String>,
    /// True if the dominant compact object is a Black Hole
    pub nearest_is_black_hole: bool,
}

impl Default for GravitationalFieldState {
    fn default() -> Self {
        Self {
            grav_gamma: 1.0,
            total_time_dilation: 1.0,
            tidal_accel_m_s2: 0.0,
            sky_blueshift_factor: 1.0,
            inside_event_horizon: false,
            nearest_r_over_rs: f64::INFINITY,
            nearest_rs_m: 0.0,
            escape_vel_beta: 0.0,
            nearest_compact_name: None,
            nearest_is_black_hole: false,
        }
    }
}

/// Exact Schwarzschild radius `r_s = 2 G M / c^2` (meters).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn schwarzschild_radius_m(mass_kg: f64, c: f64) -> f64 {
    if mass_kg <= 0.0 || c <= 1.0 {
        return 0.0;
    }
    (2.0 * GRAVITATIONAL_CONSTANT * mass_kg) / (c * c)
}

/// Exact Schwarzschild gravitational time dilation factor `γ_grav = 1 / sqrt(1 - r_s / r)` for a
/// static observer at radius `r > r_s`, smoothly capped near/inside the horizon to keep time finite.
#[inline]
pub fn gravitational_time_dilation(r_m: f64, r_s_m: f64) -> f64 {
    if r_s_m <= 1e-6 || r_m <= 0.0 {
        return 1.0;
    }
    let ratio = r_s_m / r_m;
    if ratio >= 0.999_999 {
        return 1_000.0;
    }
    (1.0 / (1.0 - ratio).sqrt()).clamp(1.0, 1_000.0)
}

/// Exact gravitational redshift / blueshift factor `g = ν_obs / ν_emit = sqrt(1 - r_s/r_emit) / sqrt(1 - r_s/r_obs)`.
/// - `r_emit < r_obs`: `g < 1.0` (gravitational redshift climbing out of well)
/// - `r_emit > r_obs`: `g > 1.0` (gravitational blueshift falling into well)
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn gravitational_frequency_shift(r_emit_m: f64, r_obs_m: f64, r_s_m: f64) -> f64 {
    if r_s_m <= 1e-6 {
        return 1.0;
    }
    let e_term = (1.0 - (r_s_m / r_emit_m.max(r_s_m * 1.000_001))).max(1e-6).sqrt();
    let o_term = (1.0 - (r_s_m / r_obs_m.max(r_s_m * 1.000_001))).max(1e-6).sqrt();
    (e_term / o_term).clamp(1e-4, 1_000.0)
}

/// Exact Newtonian/GR radial tidal stretching acceleration across an object of length `L`:
/// `a_tidal = 2 G M L / r^3` (m/s²).
#[inline]
pub fn tidal_acceleration_m_s2(mass_kg: f64, r_m: f64, ship_length_m: f64) -> f64 {
    if mass_kg <= 0.0 || r_m <= 1.0 || ship_length_m <= 0.0 {
        return 0.0;
    }
    (2.0 * GRAVITATIONAL_CONSTANT * mass_kg * ship_length_m) / (r_m * r_m * r_m)
}

/// Exact Bardeen-Press-Teukolsky prograde ISCO radius in units of Schwarzschild radius `r_s = 2M`:
/// returns `3.0` for non-spinning Schwarzschild (`a* = 0`), down to `~0.62` for extremal Kerr (`a* = 0.998`).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn kerr_prograde_isco_rs(kerr_spin: f64) -> f64 {
    let a = kerr_spin.clamp(0.0, 0.998);
    let one_m_a2 = (1.0 - a * a).max(1e-9);
    let z1 = 1.0 + one_m_a2.cbrt() * ((1.0 + a).cbrt() + (1.0 - a).cbrt());
    let z2 = (3.0 * a * a + z1 * z1).sqrt();
    let r_over_m = 3.0 + z2 - ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0).sqrt();
    // Convert from gravitational radius M = r_s / 2 into units of Schwarzschild radius r_s
    0.5 * r_over_m
}

/// Exact weak-field Einstein light-deflection angle `α = 2 r_s / b = 4 G M / (c^2 b)` (radians).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn einstein_deflection_rad(r_s_m: f64, impact_b_m: f64) -> f64 {
    if r_s_m <= 0.0 || impact_b_m <= 1.0 {
        return 0.0;
    }
    (2.0 * r_s_m) / impact_b_m
}

/// Exact Ellis-Morris-Thorne wormhole areal radius `r(l) = sqrt(l^2 + b_0^2)` (meters).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub fn ellis_wormhole_radius_m(proper_l_m: f64, throat_b0_m: f64) -> f64 {
    (proper_l_m * proper_l_m + throat_b0_m * throat_b0_m).sqrt()
}

#[allow(dead_code)]
mod gr_gpu_types {
    use super::*;
    use crate::raytrace::RayProxyCullKey;

    /// GPU Uniform buffer for per-pixel curved-spacetime General Relativity geodesic ray-marching
    /// (`assets/shaders/gr_compact.wgsl`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
    pub struct GrCompactUniformData {
        /// XYZ = camera offset from compact object center (`ro`) in meters, W = exact f64 `|ro|` (m)
        pub cam_rel_center_and_dist: Vec4,
        /// XYZ = exact f64 unit vector from camera toward object center (`-ro / |ro|`), W = 1.0 if inside proxy
        pub center_unit_and_inside: Vec4,
        /// X = characteristic metric radius (`r_s` for BH/NS, `b_0` throat for Wormhole) in meters,
        /// Y = solid radius (`r_s` for BH, `R_ns` for NS, `b_0` for Wormhole),
        /// Z = outer lensing/envelope radius `R_bound` (m),
        /// W = object kind (`0.0` = BlackHole, `1.0` = NeutronStar, `2.0` = Wormhole)
        pub metric_radii_and_kind: Vec4,
        /// X = accretion disk inner radius (`r_isco` in m), Y = disk outer radius (m),
        /// Z = dimensionless Kerr spin `a*`, W = destination theme (Wormhole) / disk peak temp K (BH/NS)
        pub disk_and_spin: Vec4,
        /// Inverse orientation quaternion mapping world space -> object local frame (disk lies in local XZ plane)
        pub inv_rot_quat: Vec4,
        /// Forward orientation quaternion mapping object local frame -> world space
        pub rot_quat: Vec4,
        /// XYZ = relative rapidity vector for per-pixel Special Relativity ray un-aberration, W = relative beta
        pub aber_rapidity_and_beta: Vec4,
        /// XYZ = unit relative flight direction, W = relative gamma (>= 1.0)
        pub flight_dir_and_gamma: Vec4,
        /// X = coordinate time (s, for disk plasma orbit & pulsar rotation), Y = canopy visor tint,
        /// Z = observer gravitational blueshift `1 / sqrt(1 - r_s/r_obs)`, W = axial spin rate (rad/s)
        pub time_visor_gr_spin: Vec4,
        /// XYZ = ship bow headlight world forward dir, W = close-range photon-ring boomerang strength (0 = OFF)
        pub headlight_dir_and_intensity: Vec4,
    }

    /// Custom Bevy Material rendering Black Holes, Neutron Stars, and Ellis Wormholes via
    /// per-pixel 4th-order Runge-Kutta null-geodesic ray-marching (`assets/shaders/gr_compact.wgsl`).
    /// Binds the exact shared 12,000-star spatial GPU catalog (`star_cells` + `star_entries`) so
    /// real background stars bend 1:1 seamlessly into Einstein rings with ZERO two-layer fade!
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    #[bind_group_data(RayProxyCullKey)]
    pub struct GrCompactObjectMaterial {
        #[uniform(0)]
        pub uniform_data: GrCompactUniformData,
        #[storage(1, read_only)]
        pub star_cells: Handle<ShaderStorageBuffer>,
        #[storage(2, read_only)]
        pub star_entries: Handle<ShaderStorageBuffer>,
    }

    impl From<&GrCompactObjectMaterial> for crate::raytrace::RayProxyCullKey {
        fn from(mat: &GrCompactObjectMaterial) -> Self {
            Self::from_flag(mat.uniform_data.center_unit_and_inside.w)
        }
    }

    impl Material for GrCompactObjectMaterial {
        fn fragment_shader() -> ShaderRef {
            "shaders/gr_compact.wgsl".into()
        }

        fn alpha_mode(&self) -> AlphaMode {
            AlphaMode::Blend
        }

        fn specialize(
            _pipeline: &MaterialPipeline<Self>,
            descriptor: &mut RenderPipelineDescriptor,
            _layout: &MeshVertexBufferLayoutRef,
            key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = key.bind_group_data.cull_mode();
            if let Some(target) = descriptor.fragment.as_mut().and_then(|f| f.targets.first_mut()) {
                if let Some(target) = target {
                    target.blend = Some(BlendState {
                        color: BlendComponent {
                            // Premultiplied alpha (`One, OneMinusSrcAlpha`) so opaque horizons/surfaces
                            // and strong Einstein-lensed regions cleanly replace the background while
                            // transparent Neutron Star corona, polar beams, and photon-ring boomerang
                            // glints add pure starlight without EVER darkening or hiding background stars!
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
                ds.depth_write_enabled = true;
                ds.depth_compare = CompareFunction::GreaterEqual;
            }
            Ok(())
        }
    }
}

pub use gr_gpu_types::{GrCompactObjectMaterial, GrCompactUniformData};

/// Evaluates the local General Relativity gravitational field (`γ_grav`, tidal spaghettification,
/// horizon status, and sky blueshift) at the shuttle's position every frame.
pub fn gravitational_field_system(
    time: Option<Res<Time>>,
    pause: Option<Res<crate::flight::SimulationPause>>,
    shuttle_query: Query<(&UniversalPosition, &RelativisticState, &Shuttle), With<Shuttle>>,
    config: Option<Res<RelativisticConfig>>,
    compact_query: Query<
        (
            &UniversalPosition,
            &GravitatingCompactObject,
            Option<&NavTarget>,
            Option<&WormholePortal>,
        ),
        Without<Shuttle>,
    >,
    mut field: ResMut<GravitationalFieldState>,
    mut gr_log_timer: Local<f32>,
) {
    let Ok((shuttle_upos, rel_state, shuttle)) = shuttle_query.get_single() else {
        return;
    };
    let c = config.as_ref().map(|cfg| cfg.c).unwrap_or(REAL_C);
    let time_scale = config.as_ref().map(|cfg| cfg.time_scale).unwrap_or(1.0);

    let mut max_grav_gamma = 1.0_f64;
    let mut max_tidal = 0.0_f64;
    let mut inside_horizon = false;
    let mut best_r_over_rs = f64::INFINITY;
    let mut best_rs = 0.0_f64;
    let mut best_dist_m = f64::INFINITY;
    let mut best_name: Option<String> = None;
    let mut best_log_name: Option<&'static str> = None;
    let mut best_is_bh = false;

    for (upos, compact, nav_opt, wormhole_opt) in compact_query.iter() {
        if wormhole_opt.is_some() || compact.mass_kg <= 0.0 {
            continue;
        }
        let r_s = compact.schwarzschild_radius_m(c);
        if r_s <= 1e-6 {
            continue;
        }
        let dist = crate::coords::relative_pos_compensated(
            upos.0,
            shuttle_upos.0,
            shuttle.position_residual,
        )
        .length()
        .max(1.0);
        let r_over_rs = dist / r_s;

        let g_gamma = gravitational_time_dilation(dist, r_s);
        if g_gamma > max_grav_gamma {
            max_grav_gamma = g_gamma;
        }

        let tidal = tidal_acceleration_m_s2(compact.mass_kg, dist, SHIP_TIDAL_LENGTH_M);
        if tidal > max_tidal {
            max_tidal = tidal;
        }

        if r_over_rs < best_r_over_rs {
            best_r_over_rs = r_over_rs;
            best_rs = r_s;
            best_dist_m = dist;
            best_is_bh = compact.kind == CompactObjectKind::BlackHole;
            best_log_name = nav_opt.map(|n| n.name);
            if r_over_rs < 150.0 {
                best_name = nav_opt.map(|n| n.name.to_string());
            }
        }

        if compact.kind == CompactObjectKind::BlackHole && dist < r_s {
            inside_horizon = true;
        }
    }

    field.grav_gamma = max_grav_gamma;
    field.total_time_dilation = rel_state.gamma * max_grav_gamma;
    field.tidal_accel_m_s2 = max_tidal;
    field.sky_blueshift_factor = max_grav_gamma;
    field.inside_event_horizon = inside_horizon;
    field.nearest_r_over_rs = best_r_over_rs;
    field.nearest_rs_m = best_rs;
    field.escape_vel_beta = if best_r_over_rs.is_finite() && best_r_over_rs > 0.0 {
        (1.0 / best_r_over_rs).min(1.0).sqrt()
    } else {
        0.0
    };
    field.nearest_compact_name = best_name;
    field.nearest_is_black_hole = best_is_bh;

    // Periodic GR proximity telemetry log (every 2.5 s wall-clock when within 2,500 r_s of a
    // Neutron Star or Black Hole) — strictly suppressed while paused so taking a break never spams logs!
    let is_paused = pause.as_ref().map_or(false, |p| p.0);
    if best_r_over_rs <= 2_500.0 && !is_paused {
        let dt_wall = time.as_ref().map(|t| t.delta_secs()).unwrap_or(0.0);
        *gr_log_timer += dt_wall;
        if *gr_log_timer >= 2.5 {
            *gr_log_timer = 0.0;
            let obj_name = best_log_name.unwrap_or("Compact Object");
            info!(
                "[GR] '{}' | dist={:.2} km ({:.1} r_s) | v={:.2} km/s (β={:.4}) | γ_sr={:.3} γ_grav={:.4} | v_esc={:.2}%c | g={:.1} m/s² | tidal={:.2} g | time={:.4}x | res={:.2} m | AP={:?}",
                obj_name,
                best_dist_m / 1_000.0,
                best_r_over_rs,
                rel_state.velocity.length() / 1_000.0,
                rel_state.beta,
                rel_state.gamma,
                field.grav_gamma,
                field.escape_vel_beta * 100.0,
                shuttle.current_grav_accel,
                field.tidal_accel_m_s2 / 9.80665,
                time_scale,
                shuttle.position_residual.length(),
                shuttle.autopilot_mode,
            );
        }
    } else {
        *gr_log_timer = 2.5; // Log immediately upon entering proximity
    }
}

/// Seamless Ellis-Morris-Thorne Wormhole traversal system:
/// When the player flies inside `dist < throat_radius_m`, maps the shuttle smoothly out of the
/// partner mouth light-years away with zero loading screen while preserving relativistic momentum!
pub fn wormhole_traversal_system(
    time: Res<Time>,
    pause: Res<crate::flight::SimulationPause>,
    mut cooldown: ResMut<WormholeTraversalCooldown>,
    mut shuttle_query: Query<
        (&mut Shuttle, &mut UniversalPosition, &RelativisticState),
        With<Shuttle>,
    >,
    portals_query: Query<(&UniversalPosition, &WormholePortal, Option<&NavTarget>), Without<Shuttle>>,
) {
    let dt = time.delta_secs().min(0.1);
    if cooldown.timer_s > 0.0 {
        cooldown.timer_s = (cooldown.timer_s - dt).max(0.0);
    }
    if cooldown.message_timer_s > 0.0 {
        cooldown.message_timer_s = (cooldown.message_timer_s - dt).max(0.0);
        if cooldown.message_timer_s <= 0.0 {
            cooldown.last_portal_message = None;
        }
    }

    if pause.0 || cooldown.timer_s > 0.0 {
        return;
    }

    let Ok((mut shuttle, mut shuttle_upos, rel_state)) = shuttle_query.get_single_mut() else {
        return;
    };

    for (portal_upos, portal, nav_opt) in portals_query.iter() {
        let rel = -crate::coords::relative_pos_compensated(
            portal_upos.0,
            shuttle_upos.0,
            shuttle.position_residual,
        );
        let dist = rel.length();
        if dist < portal.throat_radius_m {
            // Only traverse when entering inward (or hovering right at throat center)
            let radial_dir = if dist > 1.0 { rel / dist } else { DVec3::Z };
            let radial_v = rel_state.velocity.dot(radial_dir);
            if radial_v <= 5.0 {
                // Emerge smoothly on the opposite side of the partner throat along the flight direction!
                let exit_dir = if rel_state.velocity.length_squared() > 1.0 {
                    rel_state.velocity.normalize()
                } else {
                    -radial_dir
                };
                let exit_offset = exit_dir * (portal.throat_radius_m * 1.35);
                shuttle_upos.0 = portal.destination_pos + exit_offset;
                shuttle.position_residual = DVec3::ZERO;

                // Disengage any autopilot locked onto the entry mouth so it doesn't U-turn back in!
                if shuttle.autopilot_mode != AutopilotMode::Off {
                    shuttle.autopilot_mode = AutopilotMode::Off;
                    shuttle.autopilot_phase = AutopilotPhase::Idle;
                    shuttle.flight_plan.valid = false;
                    shuttle.align_to_target = false;
                    shuttle.braking_active = false;
                }

                cooldown.timer_s = 3.5;
                let from_name = nav_opt.map(|n| n.name).unwrap_or("Wormhole");
                let msg = format!(
                    "WORMHOLE TRAVERSAL COMPLETE: {} → {}",
                    from_name, portal.destination_name
                );
                info!("[WORMHOLE] {}", msg);
                cooldown.last_portal_message = Some(msg);
                cooldown.message_timer_s = 6.0;
                break;
            }
        }
    }
}

/// Synchronizes GPU uniforms for all `GrCompactObjectMaterial` entities (Black Holes, Neutron Stars,
/// and Ellis Wormholes) every frame after `floating_origin_system`.
pub fn gr_compact_optics_system(
    shuttle_query: Query<(&RelativisticState, &UniversalPosition, &Shuttle, Option<&Transform>), With<Shuttle>>,
    camera_query: Query<&Transform, (With<SpaceCamera>, Without<Shuttle>)>,
    optics: Res<RelativisticOpticsConfig>,
    config: Option<Res<RelativisticConfig>>,
    visor: Res<CanopyVisorState>,
    flashlight: Option<Res<crate::world::ShipFlashlightState>>,
    mut compact_query: Query<(
        Entity,
        &MeshMaterial3d<GrCompactObjectMaterial>,
        &UniversalPosition,
        &Transform,
        &CelestialBody,
        &GravitatingCompactObject,
        Option<&crate::celestial::AxialRotation>,
        Option<&WormholePortal>,
        Option<&mut Visibility>,
    )>,
    mut mats: Option<ResMut<Assets<GrCompactObjectMaterial>>>,
) {
    let Some(ref mut gr_mats) = mats else {
        return;
    };
    let Ok((rel_state, shuttle_upos, shuttle, shuttle_tf_opt)) = shuttle_query.get_single() else {
        return;
    };
    let ship_fwd = shuttle_tf_opt
        .map(|tf| tf.forward().as_vec3())
        .unwrap_or(Vec3::NEG_Z);
    let base_hl_power = match flashlight.as_ref().map(|f| f.mode) {
        Some(crate::world::FlashlightMode::HighBeam) => 1.0_f32,
        Some(crate::world::FlashlightMode::Flood) => 0.35_f32,
        _ => 0.0_f32,
    };
    let c = config.as_ref().map(|cfg| cfg.c).unwrap_or(REAL_C);
    let (has_camera, cam_pos, cam_fwd) = camera_query
        .get_single()
        .map(|tf| (true, tf.translation, tf.forward().as_vec3()))
        .unwrap_or((false, Vec3::ZERO, Vec3::NEG_Z));
    let visor_tint = visor.mode.transmittance();

    let rel_zeta = rel_state.rapidity.length();
    let aber_rapidity = if optics.aberration_enabled && rel_zeta > 1e-9 {
        rel_state.rapidity.as_vec3()
    } else {
        Vec3::ZERO
    };
    let (flight_dir, doppler_beta, doppler_gamma) = if optics.doppler_enabled && rel_zeta > 1e-9 {
        (
            (rel_state.rapidity / rel_zeta).as_vec3(),
            rel_state.beta as f32,
            rel_state.gamma as f32,
        )
    } else {
        (Vec3::NEG_Z, 0.0_f32, 1.0_f32)
    };

    for (compact_ent, mat_handle, upos, tf, body, compact, axial_opt, wormhole_opt, mut vis_opt) in
        compact_query.iter_mut()
    {
        if gr_mats.get(&mat_handle.0).is_none() {
            continue;
        }

        let raw_rel = crate::coords::relative_pos_compensated(
            upos.0,
            shuttle_upos.0,
            shuttle.position_residual,
        );
        let raw_dist = raw_rel.length();

        let (metric_r, solid_r, bound_r, theme_or_temp) = match compact.kind {
            CompactObjectKind::BlackHole => {
                let r_s = compact.schwarzschild_radius_m(c).max(1.0);
                // Dormant BH (no accretion disk) still needs wide 24 r_s lensing envelope for Einstein rings!
                let disk_bound = compact.accretion_outer_m * 1.65;
                let r_bound = disk_bound.max(r_s * 24.0);
                (r_s, r_s, r_bound, 7_500.0_f32)
            }
            CompactObjectKind::NeutronStar => {
                let r_s = compact.schwarzschild_radius_m(c).max(1.0);
                let r_solid = body.physical_radius.max(r_s * 1.5);
                let r_bound = r_solid * 16.0;
                (r_s, r_solid, r_bound, 700_000.0_f32)
            }
            CompactObjectKind::Wormhole => {
                let b0 = wormhole_opt
                    .map(|w| w.throat_radius_m)
                    .unwrap_or(body.physical_radius)
                    .max(1.0);
                let r_bound = b0 * 7.5;
                let theme = wormhole_opt.map(|w| w.destination_theme).unwrap_or(0.0);
                (b0, b0, r_bound, theme)
            }
        };

        // Hide physically invisible far-field compact objects (sub-pixel BH/Wormhole envelopes or
        // Neutron Stars > 35 AU beyond naked-eye visibility) so the GPU skips draw calls & RK4 work!
        let invisible_far = tf.scale.x > 2.0
            && match compact.kind {
                CompactObjectKind::NeutronStar => raw_dist > 5.2e12,
                CompactObjectKind::BlackHole => raw_dist > 1.0 && (bound_r / raw_dist) < 0.0002,
                CompactObjectKind::Wormhole => raw_dist > 1.0 && (bound_r / raw_dist) < 0.0001,
            };
        if invisible_far {
            if let Some(ref mut vis) = vis_opt {
                if **vis != Visibility::Hidden {
                    **vis = Visibility::Hidden;
                }
                continue;
            }
        }
        if let Some(ref mut vis) = vis_opt {
            if **vis != Visibility::Inherited {
                **vis = Visibility::Inherited;
            }
        }
        if crate::raytrace::is_proxy_strictly_offscreen(
            has_camera,
            cam_pos,
            cam_fwd,
            tf.translation,
            tf.scale.x,
        ) {
            continue;
        }

        // Match `floating_origin_system`'s landing-skid belly clearance shift for solid Neutron Stars
        // so the Corvette's landing gear rests cleanly on top of the iron crust instead of sinking in!
        let belly_shift = if compact.kind == CompactObjectKind::NeutronStar && raw_dist > 1.0 {
            crate::coords::compute_raytraced_belly_shift(
                body.physical_radius,
                raw_dist,
                raw_rel / raw_dist,
                tf.rotation,
                None,
                shuttle.landed_body == Some(compact_ent),
            )
        } else {
            DVec3::ZERO
        };
        let ro_f64 = cam_pos.as_dvec3() - (raw_rel + belly_shift);
        let cam_dist_f64 = ro_f64.length().max(1.0);
        let c_unit_f64 = (-ro_f64) / cam_dist_f64;

        let rot_q = tf.rotation.normalize();
        let inv_rot_q = rot_q.inverse().normalize();

        let inside_proxy = if (cam_pos - tf.translation).length() < tf.scale.x {
            1.0_f32
        } else {
            0.0_f32
        };

        let grav_blueshift = if optics.doppler_enabled && compact.kind != CompactObjectKind::Wormhole {
            gravitational_time_dilation(cam_dist_f64, metric_r).clamp(1.0, 20.0) as f32
        } else {
            1.0_f32
        };
        let spin_rad_s = axial_opt.map(|a| a.speed_rad_per_sec).unwrap_or(0.0);

        // Physically-attenuated photon-ring headlight boomerang return strength for Black Holes:
        // Inverse-square `(r_s / dist)^2` scaled so aiming High Beam within ~60 r_s (< 1,800 km
        // of Gaia BH1) reflects a clear, delicate 360° circular boomerang ring around the 1.5 r_s photon sphere!
        let hl_boomerang_strength = if compact.kind == CompactObjectKind::BlackHole && base_hl_power > 0.0 {
            let r_over_rs = (cam_dist_f64 / metric_r.max(1.0)).max(1.05);
            let inv_sq = (38.0 / r_over_rs).powi(2).clamp(0.0, 3.6) as f32;
            base_hl_power * inv_sq
        } else {
            0.0
        };

        let new_u = GrCompactUniformData {
            cam_rel_center_and_dist: Vec4::new(
                ro_f64.x as f32,
                ro_f64.y as f32,
                ro_f64.z as f32,
                cam_dist_f64 as f32,
            ),
            center_unit_and_inside: Vec4::new(
                c_unit_f64.x as f32,
                c_unit_f64.y as f32,
                c_unit_f64.z as f32,
                inside_proxy,
            ),
            metric_radii_and_kind: Vec4::new(
                metric_r as f32,
                solid_r as f32,
                bound_r as f32,
                compact.kind.gpu_code(),
            ),
            disk_and_spin: Vec4::new(
                compact.accretion_inner_m as f32,
                compact.accretion_outer_m as f32,
                compact.kerr_spin as f32,
                theme_or_temp,
            ),
            inv_rot_quat: Vec4::new(inv_rot_q.x, inv_rot_q.y, inv_rot_q.z, inv_rot_q.w),
            rot_quat: Vec4::new(rot_q.x, rot_q.y, rot_q.z, rot_q.w),
            aber_rapidity_and_beta: Vec4::new(
                aber_rapidity.x,
                aber_rapidity.y,
                aber_rapidity.z,
                doppler_beta,
            ),
            flight_dir_and_gamma: Vec4::new(
                flight_dir.x,
                flight_dir.y,
                flight_dir.z,
                doppler_gamma,
            ),
            time_visor_gr_spin: Vec4::new(
                (rel_state.coordinate_time % 100_000.0) as f32,
                visor_tint,
                grav_blueshift,
                spin_rad_s,
            ),
            headlight_dir_and_intensity: Vec4::new(
                ship_fwd.x,
                ship_fwd.y,
                ship_fwd.z,
                hl_boomerang_strength,
            ),
        };
        crate::raytrace::update_material_uniform_if_changed(
            gr_mats,
            &mat_handle.0,
            new_u,
            |m| &m.uniform_data,
            |m, u| m.uniform_data = u,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gr_schwarzschild_kerr_dilation_redshift_and_tidal_physics() {
        // 1. Sagittarius A* (4.3e6 M_sun): r_s ≈ 12.70 million km
        let m_sgr_a = 4.3e6 * SOLAR_MASS_KG;
        let rs_bh = schwarzschild_radius_m(m_sgr_a, REAL_C);
        assert!(
            (rs_bh - 12_699_000_000.0).abs() < 1.0e8,
            "4.3e6 M_sun Schwarzschild radius must be ~12.7M km, got {:.0} km",
            rs_bh / 1_000.0
        );

        // Photon sphere (r = 1.5 r_s): γ_grav = 1 / sqrt(1 - 2/3) = sqrt(3) ≈ 1.73205
        let gamma_ps = gravitational_time_dilation(1.5 * rs_bh, rs_bh);
        assert!(
            (gamma_ps - 3.0_f64.sqrt()).abs() < 1e-4,
            "At photon sphere 1.5 r_s, γ_grav must equal sqrt(3) ≈ 1.732, got {}",
            gamma_ps
        );

        // Near horizon (r = 1.01 r_s): γ_grav ≈ 10.05
        let gamma_near = gravitational_time_dilation(1.01 * rs_bh, rs_bh);
        assert!(
            (gamma_near - 10.05).abs() < 0.05,
            "At 1.01 r_s, γ_grav must be ~10.05, got {}",
            gamma_near
        );

        // Gravitational redshift (climbing out) vs blueshift (falling in)
        let g_out = gravitational_frequency_shift(2.0 * rs_bh, 1e6 * rs_bh, rs_bh);
        let g_in = gravitational_frequency_shift(1e6 * rs_bh, 2.0 * rs_bh, rs_bh);
        assert!((g_out - 0.5_f64.sqrt()).abs() < 1e-3, "Light from 2 r_s to infinity redshifted by sqrt(0.5)");
        assert!((g_in - 2.0_f64.sqrt()).abs() < 1e-3, "Light from infinity to 2 r_s blueshifted by sqrt(2)");

        // Supermassive BH tidal force at horizon is gentle (< 0.2 m/s² across 167 m hull -> survivable crossing!),
        // whereas 2.08 M_sun Neutron Star at 50 km has massive spaghettification tidal gradient (> 1e5 m/s²)!
        let tidal_bh_horizon = tidal_acceleration_m_s2(m_sgr_a, rs_bh, SHIP_TIDAL_LENGTH_M);
        let tidal_ns_50km = tidal_acceleration_m_s2(2.08 * SOLAR_MASS_KG, 50_000.0, SHIP_TIDAL_LENGTH_M);
        assert!(
            tidal_bh_horizon < 0.2 && tidal_bh_horizon > 0.01,
            "Supermassive BH tidal gradient at horizon must be gentle (~0.09 m/s²), got {}",
            tidal_bh_horizon
        );
        assert!(
            tidal_ns_50km > 500_000.0,
            "Neutron Star at 50 km must exert extreme tidal gradient (>500 km/s²), got {}",
            tidal_ns_50km
        );

        // Kerr ISCO: Schwarzschild a*=0 -> 3.0 r_s; fast Kerr a*=0.94 -> ~1.01 r_s
        assert!((kerr_prograde_isco_rs(0.0) - 3.0).abs() < 1e-4);
        let isco_94 = kerr_prograde_isco_rs(0.94);
        assert!(isco_94 > 0.95 && isco_94 < 1.10, "Kerr a*=0.94 ISCO must be ~1.01 r_s, got {}", isco_94);

        // Ellis wormhole throat areal radius r(0) == b_0 and strictly grows symmetrically for ±l
        let b0 = 800_000.0;
        assert_eq!(ellis_wormhole_radius_m(0.0, b0), b0);
        assert!((ellis_wormhole_radius_m(b0, b0) - ellis_wormhole_radius_m(-b0, b0)).abs() < 1e-6);

        // Sol grazing light deflection (Eddington 1919 eclipse measurement: 1.75 arcsec = 8.485e-6 rad!)
        let rs_sol = schwarzschild_radius_m(SOLAR_MASS_KG, REAL_C);
        let alpha_sol = einstein_deflection_rad(rs_sol, 696_340_000.0);
        assert!(
            (alpha_sol - 8.485e-6).abs() < 2.0e-7,
            "Solar limb Einstein deflection must match Eddington's 1.75\" (~8.49e-6 rad), got {:e}",
            alpha_sol
        );
    }

    #[test]
    fn test_gravitational_time_dilation_and_event_horizon_detection_system() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(RelativisticConfig {
            c: REAL_C,
            time_scale: 1.0,
        });
        app.insert_resource(crate::flight::SimulationPause(false));
        app.init_resource::<GravitationalFieldState>();
        app.init_resource::<crate::flight::SimulationStepState>();

        let m_bh = 4.3e6 * SOLAR_MASS_KG;
        let rs = schwarzschild_radius_m(m_bh, REAL_C);

        app.world_mut().spawn((
            UniversalPosition(DVec3::ZERO),
            GravitatingCompactObject {
                kind: CompactObjectKind::BlackHole,
                mass_kg: m_bh,
                kerr_spin: 0.94,
                accretion_inner_m: rs * 1.25,
                accretion_outer_m: rs * 14.0,
            },
            NavTarget {
                name: "Sagittarius A*",
                classification: "Black Hole",
                radius_m: rs,
            },
        ));

        // Stationary ship (β = 0, γ_kin = 1.0) hovering at r = 1.5 r_s (photon sphere -> γ_grav = sqrt(3) ≈ 1.732)
        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                RelativisticState::default(),
                UniversalPosition(DVec3::new(0.0, 0.0, 1.5 * rs)),
            ))
            .id();

        app.add_systems(
            Update,
            (gravitational_field_system, crate::flight::shuttle_time_system).chain(),
        );
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        app.update();

        let gf = app.world().resource::<GravitationalFieldState>();
        assert!((gf.grav_gamma - 3.0_f64.sqrt()).abs() < 1e-3);
        assert!(!gf.inside_event_horizon);

        let rel = app.world().get::<RelativisticState>(shuttle_ent).unwrap();
        let ratio = rel.coordinate_time / rel.proper_time.max(1e-9);
        assert!(
            (ratio - 3.0_f64.sqrt()).abs() < 1e-3,
            "Universe clock must tick sqrt(3)x faster than stationary ship clock at 1.5 r_s, got {:.4}",
            ratio
        );

        // Move ship inside Event Horizon (r = 0.7 r_s): inside_event_horizon flag must engage!
        app.world_mut()
            .get_mut::<UniversalPosition>(shuttle_ent)
            .unwrap()
            .0 = DVec3::new(0.0, 0.0, 0.7 * rs);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();

        let gf_in = app.world().resource::<GravitationalFieldState>();
        assert!(gf_in.inside_event_horizon, "Ship at 0.7 r_s must be flagged inside Event Horizon");
    }

    #[test]
    fn test_wormhole_traversal_teleports_ship_seamlessly_and_sets_cooldown() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(crate::flight::SimulationPause(false));
        app.init_resource::<WormholeTraversalCooldown>();

        let mouth_a_pos = DVec3::new(45.0 * crate::celestial::ASTRONOMICAL_UNIT, 0.0, 0.0);
        let mouth_b_pos = DVec3::new(4.20 * LIGHT_YEAR_METERS, 0.0, 0.0);
        let b0 = 800_000.0;

        app.world_mut().spawn((
            UniversalPosition(mouth_a_pos),
            WormholePortal {
                throat_radius_m: b0,
                destination_pos: mouth_b_pos,
                destination_name: "Sagittarius A* Sector",
                destination_theme: 0.0,
            },
            NavTarget {
                name: "Wormhole -> Sagittarius A*",
                classification: "Ellis-Morris-Thorne Wormhole",
                radius_m: b0,
            },
        ));

        // Shuttle flying inward right inside Mouth A's throat (`dist = 400 km < 800 km`)
        let v_in = DVec3::new(0.0, 0.0, -50_000.0);
        let mut rel = RelativisticState::default();
        rel.rapidity = crate::relativity::rapidity_from_velocity(v_in, REAL_C);
        rel.update_from_rapidity(REAL_C);

        let shuttle_ent = app
            .world_mut()
            .spawn((
                Shuttle::default(),
                UniversalPosition(mouth_a_pos + DVec3::new(0.0, 0.0, 400_000.0)),
                rel,
            ))
            .id();

        app.add_systems(Update, wormhole_traversal_system);
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(16));
        app.update();

        let new_pos = app.world().get::<UniversalPosition>(shuttle_ent).unwrap().0;
        let dist_to_b = (new_pos - mouth_b_pos).length();
        assert!(
            dist_to_b < b0 * 2.0 && dist_to_b > b0,
            "Shuttle must emerge cleanly outside partner Mouth B (dist={:.0} m, b0={:.0} m)",
            dist_to_b,
            b0
        );
        let cd = app.world().resource::<WormholeTraversalCooldown>();
        assert!(cd.timer_s > 2.0, "Traversal cooldown must prevent instant ping-pong back into Mouth B");
    }
}

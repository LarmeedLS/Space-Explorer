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
/// Federal Corvette hull dimensions (meters) for exact tidal gradient & rigid-body principal inertia tensor
pub const SHIP_TIDAL_LENGTH_M: f64 = 167.0;
pub const SHIP_TIDAL_WIDTH_M: f64 = 87.0;
pub const SHIP_TIDAL_HEIGHT_M: f64 = 28.0;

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
    /// True when the shuttle is actively integrated in Gullstrand–Painlevé / Kerr-Schild coordinates
    pub gp_active: bool,
    /// Local Gullstrand–Painlevé Lorentz factor `γ_loc = dT_GP / dτ` (finite across `r = r_s`!)
    pub gp_local_gamma: f64,
    /// Kerr Lense–Thirring frame-dragging swirl speed `|v_LT| / c` at the shuttle's position
    pub frame_dragging_beta: f64,
    /// Relative position vector `r_ship - r_body` (m) of the dominant compact object for tidal torque
    pub dominant_rel_from_body: DVec3,
    /// Mass (kg) of the dominant compact object for gravity-gradient tidal torque
    pub dominant_mass_kg: f64,
    /// Exact de Sitter geodetic gyroscopic precession angular velocity `Ω_geo` in world space (rad/s)
    pub schiff_geodetic_omega: DVec3,
    /// Exact Kerr Lense–Thirring gravitomagnetic precession angular velocity `Ω_LT` in world space (rad/s)
    pub schiff_lt_omega: DVec3,
    /// Total Schiff gyroscopic precession angular velocity `Ω_Schiff = Ω_geo + Ω_LT` in world space (rad/s)
    pub schiff_total_omega: DVec3,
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
            gp_active: false,
            gp_local_gamma: 1.0,
            frame_dragging_beta: 0.0,
            dominant_rel_from_body: DVec3::ZERO,
            dominant_mass_kg: 0.0,
            schiff_geodetic_omega: DVec3::ZERO,
            schiff_lt_omega: DVec3::ZERO,
            schiff_total_omega: DVec3::ZERO,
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

/// Effective physical & GPU lensing geometry for a compact object at the active speed of light `c`.
/// Shared by `gr_compact_optics_system`, `floating_origin_system` (`src/coords.rs`), and
/// `gravitational_field_system` so the ray-tracing proxy sphere ALWAYS strictly encloses the
/// shader's live `r_s(c)` & lensing ring with zero polygon clipping at any custom `c`!
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectiveCompactGeometry {
    /// Characteristic metric radius (`r_s = 2GM/c^2` for BH/NS, `b_0` throat for Wormhole)
    pub metric_r: f64,
    /// Solid crust or Event Horizon radius (`r_s` for BH or collapsed NS, `R_ns` for non-collapsed NS)
    pub solid_r: f64,
    /// Outer GR lensing/accretion envelope radius `R_bound`
    pub bound_r: f64,
    /// Effective render kind (a Neutron Star collapses into a Black Hole if custom `c` makes `r_s >= R_ns`)
    pub effective_kind: CompactObjectKind,
    /// Peak surface/disk temperature (K) or wormhole destination theme
    pub theme_or_temp: f32,
}

/// Computes the exact physical & GPU lensing geometry of a compact object at speed of light `c`.
pub fn effective_compact_geometry(
    compact: &GravitatingCompactObject,
    physical_radius_m: f64,
    wormhole_opt: Option<&WormholePortal>,
    c: f64,
) -> EffectiveCompactGeometry {
    match compact.kind {
        CompactObjectKind::BlackHole => {
            let r_s = compact.schwarzschild_radius_m(c).max(1.0);
            let disk_bound = compact.accretion_outer_m * 1.65;
            let r_bound = disk_bound.max(r_s * 24.0);
            // Supermassive BHs (Sagittarius A* 4.3e6 M_sun) host realistic quiescent EHT ADAF plasma
            // (~4,000 K peak so approaching side glows warm golden-white and receding side glows molten amber-red),
            // whereas stellar-mass X-ray binary disks burn hotter (~7,500 K).
            let disk_temp_k = if compact.mass_kg > 1.0e5 * SOLAR_MASS_KG {
                4_000.0
            } else {
                7_500.0
            };
            EffectiveCompactGeometry {
                metric_r: r_s,
                solid_r: r_s,
                bound_r: r_bound,
                effective_kind: CompactObjectKind::BlackHole,
                theme_or_temp: disk_temp_k,
            }
        }
        CompactObjectKind::NeutronStar => {
            let r_s = compact.schwarzschild_radius_m(c).max(1.0);
            let r_crust = physical_radius_m.max(1.0);
            if r_s >= r_crust {
                // Physically, once custom `c` pushes r_s = 2GM/c^2 past the 11.5 km iron crust,
                // no light can escape the crust — the Neutron Star has collapsed inside its own Event Horizon!
                EffectiveCompactGeometry {
                    metric_r: r_s,
                    solid_r: r_s,
                    bound_r: r_s * 24.0,
                    effective_kind: CompactObjectKind::BlackHole,
                    theme_or_temp: 7_500.0,
                }
            } else {
                // Keep exact physical crust radius (zero artificial inflation!) while scaling the
                // outer lensing envelope with r_s(c) so Einstein rings never clip against the proxy.
                let r_bound = (r_crust * 16.0).max(r_s * 24.0);
                EffectiveCompactGeometry {
                    metric_r: r_s,
                    solid_r: r_crust,
                    bound_r: r_bound,
                    effective_kind: CompactObjectKind::NeutronStar,
                    theme_or_temp: 700_000.0,
                }
            }
        }
        CompactObjectKind::Wormhole => {
            let b0 = wormhole_opt
                .map(|w| w.throat_radius_m)
                .unwrap_or(physical_radius_m)
                .max(1.0);
            let r_bound = b0 * 7.5;
            let theme = wormhole_opt.map(|w| w.destination_theme).unwrap_or(0.0);
            EffectiveCompactGeometry {
                metric_r: b0,
                solid_r: b0,
                bound_r: r_bound,
                effective_kind: CompactObjectKind::Wormhole,
                theme_or_temp: theme,
            }
        }
    }
}

/// Shared visibility/activation gate deciding whether a compact object activates
/// `UnifiedSkyCurvedDome` (`unified_sky_curved.wgsl`). Shared by both `unified_sky_update_system`
/// and `celestial_optics_system` so curved foreground-star lensing and flat-space suppression
/// flip atomically on the exact same frame with zero race or blink.
pub fn is_compact_object_sky_active(
    raw_dist: f64,
    compact: &GravitatingCompactObject,
    geom: &EffectiveCompactGeometry,
) -> bool {
    match geom.effective_kind {
        CompactObjectKind::NeutronStar => {
            raw_dist <= 5.2e12 || (geom.bound_r / raw_dist.max(1.0)) >= 0.0002
        }
        CompactObjectKind::BlackHole => {
            let has_luminous_disk = compact.accretion_outer_m > compact.accretion_inner_m
                && compact.accretion_outer_m > 1.0;
            if has_luminous_disk {
                raw_dist <= 5.5 * LIGHT_YEAR_METERS
                    || (geom.bound_r / raw_dist.max(1.0)) >= 0.0002
            } else {
                raw_dist <= 1.0 || (geom.bound_r / raw_dist) >= 0.0001
            }
        }
        CompactObjectKind::Wormhole => {
            raw_dist <= 1.0 || (geom.bound_r / raw_dist) >= 0.0001
        }
    }
}

/// Shared deterministic gate (Phase 3 — Step 3.1) deciding whether a foreground luminous star
/// (`Star S2`, `Sol`, etc.) should be rendered directly along the curved RK4 / weak-field
/// null geodesics inside `unified_sky_curved.wgsl` instead of flat-space `sun.wgsl` / `solar_corona.wgsl`.
///
/// Guarantees:
/// - Star S2 orbiting Sagittarius A* bends authentically into sapphire Einstein arcs & double images
///   behind Sgr A* and is 100% occluded by the Kerr D-shadow & Event Horizon (even inside `r < 1.0 r_s`!).
/// - Hovering close to Star S2 (`< 35 R_star` with Sgr A* far away) preserves its high-resolution
///   textured granulation & 3D volumetric corona in `sun.wgsl` / `solar_corona.wgsl`.
/// - Local 1 AU Sol inside an expanded custom-`c` horizon preserves f32 precision without cancellation.
pub fn should_lens_foreground_star(
    cam_to_bh: DVec3,
    bh_metric_r: f64,
    bh_kind: CompactObjectKind,
    cam_to_star: DVec3,
    star_radius_m: f64,
    star_temp_k: f32,
) -> bool {
    let dist_bh = cam_to_bh.length();
    let dist_star = cam_to_star.length();
    if dist_star <= 1.0 || bh_metric_r <= 0.0 || star_radius_m <= 0.0 {
        return false;
    }

    // Only stars bright enough to be visible from the camera (`eq_dist_ly < 75 ly`, matching `sun.wgsl`).
    let r_ratio = star_radius_m / crate::lighting::SOLAR_RADIUS_M;
    let t_k = (star_temp_k.max(1_000.0)) as f64;
    let sol_planck_denom = (26_160.0_f64 / 5_778.0).exp() - 1.0;
    let planck_ratio = sol_planck_denom / ((26_160.0 / t_k).exp() - 1.0).max(1e-6);
    let lum_dist_scale = (r_ratio * r_ratio * planck_ratio).clamp(1e-4, 1.0e8).sqrt();
    let eq_dist_ly = (dist_star / LIGHT_YEAR_METERS) / lum_dist_scale;
    if eq_dist_ly >= 75.0 {
        return false;
    }

    let bh_in_front = dist_bh < dist_star * 0.98
        && dist_bh > 1.0
        && (cam_to_bh / dist_bh).dot(cam_to_star / dist_star) > 0.35;
    let inside_or_near_horizon =
        bh_kind == CompactObjectKind::BlackHole && dist_bh <= 2.5 * bh_metric_r;

    // Preserve full high-resolution photosphere granulation & 3D corona when hovering right next to the star
    // unless the compact object is directly in front of the star or camera is at/inside the horizon.
    if dist_star < 35.0 * star_radius_m && !bh_in_front && !inside_or_near_horizon {
        return false;
    }

    // Keep f32 `star_pos_u - cam_pos_u` well-conditioned if custom `c` expands `r_s` to thousands of ly
    // while camera & local star (e.g. Terra & Sol) are only 1 AU apart.
    if dist_star < 1.0e-3 * bh_metric_r && !bh_in_front {
        return false;
    }

    let dist_star_bh = (cam_to_star - cam_to_bh).length();
    let in_bh_well = dist_bh <= 0.75 * dist_star || inside_or_near_horizon;
    let bound_to_compact = dist_star_bh <= 50_000.0 * bh_metric_r && dist_star >= 0.35 * dist_bh;
    in_bh_well || bh_in_front || bound_to_compact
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

/// Exact rigid-body gravity-gradient tidal angular acceleration `α_tidal = I⁻¹ [ (3GM / r³) (r̂ × I r̂) ]`
/// in the Federal Corvette's local principal body frame (`+X` right 87 m, `+Y` up 28 m, `-Z` forward 167 m).
///
/// Naturally pulls the elongated nose-tail axis (`±Z`, smallest principal moment `I_z`) into radial
/// alignment with the gravitating body, and vanishes identically at exact radial equilibrium (`0°` / `180°`).
#[inline]
pub fn gravity_gradient_tidal_angular_accel_local(
    rel_from_body: DVec3,
    mass_kg: f64,
    ship_rot: Quat,
) -> Vec3 {
    let r2 = rel_from_body.length_squared();
    if mass_kg <= 0.0 || r2 <= 1.0 {
        return Vec3::ZERO;
    }
    let r = r2.sqrt();
    let r_hat_world = (rel_from_body / r).as_vec3();
    let n = (ship_rot.inverse() * r_hat_world).normalize_or_zero();
    if n.length_squared() < 0.5 {
        return Vec3::ZERO;
    }

    // Principal moments of inertia (mass/12 factor cancels identically in I⁻¹ τ!):
    const IX: f64 = SHIP_TIDAL_HEIGHT_M * SHIP_TIDAL_HEIGHT_M + SHIP_TIDAL_LENGTH_M * SHIP_TIDAL_LENGTH_M;
    const IY: f64 = SHIP_TIDAL_WIDTH_M * SHIP_TIDAL_WIDTH_M + SHIP_TIDAL_LENGTH_M * SHIP_TIDAL_LENGTH_M;
    const IZ: f64 = SHIP_TIDAL_WIDTH_M * SHIP_TIDAL_WIDTH_M + SHIP_TIDAL_HEIGHT_M * SHIP_TIDAL_HEIGHT_M;

    // Cap effective `3GM/r^3` at 25.0 s^-2 for ultra-close stellar-mass compact objects while staying
    // 100% exact everywhere `3GM/r^3 <= 25 s^-2` (all planets + Sagittarius A* down to r = 0.032 r_s!).
    let k = ((3.0 * GRAVITATIONAL_CONSTANT * mass_kg) / (r2 * r)).min(25.0);
    let nx = n.x as f64;
    let ny = n.y as f64;
    let nz = n.z as f64;

    let alpha_x = k * ((IZ - IY) / IX) * ny * nz;
    let alpha_y = k * ((IX - IZ) / IY) * nz * nx;
    let alpha_z = k * ((IY - IX) / IZ) * nx * ny;
    Vec3::new(alpha_x as f32, alpha_y as f32, alpha_z as f32)
}

/// Exact Schiff (1960) General Relativistic gyroscopic precession angular velocity (rad/s, world space):
///
///   Ω_Schiff = Ω_geodetic + Ω_LT
///   Ω_geodetic = (3 G M / (2 c² r³)) (r × v) = (3 r_s / (4 r³)) (r × v)
///   Ω_LT       = (G / (c² r³)) [ 3 r̂ (r̂ · J) - J ] = (a* c r_s² / (4 r³)) [ 3 r̂ (r̂ · ŝ) - ŝ ]
///
/// Returns `(omega_geodetic, omega_lt)` in world coordinates (rad/s).
/// Matches NASA Gravity Probe B (`6.61 "/yr` geodetic in Earth polar orbit; `+2` polar / `-1` equatorial
/// gravitomagnetic Lense–Thirring dipole precession).
#[inline]
pub fn schiff_gyroscopic_precession_rad_s(
    rel_from_body: DVec3,
    rel_vel: DVec3,
    r_s: f64,
    kerr_spin: f64,
    spin_axis: DVec3,
    c: f64,
) -> (DVec3, DVec3) {
    let r_raw = rel_from_body.length();
    if r_raw <= 1.0 || r_s <= 1e-6 || c <= 1.0 {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    let r = r_raw.max(r_s * crate::relativity::GP_CORE_CUTOFF_RS);
    let r3 = r * r * r;
    let r_hat = rel_from_body / r_raw;

    // 1. Exact de Sitter geodetic precession: Ω_geo = (3 r_s / (4 r³)) (r × v)
    let omega_geo = rel_from_body.cross(rel_vel) * ((0.75 * r_s) / r3);

    // 2. Exact Kerr Lense–Thirring gravitomagnetic dipole precession:
    //    G J / c² = (a* c r_s² / 4) ŝ  =>  Ω_LT = (a* c r_s² / (4 r³)) [ 3 r̂ (r̂ · ŝ) - ŝ ]
    let a_star = kerr_spin.clamp(-0.998, 0.998);
    let omega_lt = if a_star.abs() > 1e-9 {
        let s_hat = if spin_axis.length_squared() > 0.5 {
            spin_axis.normalize()
        } else {
            DVec3::Y
        };
        let dipole = r_hat * (3.0 * r_hat.dot(s_hat)) - s_hat;
        dipole * ((0.25 * a_star * c * r_s * r_s) / r3)
    } else {
        DVec3::ZERO
    };

    (omega_geo, omega_lt)
}

/// Exact Bardeen-Press-Teukolsky prograde ISCO radius in units of Schwarzschild radius `r_s = 2M`:
/// returns `3.0` for non-spinning Schwarzschild (`a* = 0`), down to `~0.62` for extremal Kerr (`a* = 0.998`).
#[inline]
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
        /// XYZ = unit direction from ship to Galactic Center (Sgr A*), W = 3D bulge wrap factor `[0, 1]`
        pub mw_center_and_bulge: Vec4,
        /// X = diffuse Milky Way exposure visibility, Y = apparent galactic plane tilt `sin(b_offset)`,
        /// Z = `1.0` if Doppler shift is enabled (`0.0` otherwise), W = reserved
        pub mw_vis_tilt_doppler: Vec4,
    }

    /// Custom Bevy Material rendering Black Holes, Neutron Stars, and Ellis Wormholes via
    /// per-pixel 4th-order Runge-Kutta null-geodesic ray-marching (`assets/shaders/gr_compact.wgsl`).
    /// Binds the exact shared 12,000-star spatial GPU catalog (`star_cells` + `star_entries`) so
    /// real background stars bend 1:1 seamlessly into Einstein rings with ZERO two-layer fade!
    #[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
    pub struct GrCompactObjectMaterial {
        #[uniform(0)]
        pub uniform_data: GrCompactUniformData,
        #[storage(1, read_only)]
        pub star_cells: Handle<ShaderStorageBuffer>,
        #[storage(2, read_only)]
        pub star_entries: Handle<ShaderStorageBuffer>,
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
            _key: MaterialPipelineKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            descriptor.primitive.cull_mode = crate::raytrace::RAY_PROXY_CULL_MODE;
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
            Entity,
            &UniversalPosition,
            &GravitatingCompactObject,
            Option<&CelestialBody>,
            Option<&crate::celestial::BodyVelocity>,
            Option<&NavTarget>,
            Option<&WormholePortal>,
            Option<&Transform>,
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
    let mut best_rel_from_body = DVec3::ZERO;
    let mut best_mass_kg = 0.0_f64;
    let mut best_frame_drag_beta = 0.0_f64;
    let mut best_schiff_geo = DVec3::ZERO;
    let mut best_schiff_lt = DVec3::ZERO;

    for (_ent, upos, compact, body_opt, vel_opt, nav_opt, wormhole_opt, tf_opt) in
        compact_query.iter()
    {
        if wormhole_opt.is_some() || compact.mass_kg <= 0.0 {
            continue;
        }
        let r_s = compact.schwarzschild_radius_m(c);
        if r_s <= 1e-6 {
            continue;
        }
        let phys_r = body_opt
            .map(|b| b.physical_radius)
            .or_else(|| nav_opt.map(|n| n.radius_m))
            .unwrap_or(r_s);
        let eff_is_bh = compact.kind == CompactObjectKind::BlackHole
            || (compact.kind == CompactObjectKind::NeutronStar && r_s >= phys_r);
        let rel_from_body = -crate::coords::relative_pos_compensated(
            upos.0,
            shuttle_upos.0,
            shuttle.position_residual,
        );
        let dist = rel_from_body.length().max(1.0);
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
            best_is_bh = eff_is_bh;
            best_rel_from_body = rel_from_body;
            best_mass_kg = compact.mass_kg;
            best_log_name = nav_opt.map(|n| n.name);
            let spin_axis = tf_opt
                .map(|tf| (tf.rotation * Vec3::Y).as_dvec3().normalize_or_zero())
                .filter(|v| v.length_squared() > 0.5)
                .unwrap_or(DVec3::Y);
            let body_vel = vel_opt.map(|v| v.0).unwrap_or(DVec3::ZERO);
            let rel_vel = if shuttle.gp_active_body.is_some() {
                shuttle.gp_coord_velocity
            } else {
                rel_state.velocity - body_vel
            };
            let (omega_geo, omega_lt) = schiff_gyroscopic_precession_rad_s(
                rel_from_body,
                rel_vel,
                r_s,
                compact.kerr_spin,
                spin_axis,
                c,
            );
            best_schiff_geo = omega_geo;
            best_schiff_lt = omega_lt;

            if r_over_rs < 150.0 {
                best_name = nav_opt.map(|n| n.name.to_string());
                if compact.kerr_spin.abs() > 1e-6 {
                    let (omega_kerr, _) = crate::relativity::kerr_frame_dragging_omega_and_grad(
                        rel_from_body,
                        r_s,
                        compact.kerr_spin,
                        spin_axis,
                        c,
                    );
                    best_frame_drag_beta = (spin_axis.cross(rel_from_body) * omega_kerr).length() / c;
                }
            }
        }

        if eff_is_bh && dist < r_s {
            inside_horizon = true;
        }
    }

    let gp_active = shuttle.gp_active_body.is_some();
    let gp_local_gamma = if gp_active {
        shuttle.gp_local_rapidity.length().cosh().max(1.0)
    } else {
        rel_state.gamma * max_grav_gamma
    };

    field.grav_gamma = max_grav_gamma;
    field.gp_active = gp_active;
    field.gp_local_gamma = gp_local_gamma;
    field.frame_dragging_beta = best_frame_drag_beta;
    field.dominant_rel_from_body = best_rel_from_body;
    field.dominant_mass_kg = best_mass_kg;
    field.schiff_geodetic_omega = best_schiff_geo;
    field.schiff_lt_omega = best_schiff_lt;
    field.schiff_total_omega = best_schiff_geo + best_schiff_lt;
    field.total_time_dilation = if gp_active {
        gp_local_gamma
    } else {
        rel_state.gamma * max_grav_gamma
    };
    field.tidal_accel_m_s2 = max_tidal;
    // Exact observer-tetrad sky shift when in Gullstrand–Painlevé river mode (smoothly finite ~0.5x
    // across r = r_s in free fall instead of blowing up to 1,000x static hover blueshift!)
    field.sky_blueshift_factor = if gp_active && best_rs > 1.0 && best_rel_from_body.length_squared() > 1.0 {
        let u_loc = crate::relativity::rapidity_to_u_loc(shuttle.gp_local_rapidity, c);
        let v_loc = crate::relativity::u_loc_to_v_loc(u_loc, c);
        crate::relativity::gp_observer_sky_blueshift(
            best_rel_from_body,
            v_loc,
            gp_local_gamma,
            best_rs,
            c,
        )
    } else {
        max_grav_gamma
    };
    field.inside_event_horizon = inside_horizon;
    field.nearest_r_over_rs = best_r_over_rs;
    field.nearest_rs_m = best_rs;
    field.escape_vel_beta = if best_r_over_rs.is_finite() && best_r_over_rs > 0.0 {
        (1.0 / best_r_over_rs).sqrt()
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
                "[GR] '{}' | dist={:.2} km ({:.1} r_s) | v={:.2} km/s (β={:.4}) | γ_sr={:.3} γ_grav={:.4} | v_esc={:.2}%c | g={:.1} m/s² | tidal={:.2} g | gyro={:.3}°/s | ang={:.1}°/s | sas={} | time={:.4}x | res={:.2} m | AP={:?}",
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
                field.schiff_total_omega.length().to_degrees(),
                shuttle.smoothed_angular_speed_deg,
                if shuttle.flight_assist { "ON" } else { "OFF" },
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
                shuttle.gp_active_body = None;
                shuttle.gp_local_rapidity = DVec3::ZERO;
                shuttle.gp_coord_velocity = DVec3::ZERO;
                shuttle.gp_singularity_warning = false;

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
#[allow(dead_code)]
pub fn gr_compact_optics_system(
    shuttle_query: Query<(&RelativisticState, &UniversalPosition, &Shuttle, Option<&Transform>), With<Shuttle>>,
    camera_query: Query<&Transform, (With<SpaceCamera>, Without<Shuttle>)>,
    optics: Res<RelativisticOpticsConfig>,
    config: Option<Res<RelativisticConfig>>,
    visor: Res<CanopyVisorState>,
    flashlight: Option<Res<crate::world::ShipFlashlightState>>,
    compact_query: Query<(
        Entity,
        &MeshMaterial3d<GrCompactObjectMaterial>,
        &UniversalPosition,
        &Transform,
        &CelestialBody,
        &GravitatingCompactObject,
        Option<&crate::celestial::AxialRotation>,
        Option<&WormholePortal>,
        Option<&Visibility>,
    )>,
    mut mats: Option<ResMut<Assets<GrCompactObjectMaterial>>>,
    mut commands: Commands,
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
    let ship_pos_ly = shuttle_upos.0 / LIGHT_YEAR_METERS;
    let (mw_gc_dir, mw_bulge_wrap, mw_plane_tilt_sin, mw_height_atten) =
        crate::stars::compute_milky_way_3d_view(ship_pos_ly);
    let mw_visor_tint = match visor.mode {
        crate::celestial::CanopyVisorMode::Clear => 1.0_f32,
        crate::celestial::CanopyVisorMode::Polarized => 0.85_f32,
        crate::celestial::CanopyVisorMode::SolarFilter => 0.25_f32,
    };
    let mw_vis = (mw_visor_tint * mw_height_atten).clamp(0.0, 1.0);
    let mw_doppler_flag = if optics.doppler_enabled { 1.0_f32 } else { 0.0_f32 };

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

    for (compact_ent, mat_handle, upos, tf, body, compact, axial_opt, wormhole_opt, vis_opt) in
        compact_query.iter()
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

        let geom = effective_compact_geometry(compact, body.physical_radius, wormhole_opt, c);
        let metric_r = geom.metric_r;
        let solid_r = geom.solid_r;
        let bound_r = geom.bound_r;
        let theme_or_temp = geom.theme_or_temp;
        let effective_kind = geom.effective_kind;

        // Hide physically invisible far-field compact objects (sub-pixel BH/Wormhole envelopes or
        // Neutron Stars > 35 AU beyond naked-eye visibility) so the GPU skips draw calls & RK4 work!
        let invisible_far = tf.scale.x > 2.0
            && match effective_kind {
                CompactObjectKind::NeutronStar => raw_dist > 5.2e12 && (bound_r / raw_dist.max(1.0)) < 0.0002,
                CompactObjectKind::BlackHole => {
                    let has_luminous_disk = compact.accretion_outer_m > compact.accretion_inner_m
                        && compact.accretion_outer_m > 1.0;
                    if has_luminous_disk {
                        raw_dist > 5.0 * LIGHT_YEAR_METERS && (bound_r / raw_dist.max(1.0)) < 0.0002
                    } else {
                        raw_dist > 1.0 && (bound_r / raw_dist) < 0.0002
                    }
                }
                CompactObjectKind::Wormhole => raw_dist > 1.0 && (bound_r / raw_dist) < 0.0001,
            };
        if invisible_far {
            if let Some(vis) = vis_opt {
                if *vis != Visibility::Hidden {
                    commands.entity(compact_ent).insert(Visibility::Hidden);
                }
                continue;
            }
        }
        if let Some(vis) = vis_opt {
            if *vis != Visibility::Inherited {
                commands.entity(compact_ent).insert(Visibility::Inherited);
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
        let belly_shift = if effective_kind == CompactObjectKind::NeutronStar && raw_dist > 1.0 {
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

        let grav_blueshift = if optics.doppler_enabled && effective_kind != CompactObjectKind::Wormhole {
            gravitational_time_dilation(cam_dist_f64, metric_r).clamp(1.0, 20.0) as f32
        } else {
            1.0_f32
        };
        let spin_rad_s = axial_opt.map(|a| a.speed_rad_per_sec).unwrap_or(0.0);

        // Physically-attenuated photon-ring headlight boomerang return strength for Black Holes:
        // Inverse-square `(r_s / dist)^2` scaled so aiming High Beam within ~60 r_s (< 1,800 km
        // of Gaia BH1) reflects a clear, delicate 360° circular boomerang ring around the 1.5 r_s photon sphere!
        let hl_boomerang_strength = if effective_kind == CompactObjectKind::BlackHole && base_hl_power > 0.0 {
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
                effective_kind.gpu_code(),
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
            mw_center_and_bulge: Vec4::new(
                mw_gc_dir.x,
                mw_gc_dir.y,
                mw_gc_dir.z,
                mw_bulge_wrap,
            ),
            mw_vis_tilt_doppler: Vec4::new(mw_vis, mw_plane_tilt_sin, mw_doppler_flag, 0.0),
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

    #[test]
    fn test_custom_c_compact_geometry_bh_growth_and_ns_collapse() {
        // 1. Gaia BH1 (9.62 M_sun): r_s grows as 1/c^2 and bound_r stays 24 * r_s
        let bh = GravitatingCompactObject {
            kind: CompactObjectKind::BlackHole,
            mass_kg: 9.62 * SOLAR_MASS_KG,
            kerr_spin: 0.15,
            accretion_inner_m: 0.0,
            accretion_outer_m: 0.0,
        };
        let rs_real = bh.schwarzschild_radius_m(REAL_C);
        let g_bh_real = effective_compact_geometry(&bh, rs_real, None, REAL_C);
        let g_bh_slow = effective_compact_geometry(&bh, rs_real, None, REAL_C * 0.1);
        assert_eq!(g_bh_slow.effective_kind, CompactObjectKind::BlackHole);
        assert!(
            (g_bh_slow.metric_r / g_bh_real.metric_r - 100.0).abs() < 1e-4,
            "Lowering c by 10x must grow Black Hole r_s by 100x"
        );
        assert!(
            (g_bh_slow.bound_r - g_bh_slow.metric_r * 24.0).abs() < 1.0,
            "Lensing bound_r must track dynamic 24 * r_s(c) so Einstein ring never clips"
        );

        // 2. RX J1856.5-3754 (1.40 M_sun, 11.5 km crust):
        let ns = GravitatingCompactObject {
            kind: CompactObjectKind::NeutronStar,
            mass_kg: 1.40 * SOLAR_MASS_KG,
            kerr_spin: 0.08,
            accretion_inner_m: 0.0,
            accretion_outer_m: 0.0,
        };
        let r_crust = 11_500.0;
        // At real c (r_s = 4.13 km < 11.5 km): stays Neutron Star with EXACT 11.5 km crust
        let g_ns_real = effective_compact_geometry(&ns, r_crust, None, REAL_C);
        assert_eq!(g_ns_real.effective_kind, CompactObjectKind::NeutronStar);
        assert_eq!(g_ns_real.solid_r, r_crust);

        // At 0.65 c (r_s ≈ 9.79 km < 11.5 km): crust MUST NOT artificially inflate to 1.5 * r_s!
        let g_ns_mid = effective_compact_geometry(&ns, r_crust, None, REAL_C * 0.65);
        assert_eq!(g_ns_mid.effective_kind, CompactObjectKind::NeutronStar);
        assert_eq!(
            g_ns_mid.solid_r, r_crust,
            "Neutron Star solid crust must remain 11.5 km until r_s overtakes it"
        );
        assert!(g_ns_mid.bound_r >= g_ns_mid.metric_r * 24.0);

        // At 0.27 c (r_s ≈ 56.7 km > 11.5 km): collapses inside its own Event Horizon -> BlackHole!
        let g_ns_collapsed = effective_compact_geometry(&ns, r_crust, None, REAL_C * 0.27);
        assert_eq!(
            g_ns_collapsed.effective_kind,
            CompactObjectKind::BlackHole,
            "Once r_s(c) >= R_ns, Neutron Star must physically collapse into a Black Hole"
        );
        assert!((g_ns_collapsed.solid_r - g_ns_collapsed.metric_r).abs() < 1e-6);
        assert!(g_ns_collapsed.bound_r >= g_ns_collapsed.metric_r * 24.0);
    }

    #[test]
    fn test_step22_kerr_isco_and_gp_null_geodesic_physics() {
        // 1. Exact Bardeen-Press-Teukolsky (1972) Kerr prograde ISCO values
        assert!((kerr_prograde_isco_rs(0.0) - 3.0).abs() < 1e-6);
        let sgra_isco = kerr_prograde_isco_rs(0.90);
        assert!(
            (sgra_isco - 1.1604).abs() < 0.002,
            "Sgr A* (a*=0.90) exact Kerr prograde ISCO must be ~1.1604 r_s, got {}",
            sgra_isco
        );
        let extremal_isco = kerr_prograde_isco_rs(0.998);
        assert!(
            extremal_isco > 0.60 && extremal_isco < 0.65,
            "Near-extremal Kerr ISCO must be ~0.62 r_s, got {}",
            extremal_isco
        );

        // 2. CPU exact mirror of GPU `gr_gp_kerr_rk4_step` backward-in-time GP / Kerr-Schild null geodesic
        fn kerr_omega_and_grad(_pos: DVec3, r: f64, r_hat: DVec3, spin: f64) -> (DVec3, f64) {
            let a_star = spin.clamp(-0.998, 0.998);
            if a_star.abs() <= 1e-4 {
                return (DVec3::ZERO, 0.0);
            }
            let a = 0.5 * a_star;
            let a2 = a * a;
            let r2 = r * r;
            let mu = r_hat.y.clamp(-1.0, 1.0);
            let mu2 = mu * mu;
            let sin2 = (1.0 - mu2).max(0.0);
            let sigma = r2 + a2 * mu2;
            let num = a * r;
            let den = (sigma * (r2 + a2) + a2 * r * sin2).max(1e-9);
            let omega = num / den;
            let d_den_dr = 2.0 * r * (2.0 * r2 + a2 * (1.0 + mu2)) + a2 * sin2;
            let d_omega_dr = (a * den - num * d_den_dr) / (den * den);
            let delta = r2 - r + a2;
            let d_omega_dmu = -(num * (2.0 * a2 * mu * delta)) / (den * den);
            let s_perp = DVec3::Y - r_hat * mu;
            (r_hat * d_omega_dr + s_perp * (d_omega_dmu / r.max(1e-4)), omega)
        }
        fn gp_river(pos: DVec3, spin: f64) -> DVec3 {
            let r = pos.length().max(0.02);
            let r_hat = pos / r;
            let (_, omega) = kerr_omega_and_grad(pos, r, r_hat, spin);
            -r_hat * (1.0 / r).sqrt() + DVec3::new(pos.z, 0.0, -pos.x) * omega
        }
        fn gp_deriv(pos: DVec3, q_in: DVec3, spin: f64) -> (DVec3, DVec3) {
            let q = q_in.normalize();
            let r = pos.length().max(0.02);
            let r_hat = pos / r;
            let v_r = (1.0 / r).sqrt();
            let mut dr = q + r_hat * v_r;
            let qr = q.dot(r_hat);
            let mut dq = (1.5 * v_r / r * qr) * (r_hat - q * qr);
            if spin.abs() > 1e-4 {
                let (grad_o, omega) = kerr_omega_and_grad(pos, r, r_hat, spin);
                let w = DVec3::new(pos.z, 0.0, -pos.x);
                dr -= w * omega;
                let y_x_q = DVec3::new(q.z, 0.0, -q.x);
                let a_kerr = grad_o * q.dot(w) - y_x_q * omega;
                dq += a_kerr - q * q.dot(a_kerr);
            }
            (dr, dq)
        }
        fn trace_gp_ray(start_pos: DVec3, start_q: DVec3, spin: f64) -> (bool, DVec3, f64) {
            let v0 = gp_river(start_pos, spin);
            let q0 = start_q.normalize();
            let e_rain = 1.0 - q0.dot(v0);
            if e_rain <= 0.001 {
                return (true, q0, e_rain);
            }
            let mut pos = start_pos;
            let mut q = q0;
            let r_exit = 34.0;
            let mut last_dr_ds = 0.0;
            for step in 0..96 {
                let r = pos.length();
                let dr_ds = q.dot(pos / r.max(1e-6)) + (1.0 / r.max(0.015)).sqrt();
                last_dr_ds = dr_ds;
                if (step > 0 && r <= 0.015) || (r <= 1.055 && dr_ds <= 0.0) {
                    return (true, q, e_rain);
                }
                if r > r_exit && dr_ds > 0.0 {
                    let w_exit = (q - gp_river(pos, spin)).normalize();
                    return (false, w_exit, e_rain);
                }
                let ds_inner = if r < 1.0 { 0.125 * r * r.max(0.015).sqrt() } else { 0.125 * r };
                let ds = (ds_inner + 0.075 * (r - 4.0).max(0.0)).clamp(0.0003, 5.5);
                if r <= 5.0 {
                    let (k1p, k1q) = gp_deriv(pos, q, spin);
                    let (k2p, k2q) = gp_deriv(pos + 0.5 * ds * k1p, q + 0.5 * ds * k1q, spin);
                    let (k3p, k3q) = gp_deriv(pos + 0.5 * ds * k2p, q + 0.5 * ds * k2q, spin);
                    let (k4p, k4q) = gp_deriv(pos + ds * k3p, q + ds * k3q, spin);
                    pos += (ds / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
                    q = (q + (ds / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)).normalize();
                } else {
                    let (k1p, k1q) = gp_deriv(pos, q, spin);
                    let (k2p, k2q) = gp_deriv(pos + 0.5 * ds * k1p, q + 0.5 * ds * k1q, spin);
                    pos += ds * k2p;
                    q = (q + ds * k2q).normalize();
                }
            }
            let r = pos.length();
            let hit = r <= 2.2 || last_dr_ds <= 0.0;
            let w_exit = (q - gp_river(pos, spin)).normalize();
            (hit, w_exit, e_rain)
        }
        fn coord_dir_to_q(pos: DVec3, w: DVec3, spin: f64) -> DVec3 {
            let wn = w.normalize();
            let v = gp_river(pos, spin);
            let wv = wn.dot(v);
            let lam = (-wv + (wv * wv + (1.0 - v.length_squared())).max(0.0).sqrt()).max(1e-5);
            (wn * lam + v).normalize()
        }

        // 2a. Exact Schwarzschild shadow boundary (b_crit = 2.598 r_s) from exterior r = 20 r_s:
        let pos_ext_in = DVec3::new(2.50, 0.0, 20.0);
        let q_ext_in = coord_dir_to_q(pos_ext_in, DVec3::NEG_Z, 0.0);
        assert!(
            trace_gp_ray(pos_ext_in, q_ext_in, 0.0).0,
            "Schwarzschild ray at b=2.50 < 2.598 must be captured by Event Horizon"
        );
        let pos_ext_out = DVec3::new(2.70, 0.0, 20.0);
        let q_ext_out = coord_dir_to_q(pos_ext_out, DVec3::NEG_Z, 0.0);
        assert!(
            !trace_gp_ray(pos_ext_out, q_ext_out, 0.0).0,
            "Schwarzschild ray at b=2.70 > 2.598 must escape around photon sphere"
        );

        // 2b. Authentic Kerr D-shaped asymmetric shadow for Sagittarius A* (a* = 0.90):
        //     Prograde side (-X, approaching plasma) is flattened (escapes at b=2.10 < 2.598!),
        //     Retrograde side (+X, receding plasma) bulges outward (captured at b=3.10 > 2.598!).
        let pos_pro = DVec3::new(-2.10, 0.0, 20.0);
        let q_pro = coord_dir_to_q(pos_pro, DVec3::NEG_Z, 0.90);
        assert!(
            !trace_gp_ray(pos_pro, q_pro, 0.90).0,
            "Kerr a*=0.90 prograde ray at b=2.10 must ESCAPE (flattened D-shadow edge!)"
        );
        let pos_ret = DVec3::new(3.10, 0.0, 20.0);
        let q_ret = coord_dir_to_q(pos_ret, DVec3::NEG_Z, 0.90);
        assert!(
            trace_gp_ray(pos_ret, q_ret, 0.90).0,
            "Kerr a*=0.90 retrograde ray at b=3.10 must be CAPTURED (bulged D-shadow edge!)"
        );

        // 2c. Horizon-penetrating interior optics at r = 0.50 r_s (INSIDE Event Horizon!):
        let pos_inside = DVec3::new(0.0, 0.0, 0.50);
        // Overhead (chi = 0 deg): escapes smoothly OUT through r=1.0 r_s with redshifted g = 1/(1+sqrt(2)) = 0.414!
        let (hit_zenith, _, e_zenith) = trace_gp_ray(pos_inside, DVec3::Z, 0.0);
        assert!(!hit_zenith, "Overhead ray from r=0.5 r_s must escape outward through r=1.0 r_s");
        assert!((1.0 / e_zenith - 1.0 / (1.0 + 2.0_f64.sqrt())).abs() < 1e-4);

        // Sideways-downward rim (chi = 120 deg, cos = -0.5, b = 1.478 < 2.598): escapes with blueshift g = 3.41!
        let q_rim = DVec3::new(3.0_f64.sqrt() * 0.5, 0.0, -0.5).normalize();
        let (hit_rim, _, e_rim) = trace_gp_ray(pos_inside, q_rim, 0.0);
        assert!(!hit_rim, "Interior ray at chi=120 deg (b=1.48 < 2.598) must escape outward through r=1.0 r_s");
        assert!(1.0 / e_rim > 3.0, "Interior shadow-rim sky must be strongly blueshifted (g > 3.0, got {})", 1.0 / e_rim);

        // Turning-point interior ray (chi = 132 deg, E_rain > 0 but b = 6.92 > 2.598): turns around & captured!
        let chi_turn = 132.0_f64.to_radians();
        let q_turn = DVec3::new(chi_turn.sin(), 0.0, chi_turn.cos()).normalize();
        let (hit_turn, _, e_turn) = trace_gp_ray(pos_inside, q_turn, 0.0);
        assert!(e_turn > 0.0, "chi=132 deg at r=0.5 r_s has positive E_rain");
        assert!(hit_turn, "Interior ray with b > b_crit must turn back and be captured as dark shadow");

        // Deep nadir ray (chi = 150 deg, E_rain < 0): instant 0-step horizon capture!
        let chi_nadir = 150.0_f64.to_radians();
        let q_nadir = DVec3::new(chi_nadir.sin(), 0.0, chi_nadir.cos()).normalize();
        let (hit_nadir, _, e_nadir) = trace_gp_ray(pos_inside, q_nadir, 0.0);
        assert!(e_nadir < 0.0 && hit_nadir, "Nadir ray inside horizon (E_rain < 0) must be captured instantly");

        // Singularity core floor (r = 0.02 r_s): overhead sky MUST remain visible (never cut to black on step 0!)
        let pos_core = DVec3::new(0.0, 0.0, 0.02);
        let (hit_core_zenith, _, e_core_zenith) = trace_gp_ray(pos_core, DVec3::Z, 0.0);
        assert!(
            !hit_core_zenith && e_core_zenith > 7.0,
            "At singularity core floor r=0.02 r_s, overhead sky must still escape with strong redshift (hit={}, E={})",
            hit_core_zenith,
            e_core_zenith
        );

        // 3. WGSL shader contracts for Step 2.2
        let geo_wgsl = std::fs::read_to_string("assets/shaders/gr_geodesic.wgsl").unwrap();
        assert!(geo_wgsl.contains("fn gr_gp_kerr_rk4_step"));
        assert!(geo_wgsl.contains("fn gr_kerr_omega_and_grad"));
        assert!(geo_wgsl.contains("fn gr_gp_river_velocity"));

        let sky_wgsl = std::fs::read_to_string("assets/shaders/unified_sky_common.wgsl").unwrap();
        assert!(sky_wgsl.contains("gp_local_rapidity_and_active"));
        assert!(sky_wgsl.contains("gr_gp_kerr_rk4_step"));
        assert!(sky_wgsl.contains("use_gp_tetrad"));
    }

    #[test]
    fn test_step23_schiff_precession_and_gravity_gradient_tidal_torque() {
        // 1. Exact Gravity Probe B validation around Earth (h = 642 km, r = 7,013 km, v = 7,540 m/s):
        //    Predicted de Sitter geodetic precession = 6.606 arcsec/year!
        let r_gpb = 7_013_000.0;
        let v_gpb = 7_540.0;
        let r_s_earth = schwarzschild_radius_m(5.9722e24, REAL_C);
        let (omega_geo_gpb, omega_lt_zero) = schiff_gyroscopic_precession_rad_s(
            DVec3::new(r_gpb, 0.0, 0.0),
            DVec3::new(0.0, 0.0, -v_gpb),
            r_s_earth,
            0.0,
            DVec3::Y,
            REAL_C,
        );
        assert_eq!(omega_lt_zero, DVec3::ZERO);
        let arcsec_per_year = omega_geo_gpb.y * (180.0 / std::f64::consts::PI) * 3600.0 * 31_557_600.0;
        assert!(
            (arcsec_per_year - 6.63).abs() < 0.08,
            "Gravity Probe B geodetic precession must be ~6.63 arcsec/yr along +Y orbital normal, got {:.3} \"/yr",
            arcsec_per_year
        );

        // 2. Exact Kerr Lense-Thirring dipole geometry around Sagittarius A* (a* = 0.90, +Y spin axis):
        //    - Over North Pole (+Y): +2 * Omega_0 parallel to +Y spin axis
        //    - In Equatorial Plane (+X): -1 * Omega_0 anti-parallel to +Y spin axis
        let m_sgra = 4.297e6 * SOLAR_MASS_KG;
        let rs_sgra = schwarzschild_radius_m(m_sgra, REAL_C);
        let r_test = 3.0 * rs_sgra;
        let (_, lt_pole) = schiff_gyroscopic_precession_rad_s(
            DVec3::new(0.0, r_test, 0.0),
            DVec3::ZERO,
            rs_sgra,
            0.90,
            DVec3::Y,
            REAL_C,
        );
        let (_, lt_eq) = schiff_gyroscopic_precession_rad_s(
            DVec3::new(r_test, 0.0, 0.0),
            DVec3::ZERO,
            rs_sgra,
            0.90,
            DVec3::Y,
            REAL_C,
        );
        assert!(lt_pole.y > 0.0, "Polar Lense-Thirring precession must align with +Y spin axis");
        assert!(lt_eq.y < 0.0, "Equatorial Lense-Thirring precession must oppose +Y spin axis");
        assert!(
            (lt_pole.y / (-lt_eq.y) - 2.0).abs() < 1e-9,
            "Exact dipole ratio |Ω_LT(pole)| / |Ω_LT(eq)| must equal 2.0, got {}",
            lt_pole.y / (-lt_eq.y)
        );

        // 3. Gravity-gradient tidal torque on the 167m x 87m x 28m Federal Corvette:
        //    - Vanishes identically when nose (-Z) points straight at/away from the Black Hole
        let rel_below = DVec3::new(0.0, 500_000.0, 0.0); // body directly below (-Y)
        let rot_radial = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2); // nose (-Z) points straight down (-Y)
        let alpha_eq = gravity_gradient_tidal_angular_accel_local(rel_below, 9.62 * SOLAR_MASS_KG, rot_radial);
        assert!(
            alpha_eq.length() < 1e-4,
            "Tidal torque must vanish at exact radial alignment, got {:?}",
            alpha_eq
        );

        //    - When pitched 30 deg down toward a body below (-Y), alpha_x MUST be negative (pulling nose further down!)
        let rot_pitched_down = Quat::from_rotation_x(-30.0_f32.to_radians());
        let alpha_pitch = gravity_gradient_tidal_angular_accel_local(
            rel_below,
            9.62 * SOLAR_MASS_KG,
            rot_pitched_down,
        );
        assert!(
            alpha_pitch.x < -0.5,
            "Gravity-gradient pitch torque must pull nose (-Z) toward radial alignment (alpha_x < 0), got {:?}",
            alpha_pitch
        );

        //    - When yawed 30 deg right toward a body on +X (rel_from_body = -X), alpha_y MUST be negative!
        let rel_left = DVec3::new(-500_000.0, 0.0, 0.0);
        let rot_yawed_right = Quat::from_rotation_y(-30.0_f32.to_radians());
        let alpha_yaw = gravity_gradient_tidal_angular_accel_local(
            rel_left,
            9.62 * SOLAR_MASS_KG,
            rot_yawed_right,
        );
        assert!(
            alpha_yaw.y < -0.5,
            "Gravity-gradient yaw torque must pull nose (-Z) toward radial alignment (alpha_y < 0), got {:?}",
            alpha_yaw
        );
    }

    #[test]
    fn test_step31_curved_geodesic_foreground_star_lensing() {
        let sgr_rs = 1.27e10_f64;
        let s2_radius = 7.0 * crate::lighting::SOLAR_RADIUS_M;
        let au = 1.495_978_707e11_f64;

        // 1. Star S2 directly behind Sagittarius A* (camera 10 AU in front, Star S2 1,056 AU behind):
        //    MUST activate curved-geodesic lensing so S2 splits into Einstein arcs / double image!
        let cam_to_bh = DVec3::new(0.0, 0.0, -10.0 * au);
        let cam_to_s2_behind = DVec3::new(0.0, 0.0, -1_066.0 * au);
        assert!(
            should_lens_foreground_star(
                cam_to_bh,
                sgr_rs,
                CompactObjectKind::BlackHole,
                cam_to_s2_behind,
                s2_radius,
                28_500.0,
            ),
            "Star S2 directly behind Sagittarius A* must be lensed in unified_sky_curved.wgsl"
        );

        // 2. Camera INSIDE Sagittarius A*'s Event Horizon (r = 0.5 r_s) looking at Star S2 (1,056 AU away):
        //    MUST stay in unified_sky_curved.wgsl so Star S2 NEVER bleeds through the black shadow!
        let cam_inside_bh = DVec3::new(0.0, 0.0, -0.5 * sgr_rs);
        assert!(
            should_lens_foreground_star(
                cam_inside_bh,
                sgr_rs,
                CompactObjectKind::BlackHole,
                DVec3::new(0.0, 0.0, -1_056.0 * au),
                s2_radius,
                28_500.0,
            ),
            "Star S2 viewed from inside r < 1.0 r_s must be lensed/eclipsed by curved geodesics"
        );

        // 3. Hovering right next to Star S2 (0.1 AU from S2, 1,056 AU from Sgr A*):
        //    MUST stay false so sun.wgsl + solar_corona.wgsl render full high-res granulation & 3D corona!
        assert!(
            !should_lens_foreground_star(
                DVec3::new(0.0, 0.0, -1_056.0 * au),
                sgr_rs,
                CompactObjectKind::BlackHole,
                DVec3::new(0.1 * au, 0.0, 0.0),
                s2_radius,
                28_500.0,
            ),
            "Hovering 0.1 AU from Star S2 must preserve high-res sun.wgsl granulation & 3D corona"
        );

        // 4. Local Sol (1 AU away) while Sgr A* is 26.7 kly away even under lowered custom c (r_s = 30 kly):
        //    Precision guard keeps local 1 AU Sol crisp without f32 cancellation!
        assert!(
            !should_lens_foreground_star(
                DVec3::new(0.0, 0.0, -26_700.0 * LIGHT_YEAR_METERS),
                30_000.0 * LIGHT_YEAR_METERS,
                CompactObjectKind::BlackHole,
                DVec3::new(au, 0.0, 0.0),
                crate::lighting::SOLAR_RADIUS_M,
                5_778.0,
            ),
            "Local 1 AU Sol inside 30 kly custom-c horizon must avoid f32 cancellation"
        );

        // 5. Distant invisible Sol (26.7 kly from Sgr A*, eq_dist_ly >> 75 ly): MUST stay false!
        assert!(
            !should_lens_foreground_star(
                DVec3::new(0.0, 0.0, -2.0 * au),
                sgr_rs,
                CompactObjectKind::BlackHole,
                DVec3::new(0.0, 0.0, -26_700.0 * LIGHT_YEAR_METERS),
                crate::lighting::SOLAR_RADIUS_M,
                5_778.0,
            ),
            "Sol 26.7 kly away from Sgr A* is invisible and must not occupy a foreground lensing slot"
        );

        // 6. Exact finite-distance Einstein ring & double-image convergence test (mirrors WGSL weak-field + post-lens ray):
        //    Camera at (0, 0, +D_L), BH at origin, Star S2 at (0, 0, -D_LS) -> Einstein impact parameter
        //    b_E = sqrt(2 * D_L * D_LS / (D_L + D_LS)). Rays launched at BOTH +b_E and -b_E deflect
        //    through the lens plane `p_ca` straight onto Star S2 (`psi < 0.005 rad`)!
        let d_l = 100.0_f64;
        let d_ls = 1_500.0_f64;
        let b_e = (2.0 * d_l * d_ls / (d_l + d_ls)).sqrt();
        let star_pos = DVec3::new(0.0, 0.0, -d_ls);
        for sign in [-1.0_f64, 1.0_f64] {
            let theta = (b_e / d_l).asin();
            let rd = DVec3::new(sign * theta.sin(), 0.0, -theta.cos()).normalize();
            let c_unit = DVec3::NEG_Z;
            let t_ca = c_unit.dot(rd) * d_l;
            let p_ca = (rd * c_unit.dot(rd) - c_unit) * d_l;
            let b = p_ca.length();
            let cos_cam = (t_ca / d_l).clamp(-1.0, 1.0);
            let alpha = 0.5 * (1.0 + cos_cam).powi(2) * (2.0 - cos_cam) / b;
            let inward = -p_ca / b;
            let escaped = (rd * alpha.cos() + inward * alpha.sin()).normalize();
            let to_star = star_pos - p_ca;
            let proj = to_star.dot(escaped);
            let perp = (to_star - escaped * proj).length();
            let psi = perp.atan2(proj);
            assert!(
                proj > 0.0 && psi < 0.005,
                "Einstein ring ray (sign={}) at b_E={:.2} r_s must converge directly onto Star S2 (psi={:.5} rad)",
                sign,
                b_e,
                psi
            );
        }

        // 7. WGSL shader contracts for Step 3.1
        let sky_wgsl = std::fs::read_to_string("assets/shaders/unified_sky_common.wgsl").unwrap();
        assert!(sky_wgsl.contains("fg_star0_pos_and_r"));
        assert!(sky_wgsl.contains("fn eval_curved_fg_star_on_ray"));
        assert!(sky_wgsl.contains("fn eval_curved_fg_star_in_rk4_seg"));

        let sun_wgsl = std::fs::read_to_string("assets/shaders/sun.wgsl").unwrap();
        assert!(sun_wgsl.contains("uniforms.rel_gr_params.w > 0.5"));

        let corona_wgsl = std::fs::read_to_string("assets/shaders/solar_corona.wgsl").unwrap();
        assert!(corona_wgsl.contains("uniforms.doppler_params.w > 0.5"));
    }
}
